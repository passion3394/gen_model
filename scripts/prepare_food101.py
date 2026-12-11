#!/usr/bin/env python3
"""把 Food-101 原始数据转成训练用的 256×256 uint8 数组（ADM 中心裁剪）。

--root 指向数据集目录，支持三种布局（--layout auto 自动识别）：
  imagefolder  ROOT/train/<类别>/*.jpg 和 ROOT/test/<类别>/*.jpg（本机从 HF parquet 解出的格式，classes.txt 可有可无）
  eth          ETH 官方 tar 包解压后的 ROOT/images/<类别>/<id>.jpg + ROOT/meta/{classes,train,test}.txt
               （ROOT 也可以是包含 food-101/ 子目录的上一级）
  parquet      HF ethz/food101 的 parquet，ROOT 下递归找 train-*.parquet 和 validation-*.parquet
               （HF 的 validation 就是官方测试集）
输出到 --out-dir：train_images.npy、train_labels.npy、test_images.npy、test_labels.npy、meta.json。
meta.json 最后写入，作为“已完成”标记。重新生成时会删掉下游产物（潜变量、FID 参考统计量），避免数据不一致。
"""
import argparse
import datetime
import io
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from gen_model.data import FOOD101_CLASSES, center_crop_arr  # noqa: E402
from gen_model.utils import restore_cpu_affinity, write_json  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXPECTED = {"train": 75750, "test": 25250}
DOWNSTREAM = ["latents_meta.json", "train_latents.npy", "fid_ref_test.npz", "fid_ref_test.json",
              "fid_ref_train.npz", "fid_ref_train.json"]


# ---------------------------------------------------------------- 布局识别与清单
def find_eth_root(root: Path):
    for r in (root, root / "food-101"):
        if (r / "meta" / "train.txt").is_file() and (r / "images").is_dir():
            return r
    return None


def detect_layout(root: Path) -> str:
    if (root / "train").is_dir() and (root / "test").is_dir():
        return "imagefolder"
    if find_eth_root(root) is not None:
        return "eth"
    if any(root.rglob("*.parquet")):
        return "parquet"
    raise SystemExit(f"无法识别 {root} 的目录布局，请用 --layout 指定（imagefolder / eth / parquet）")


def resolve_class_order(names, root: Path):
    """优先用官方顺序；目录名集合与官方 101 类不一致时退回 classes.txt 或字典序。"""
    names = list(names)
    if set(names) == set(FOOD101_CLASSES):
        return list(FOOD101_CLASSES)
    txt = root / "classes.txt"
    if txt.is_file():
        order = [ln.strip() for ln in open(txt) if ln.strip()]
        if set(order) == set(names):
            return order
    print(f"[warn] 类别集合与官方 Food-101 不一致（{len(names)} 类），按字典序编号")
    return sorted(names)


def list_imagefolder(root: Path):
    class_dirs = sorted(d.name for d in (root / "train").iterdir() if d.is_dir())
    classes = resolve_class_order(class_dirs, root)
    items = {}
    for split in ("train", "test"):
        rows = []
        for label, c in enumerate(classes):
            d = root / split / c
            if not d.is_dir():
                raise SystemExit(f"缺少目录 {d}")
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
            rows += [(label, str(p)) for p in files]
        items[split] = rows
    return classes, items


def list_eth(root: Path):
    r = find_eth_root(root)
    classes = [ln.strip() for ln in open(r / "meta" / "classes.txt") if ln.strip()]
    cid = {c: i for i, c in enumerate(classes)}
    items = {}
    for split in ("train", "test"):
        rows = []
        for ln in open(r / "meta" / f"{split}.txt"):
            ln = ln.strip()
            if ln:
                rows.append((cid[ln.split("/")[0]], str(r / "images" / f"{ln}.jpg")))
        items[split] = rows
    return classes, items


def list_parquet(root: Path):
    import json

    import pyarrow.parquet as pq

    files = sorted(root.rglob("*.parquet"))
    split_files = {
        "train": [f for f in files if f.name.startswith("train")],
        "test": [f for f in files if f.name.startswith(("validation", "test"))],
    }
    for s, fs in split_files.items():
        if not fs:
            raise SystemExit(f"{root} 下没有找到 {s} 划分的 parquet 文件")
    classes = None
    md = pq.ParquetFile(split_files["train"][0]).schema_arrow.metadata or {}
    if b"huggingface" in md:
        feats = json.loads(md[b"huggingface"]).get("info", {}).get("features", {})
        classes = feats.get("label", {}).get("names")
    if classes is None and (root / "classes.txt").is_file():
        classes = [ln.strip() for ln in open(root / "classes.txt") if ln.strip()]
    if classes is None:
        classes = list(FOOD101_CLASSES)
    items = {}
    for split, fs in split_files.items():
        rows = []
        for f in fs:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                labels = pf.read_row_group(rg, columns=["label"]).column("label").to_pylist()
                rows += [(int(lb), (str(f), rg, i)) for i, lb in enumerate(labels)]
        items[split] = rows
    return list(classes), items


def apply_subset(classes, items, subset_classes, max_train, max_test):
    if subset_classes:
        classes = classes[:subset_classes]
    caps = {"train": max_train, "test": max_test}
    out = {}
    for split, rows in items.items():
        cnt, kept = Counter(), []
        for label, ref in rows:
            if label >= len(classes):
                continue
            if caps[split] and cnt[label] >= caps[split]:
                continue
            cnt[label] += 1
            kept.append((label, ref))
        out[split] = kept
    return classes, out


# ---------------------------------------------------------------- 并行解码 + 写 memmap
_MM = {}
_RES = 256


def _init_worker(paths, res):
    global _MM, _RES
    restore_cpu_affinity()
    _MM = {s: np.load(p, mmap_mode="r+") for s, p in paths.items()}
    _RES = res


def _to_array(im: Image.Image) -> np.ndarray:
    return center_crop_arr(im.convert("RGB"), _RES)


def _work_files(task):
    split, jobs = task
    mm = _MM[split]
    for out_idx, path in jobs:
        try:
            with Image.open(path) as im:
                mm[out_idx] = _to_array(im)
        except Exception as e:  # 带上文件名再抛出
            raise RuntimeError(f"处理 {path} 失败: {e}") from e
    return len(jobs)


def _work_parquet(task):
    import pyarrow.parquet as pq

    split, path, rg, jobs = task
    mm = _MM[split]
    col = pq.ParquetFile(path).read_row_group(rg, columns=["image"]).column("image")
    for out_idx, row in jobs:
        data = col[row].as_py()["bytes"]
        try:
            with Image.open(io.BytesIO(data)) as im:
                mm[out_idx] = _to_array(im)
        except Exception as e:
            raise RuntimeError(f"处理 {path} row_group={rg} row={row} 失败: {e}") from e
    return len(jobs)


def build_tasks(layout, split, rows, chunk=256):
    if layout == "parquet":
        groups = {}
        for out_idx, (_, (path, rg, row)) in enumerate(rows):
            groups.setdefault((path, rg), []).append((out_idx, row))
        return [(split, p, rg, jobs) for (p, rg), jobs in groups.items()], _work_parquet
    jobs = [(i, ref) for i, (_, ref) in enumerate(rows)]
    return [(split, jobs[i:i + chunk]) for i in range(0, len(jobs), chunk)], _work_files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Food-101 数据集目录（FOOD101_ROOT）")
    ap.add_argument("--layout", default="auto", choices=["auto", "imagefolder", "eth", "parquet"])
    ap.add_argument("--out-dir", required=True, help="输出目录（DATA_DIR）")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--subset-classes", type=int, default=0, help="只取前 K 个类别（冒烟测试用）")
    ap.add_argument("--max-train-per-class", type=int, default=0, help="每类最多取多少张训练图（0 不限）")
    ap.add_argument("--max-test-per-class", type=int, default=0, help="每类最多取多少张测试图（0 不限）")
    ap.add_argument("--overwrite", action="store_true", help="meta.json 已存在时也重新生成")
    args = ap.parse_args()

    root, out = Path(args.root).expanduser().resolve(), Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").is_file() and not args.overwrite:
        print(f"{out / 'meta.json'} 已存在，跳过（需要重做请加 --overwrite）")
        return
    if not root.is_dir():
        raise SystemExit(f"数据集目录不存在: {root}（检查 FOOD101_ROOT）")

    layout = detect_layout(root) if args.layout == "auto" else args.layout
    print(f"root={root} layout={layout}")
    lister = {"imagefolder": list_imagefolder, "eth": list_eth, "parquet": list_parquet}[layout]
    classes, items = lister(root)
    classes, items = apply_subset(classes, items, args.subset_classes,
                                  args.max_train_per_class, args.max_test_per_class)
    subset = bool(args.subset_classes or args.max_train_per_class or args.max_test_per_class)
    for split, rows in items.items():
        cnt = Counter(lb for lb, _ in rows)
        print(f"{split}: {len(rows)} images, {len(cnt)} classes, per-class {min(cnt.values())}-{max(cnt.values())}")
        if not subset and len(rows) != EXPECTED[split]:
            print(f"[warn] {split} 数量 {len(rows)} 与官方 {EXPECTED[split]} 不一致，请检查数据是否完整")

    # 清理旧的完成标记和下游产物
    for name in ["meta.json"] + DOWNSTREAM:
        p = out / name
        if p.exists():
            p.unlink()
            print(f"removed stale {p}")

    res = args.resolution
    paths = {}
    for split, rows in items.items():
        p = out / f"{split}_images.npy"
        mm = np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=(len(rows), res, res, 3))
        del mm
        paths[split] = str(p)
        np.save(out / f"{split}_labels.npy", np.array([lb for lb, _ in rows], dtype=np.int64))

    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(paths, res)) as pool:
        for split, rows in items.items():
            tasks, fn = build_tasks(layout, split, rows)
            done, last = 0, -1
            for n in pool.imap_unordered(fn, tasks):
                done += n
                pct = int(100 * done / len(rows))
                if pct // 10 != last // 10 or done == len(rows):
                    print(f"  {split}: {done}/{len(rows)} ({pct}%) {time.time() - t0:.0f}s", flush=True)
                    last = pct

    # 简单抽查：首尾图像不应全零
    for split, p in paths.items():
        mm = np.load(p, mmap_mode="r")
        for i in (0, len(mm) - 1):
            if mm[i].max() == 0:
                raise SystemExit(f"{split} 第 {i} 张图全零，写入可能失败")

    meta = {
        "dataset": "food-101",
        "source_root": str(root),
        "layout": layout,
        "resolution": res,
        "crop": "adm_center_crop",
        "num_classes": len(classes),
        "classes": classes,
        "splits": {s: {"count": len(r), "file": f"{s}_images.npy"} for s, r in items.items()},
        "subset": {"classes": args.subset_classes, "max_train_per_class": args.max_train_per_class,
                   "max_test_per_class": args.max_test_per_class} if subset else None,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    write_json(out / "meta.json", meta)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
