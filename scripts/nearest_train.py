#!/usr/bin/env python3
"""在训练集里找与生成样本最相似的图，并排拼图，用来检查模型是否“背下”了训练图。

输入是 sample_fid.py（run/06_eval.sh）保存的拼图 <tag>_grid.png 和结果 <tag>.json。拼图是无损 PNG，按
utils.save_image_grid 的版式切回每一张生成图；类别按 json 里的 num_samples / world_size / seed 重新算出
（与 sample_fid.py 的分配方式相同），所以输出里第 r 行第 c 张生成图就是拼图的第 r 行第 c 格。

特征（--feature）：
  dinov2     DINOv2-B/14 的 CLS token（最后一层 LayerNorm 之后），预处理与 REPA 相同（默认）
  inception  FID 用的 InceptionV3 pool3 特征（2048 维）
两种都用余弦相似度。训练时用了随机水平翻转，所以每张生成图同时用原图和水平翻转图去查，取相似度高的一种；
翻转图匹配上时，结果里的训练图也翻转后再显示，方便逐像素对照。

真实图基线（--ref-test）：随机取若干张测试集真实图（模型没见过），同样在训练集里找最近邻。生成图的相似度
明显高于这个分布（例如超过它的 99% 分位）才值得怀疑，最终以肉眼对比为准。

输出到 --out-dir（默认拼图所在目录下的 <tag>_nn_<feature>/）：
  row1.jpg ...  拼图第 1 行、第 2 行……：每行最左是生成图，右边是训练集里最相似的 topk 张，
                标注相似度、训练集编号、类别；相似度不低于基线 99% 分位的训练图加红框
  summary.txt   基线分位数、最相似的若干张、超过基线的张数
  nn.json       全部结果
训练集特征第一次算完后缓存到 DATA_DIR/nn_train_<feature>.npy，之后直接复用（训练集文件变化时自动重算）。

用法：python scripts/nearest_train.py --grid RUN/vis/cfg4_grid.png --data-dir DATA_DIR --dino DINO_PATH
"""
import argparse
import datetime
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from gen_model.data import load_meta, open_images, open_labels  # noqa: E402
from gen_model.transport import balanced_labels  # noqa: E402
from gen_model.utils import read_json, write_json  # noqa: E402

GRID_PAD = 2        # utils.save_image_grid 的默认间隔
CACHE_VERSION = 1
RED = (210, 0, 0)


# ---------------------------------------------------------------- 输入：拼图与类别
def split_grid(path: Path, res: int, pad: int = GRID_PAD):
    """把 save_image_grid 拼成的 PNG 切回 (K, res, res, 3) uint8，返回 (图, 列数)。"""
    a = np.array(Image.open(path).convert("RGB"))
    h, w = a.shape[:2]
    step = res + pad
    ncol, nrows = (w - pad) // step, (h - pad) // step
    if ncol < 1 or nrows < 1 or ncol * step + pad != w or nrows * step + pad != h:
        raise SystemExit(f"{path} 的尺寸 {w}×{h} 不是 {res}×{res} 小图、间隔 {pad} 像素的拼图，无法切分")
    seps = [a[:, c * step:c * step + pad] for c in range(ncol + 1)] + \
           [a[r * step:r * step + pad] for r in range(nrows + 1)]
    if any((s != 255).any() for s in seps):
        raise SystemExit(f"{path} 的间隔线不是纯白，不是 sample_fid.py 保存的拼图")
    tiles = [a[pad + r * step:pad + r * step + res, pad + c * step:pad + c * step + res]
             for r in range(nrows) for c in range(ncol)]
    while len(tiles) > (nrows - 1) * ncol and (tiles[-1] == 255).all():  # 最后一行没填满的格子是纯白
        tiles.pop()
    return np.stack(tiles), ncol


def grid_labels(eval_json: dict, num_classes: int, k: int) -> list:
    """拼图里是 rank 0 的前 k 张样本；类别分配与 evaluation.generate_features 相同。"""
    n, world, seed = int(eval_json["num_samples"]), int(eval_json["world_size"]), int(eval_json["seed"])
    rank0 = balanced_labels(n, num_classes, seed=seed)[0::world].tolist()
    if k > len(rank0):
        raise SystemExit(f"拼图有 {k} 张图，但 json 记录的 rank 0 只有 {len(rank0)} 个样本，拼图和 json 可能不是同一次评测")
    return rank0[:k]


# ---------------------------------------------------------------- 特征
def build_embedder(args, res: int, device):
    """返回 (embed, 特征提取器描述)。embed: (B,3,H,W) uint8（在 device 上）-> (B,D) float32，已 L2 归一化。"""
    if args.feature == "dinov2":
        if not args.dino:
            raise SystemExit("--feature dinov2 需要 --dino（DINOv2 权重目录，即 DINO_PATH）")
        from gen_model.encoders import DinoV2Encoder
        enc = DinoV2Encoder(args.dino, resolution=res).to(device)
        size = enc.input_size
        amp = device.type == "cuda"

        @torch.no_grad()
        def embed(x_u8):
            # 预处理与 DinoV2Encoder.forward（REPA）相同，只是取 CLS token 而不是 patch token
            x = (x_u8.float() / 255.0 - enc.mean) / enc.std
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                cls = enc.model(x)[:, 0]
            return F.normalize(cls.float(), dim=-1)

        src = str(Path(args.dino).resolve()) if Path(args.dino).exists() else args.dino
        return embed, f"dinov2-cls@{size}:{src}"

    from gen_model.fid import inception_features, load_inception
    model = load_inception(device, args.inception_weights)

    @torch.no_grad()
    def embed(x_u8):
        return F.normalize(inception_features(model, x_u8), dim=-1)

    return embed, f"inception-pool3:{args.inception_weights}"


@torch.no_grad()
def features_of(embed, images, idx, device, batch, what, with_flip=False):
    """images: (N,H,W,3) uint8 memmap；idx: 升序编号。返回 (len(idx),D) float16（CPU），with_flip 时另返回翻转图特征。"""
    out, out_f, t0 = [], [], time.time()
    n_batches = (len(idx) + batch - 1) // batch
    for b, s in enumerate(range(0, len(idx), batch)):
        sel = idx[s:s + batch]
        contiguous = sel[-1] - sel[0] + 1 == len(sel)
        arr = images[sel[0]:sel[-1] + 1] if contiguous else images[sel]
        x = torch.from_numpy(np.array(arr)).to(device).permute(0, 3, 1, 2)  # np.array 复制一份，memmap 是只读的
        out.append(embed(x).half().cpu())
        if with_flip:
            out_f.append(embed(x.flip(-1)).half().cpu())
        if n_batches > 1 and ((b + 1) % 50 == 0 or b + 1 == n_batches):
            el = time.time() - t0
            print(f"  {what}：{s + len(sel)}/{len(idx)}，已用 {el:.0f}s，预计还要 {el / (b + 1) * (n_batches - b - 1):.0f}s",
                  flush=True)
    feats = torch.cat(out)
    return (feats, torch.cat(out_f)) if with_flip else feats


def train_features(embed, extractor, args, device):
    """训练集特征 (N,D) float32（在 device 上）。按特征提取器和训练集文件的大小、修改时间缓存。"""
    data_dir = Path(args.data_dir)
    images = open_images(data_dir, "train")
    st = (data_dir / "train_images.npy").stat()
    key = {"version": CACHE_VERSION, "extractor": extractor, "n": int(len(images)),
           "images_bytes": int(st.st_size), "images_mtime": int(st.st_mtime)}
    cache = data_dir / f"nn_train_{args.feature}.npy"
    side = cache.with_suffix(".json")
    if not args.no_cache and cache.is_file() and side.is_file():
        info = read_json(side)
        if all(info.get(k) == v for k, v in key.items()):
            feats = np.load(cache)
            print(f"训练集特征：读取缓存 {cache}（{feats.shape[0]} 张，{feats.shape[1]} 维）", flush=True)
            return F.normalize(torch.from_numpy(feats).to(device).float(), dim=-1)  # 缓存是 fp16，重新归一化
        print(f"缓存 {cache} 与当前训练集或特征提取器不一致，重新计算", flush=True)
    print(f"训练集特征：{len(images)} 张，第一次计算要几分钟", flush=True)
    feats = features_of(embed, images, np.arange(len(images)), device, args.batch_size, "训练集")
    try:
        side.unlink(missing_ok=True)  # 先删旧的说明文件，中途失败时不会把新旧文件配成一对
        tmp = cache.with_name(cache.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, feats.numpy())
        os.replace(tmp, cache)
        write_json(side, dict(key, feature=args.feature, dim=int(feats.shape[1]),
                              created=datetime.datetime.now().isoformat(timespec="seconds")))
        print(f"  已缓存到 {cache}", flush=True)
    except OSError as e:
        print(f"  缓存写入失败（{e}），不影响本次结果", flush=True)
    return F.normalize(feats.to(device).float(), dim=-1)


@torch.no_grad()
def search(q, qf, train, topk, chunk=256):
    """q / qf：查询图原图 / 水平翻转图的特征 (M,D)；train：(N,D)。返回 (相似度, 训练集编号, 是否翻转匹配)，各 (M,topk)。"""
    vals, idxs, flips = [], [], []
    for s in range(0, q.shape[0], chunk):
        a = q[s:s + chunk] @ train.T
        b = qf[s:s + chunk] @ train.T
        best = torch.maximum(a, b)
        v, i = best.topk(topk, dim=1)
        vals.append(v)
        idxs.append(i)
        flips.append((b > a).gather(1, i))
    return torch.cat(vals).cpu(), torch.cat(idxs).cpu(), torch.cat(flips).cpu()


def test_baseline(embed, train, args, device):
    """随机 n 张测试集真实图在训练集里的最近邻相似度分布。"""
    data_dir = Path(args.data_dir)
    if args.ref_test <= 0 or not (data_dir / "test_images.npy").is_file():
        return None
    test = open_images(data_dir, "test")
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(test), size=min(args.ref_test, len(test)), replace=False))
    print(f"真实图基线：随机 {len(pick)} 张测试图", flush=True)
    q, qf = features_of(embed, test, pick, device, args.batch_size, "测试集", with_flip=True)
    v, _, _ = search(F.normalize(q.to(device).float(), dim=-1), F.normalize(qf.to(device).float(), dim=-1), train, 1)
    top1 = v[:, 0].numpy().astype(np.float64)
    return {"n": int(len(pick)), "seed": args.seed, "p50": float(np.percentile(top1, 50)),
            "p90": float(np.percentile(top1, 90)), "p99": float(np.percentile(top1, 99)), "max": float(top1.max())}


# ---------------------------------------------------------------- 输出
def load_font(size: int):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def render_pages(out_dir: Path, gen, samples, ncol, train_images, title, thr):
    """每页对应拼图的一行；页内每行：生成图 | 训练集里最相似的 topk 张。文字只用 ASCII（服务器上不一定有中文字体）。"""
    res = gen.shape[1]
    topk = len(samples[0]["neighbors"])
    font, font_b = load_font(15), load_font(17)
    margin, gap_gen, gap, line, row_gap, head = 8, 16, 4, 19, 14, 34
    cap = 2 * line + 4
    width = margin + res + gap_gen + topk * (res + gap) - gap + margin
    for old in out_dir.glob("row*.jpg"):
        old.unlink()
    nrows = (len(samples) + ncol - 1) // ncol
    paths = []
    for r in range(nrows):
        block = samples[r * ncol:(r + 1) * ncol]
        page = Image.new("RGB", (width, head + len(block) * (cap + res + row_gap)), "white")
        d = ImageDraw.Draw(page)
        d.text((margin, 8), f"{title}   grid row {r + 1}/{nrows}", fill="black", font=font_b)
        for j, s in enumerate(block):
            y = head + j * (cap + res + row_gap)
            d.text((margin, y), f"GEN r{s['row']}c{s['col']}  #{s['index']}", fill="black", font=font)
            d.text((margin, y + line), s["class"], fill="black", font=font)
            page.paste(Image.fromarray(gen[s["index"]]), (margin, y + cap))
            for m, nb in enumerate(s["neighbors"]):
                x = margin + res + gap_gen + m * (res + gap)
                hot = thr is not None and nb["sim"] >= thr
                d.text((x, y), f"{nb['sim']:.3f}  train#{nb['train_index']}" + ("  flip" if nb["flip"] else ""),
                       fill=RED if hot else "black", font=font)
                d.text((x, y + line), nb["class"], fill=RED if nb["label"] != s["label"] else "black", font=font)
                img = np.asarray(train_images[nb["train_index"]])
                page.paste(Image.fromarray(np.ascontiguousarray(img[:, ::-1] if nb["flip"] else img)), (x, y + cap))
                if hot:
                    d.rectangle([x - 2, y + cap - 2, x + res + 1, y + cap + res + 1], outline=RED, width=4)
        p = out_dir / f"row{r + 1}.jpg"
        page.save(p, quality=95)
        paths.append(p)
    return paths


def summarize(info, samples, base, out_dir, n_pages, top_n=10) -> str:
    top1 = np.array([s["neighbors"][0]["sim"] for s in samples], dtype=np.float64)
    ev = info["eval"]
    lines = [
        f"生成图：{info['grid']}（{len(samples)} 张，{info['ncol']} 列）",
        f"  ckpt={ev.get('ckpt')} step={ev.get('step')} 权重={ev.get('weights')} 采样={ev.get('sampler')} "
        f"seed={ev.get('seed')} world_size={ev.get('world_size')} num_samples={ev.get('num_samples')}",
        f"特征：{info['feature']}（{info['extractor']}），余弦相似度；训练集 {info['train_count']} 张，"
        "生成图的原图和水平翻转图都参与匹配",
    ]
    if base:
        lines.append(f"真实图基线：随机 {base['n']} 张测试图在训练集里的最近邻相似度  p50 {base['p50']:.3f}  "
                     f"p90 {base['p90']:.3f}  p99 {base['p99']:.3f}  max {base['max']:.3f}")
    lines.append(f"生成图的最近邻相似度：p50 {np.percentile(top1, 50):.3f}  p90 {np.percentile(top1, 90):.3f}  "
                 f"max {top1.max():.3f}")
    if base:
        lines.append(f"  不低于基线 p99 的有 {int((top1 >= base['p99']).sum())} 张（图里红框），"
                     f"高于基线 max 的有 {int((top1 > base['max']).sum())} 张")
    lines.append(f"最相似的 {min(top_n, len(samples))} 张（按相似度从高到低）：")
    for s in sorted(samples, key=lambda s: -s["neighbors"][0]["sim"])[:top_n]:
        nb = s["neighbors"][0]
        lines.append(f"  r{s['row']}c{s['col']:<2d} {s['class']:<24s} {nb['sim']:.3f}  train#{nb['train_index']:<6d} "
                     f"{nb['class']}" + ("  （翻转后匹配）" if nb["flip"] else ""))
    lines += [
        f"结果：{out_dir}/row1.jpg … row{n_pages}.jpg（第 r 张对应拼图第 r 行，每行最左是生成图）、nn.json",
        "判断：相似度只用来排序和初筛。构图、餐具、背景都和某张训练图一致、只差细节，才算背下了训练图；同类菜品长得像不算。",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, help="sample_fid.py 保存的 <tag>_grid.png")
    ap.add_argument("--eval-json", default=None, help="对应的结果 json，默认与拼图同目录的 <tag>.json")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--feature", default="dinov2", choices=["dinov2", "inception"])
    ap.add_argument("--dino", default=None, help="DINOv2 权重目录（DINO_PATH），--feature dinov2 时需要")
    ap.add_argument("--inception-weights", default=None, help="--feature inception 时用")
    ap.add_argument("--topk", type=int, default=5, help="每张生成图显示几张最相似的训练图")
    ap.add_argument("--ref-test", type=int, default=1000, help="真实图基线用多少张测试图（0 不算）")
    ap.add_argument("--batch-size", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0, help="抽测试图的随机种子")
    ap.add_argument("--out-dir", default=None, help="默认拼图所在目录下的 <tag>_nn_<feature>/")
    ap.add_argument("--no-cache", action="store_true", help="重新计算训练集特征（并覆盖缓存）")
    args = ap.parse_args()

    grid = Path(args.grid)
    if not grid.is_file():
        raise SystemExit(f"找不到拼图 {grid}")
    if not grid.name.endswith("_grid.png") and args.eval_json is None:
        raise SystemExit("拼图文件名不是 <tag>_grid.png，请用 --eval-json 指定对应的结果 json")
    tag = grid.name[:-len("_grid.png")] if grid.name.endswith("_grid.png") else grid.stem
    eval_path = Path(args.eval_json) if args.eval_json else grid.with_name(f"{tag}.json")
    if not eval_path.is_file():
        raise SystemExit(f"找不到 {eval_path}（sample_fid.py 与拼图一起写的结果 json，用来还原每格的类别）")
    out_dir = Path(args.out_dir) if args.out_dir else grid.parent / f"{tag}_nn_{args.feature}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("没有可用的 GPU，在 CPU 上给训练集提特征会很慢", flush=True)
    meta = load_meta(args.data_dir)
    classes, res = meta["classes"], int(meta["resolution"])
    ev = read_json(eval_path)
    gen, ncol = split_grid(grid, res)
    labels = grid_labels(ev, int(meta["num_classes"]), len(gen))
    print(f"拼图 {grid}：{len(gen)} 张，{ncol} 列；类别按 {eval_path.name} 还原"
          f"（num_samples={ev['num_samples']} world_size={ev['world_size']} seed={ev['seed']}）", flush=True)

    embed, extractor = build_embedder(args, res, device)
    train = train_features(embed, extractor, args, device)
    topk = max(1, min(args.topk, train.shape[0]))
    g = torch.from_numpy(gen).to(device).permute(0, 3, 1, 2)
    vals, idxs, flips = search(embed(g), embed(g.flip(-1)), train, topk)
    base = test_baseline(embed, train, args, device)

    train_labels = open_labels(args.data_dir, "train")
    samples = []
    for i in range(len(gen)):
        r, c = divmod(i, ncol)
        nbs = [{"train_index": int(j), "label": int(train_labels[j]), "class": classes[int(train_labels[j])],
                "sim": float(v), "flip": bool(f)} for v, j, f in zip(vals[i], idxs[i], flips[i])]
        samples.append({"index": i, "row": r + 1, "col": c + 1, "label": int(labels[i]), "class": classes[labels[i]],
                        "neighbors": nbs})

    title = f"{grid.parent.parent.name}/{grid.parent.name}/{grid.name}  feature={args.feature}" + \
            (f"  red box: sim >= real-test p99 {base['p99']:.3f}" if base else "")
    pages = render_pages(out_dir, gen, samples, ncol, open_images(args.data_dir, "train"), title,
                         base["p99"] if base else None)
    info = {"grid": str(grid), "eval_json": str(eval_path), "eval": {k: ev.get(k) for k in (
                "ckpt", "step", "weights", "sampler", "seed", "world_size", "num_samples")},
            "ncol": ncol, "feature": args.feature, "extractor": extractor, "train_count": int(train.shape[0]),
            "topk": topk, "flip_search": True, "baseline": base, "samples": samples}
    write_json(out_dir / "nn.json", info)
    text = summarize(info, samples, base, out_dir, len(pages))
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
