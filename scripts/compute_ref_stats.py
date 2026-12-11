#!/usr/bin/env python3
"""计算 FID 参考统计量（Inception pool3 的均值和协方差）。

默认用测试集（25,250 张），输出 DATA_DIR/fid_ref_test.npz。--split train 可以另算训练集统计量，
sample_fid.py 同时报告“对测试集”和“对训练集”的 FID，两者差距可以看出模型是否在背训练图。

--floor-samples：从训练集随机取 N 张真实图像，算它们对参考集的 FID，作为“真实数据下限”，
写进 fid_ref_{split}.json。生成样本的 FID 只能和同样样本数下的下限比较（FID 随样本数有偏）。
单卡即可，25k 张图约 1~2 分钟。
"""
import argparse
import datetime
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gen_model.data import load_meta, open_images  # noqa: E402
from gen_model.fid import (frechet_distance, inception_features, load_inception, save_stats,  # noqa: E402
                           stats_from_features)
from gen_model.utils import write_json  # noqa: E402


def features_of(model, images, idx, device, batch):
    out = []
    t0 = time.time()
    for s in range(0, len(idx), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[np.sort(idx[s:s + batch])])).to(device).permute(0, 3, 1, 2)
        out.append(inception_features(model, x, batch_size=batch).cpu())
        if (s // batch) % 50 == 0:
            print(f"  {s + len(x)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    return torch.cat(out).numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--out", default=None, help="默认 DATA_DIR/fid_ref_{split}.npz")
    ap.add_argument("--inception-weights", default=None, help="pt_inception-2015-12-05-6726825d.pth 路径")
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--floor-samples", type=int, nargs="*", default=[10000, 25250],
                    help="真实数据 FID 下限对应的样本数，传空列表则不算")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    load_meta(data_dir)
    out = Path(args.out) if args.out else data_dir / f"fid_ref_{args.split}.npz"
    model = load_inception(device, args.inception_weights)

    images = open_images(data_dir, args.split)
    print(f"reference split={args.split}: {len(images)} images")
    feats = features_of(model, images, np.arange(len(images)), device, args.batch_size)
    mu, sigma = stats_from_features(feats)
    save_stats(out, mu, sigma, len(images))
    info = {"split": args.split, "n": len(images), "stats": out.name,
            "created": datetime.datetime.now().isoformat(timespec="seconds"), "floor": {}}

    if args.floor_samples and args.split == "test":
        train = open_images(data_dir, "train")
        rng = np.random.default_rng(args.seed)
        n_max = min(max(args.floor_samples), len(train))
        pick = rng.choice(len(train), size=n_max, replace=False)
        print(f"floor: features of {n_max} random train images")
        tf = features_of(model, train, pick, device, args.batch_size)
        for n in args.floor_samples:
            n = min(n, len(train))
            m, s = stats_from_features(tf[:n])
            fid = frechet_distance(m, s, mu, sigma)
            info["floor"][str(n)] = fid
            print(f"  real-data floor FID(train {n} vs {args.split} ref) = {fid:.3f}")
    write_json(out.with_suffix(".json"), info)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
