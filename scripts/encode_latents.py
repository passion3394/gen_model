#!/usr/bin/env python3
"""用 SD-VAE 把训练图像编码成潜变量后验 (mean, std)，支持 torchrun 多卡。

输出 DATA_DIR/train_latents.npy，形状 (N, F, 8, 32, 32) float32：
  F=2（默认）时 [:, 0] 是原图，[:, 1] 是水平翻转图（训练时随机二选一做翻转增广）；--no-flip 时 F=1。
训练时再从后验采样并乘 0.18215，和 REPA 的做法相同。编码用 fp32（允许 TF32）。

用法：python -m torch.distributed.run --nproc_per_node=8 scripts/encode_latents.py --data-dir ... --vae ...
"""
import argparse
import datetime
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gen_model import dist_utils as du  # noqa: E402
from gen_model.data import load_meta, open_images  # noqa: E402
from gen_model.encoders import VAE_SCALE, load_vae, vae_encode_moments  # noqa: E402
from gen_model.utils import write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--vae", required=True, help="SD-VAE 目录或 HF id（stabilityai/sd-vae-ft-ema）")
    ap.add_argument("--batch-size", type=int, default=64, help="每卡 batch（会同时编码原图和翻转图）")
    ap.add_argument("--no-flip", action="store_true", help="不编码水平翻转版本")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rank, world, _, device = du.init_distributed()
    data_dir = Path(args.data_dir)
    meta = load_meta(data_dir)
    out_path, marker = data_dir / "train_latents.npy", data_dir / "latents_meta.json"
    if marker.is_file() and not args.overwrite:
        if rank == 0:
            print(f"{marker} 已存在，跳过（需要重做请加 --overwrite）")
        du.cleanup()
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    images = open_images(data_dir, "train")
    n, res = images.shape[0], images.shape[1]
    nflip = 1 if args.no_flip else 2
    shape = (n, nflip, 8, res // 8, res // 8)
    if rank == 0:
        if marker.exists():
            marker.unlink()
        mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=shape)
        del mm
        print(f"encoding {n} images x {nflip} -> {out_path} {shape}, world={world}", flush=True)
    du.barrier()
    latents = np.load(out_path, mmap_mode="r+")
    vae = load_vae(args.vae, device)

    my_idx = np.arange(rank, n, world)
    t0, stat_sum, stat_sq, stat_n = time.time(), 0.0, 0.0, 0
    n_batches = (len(my_idx) + args.batch_size - 1) // args.batch_size
    for bi, s in enumerate(range(0, len(my_idx), args.batch_size)):
        idx = my_idx[s:s + args.batch_size]
        x = torch.from_numpy(np.ascontiguousarray(images[idx])).to(device).permute(0, 3, 1, 2)
        views = [x] if nflip == 1 else [x, x.flip(-1)]
        moments = torch.stack([vae_encode_moments(vae, v) for v in views], dim=1)  # (B,F,8,h,w)
        latents[idx] = moments.cpu().numpy()
        mean = moments[:, 0, :4] * VAE_SCALE
        stat_sum += mean.sum().item()
        stat_sq += (mean ** 2).sum().item()
        stat_n += mean.numel()
        if rank == 0 and ((bi + 1) % 50 == 0 or bi + 1 == n_batches):
            el = time.time() - t0
            print(f"  rank0 {bi + 1}/{n_batches} batches, {el:.0f}s, eta {el / (bi + 1) * (n_batches - bi - 1):.0f}s",
                  flush=True)
    latents.flush()
    del latents

    # 汇总缩放后潜变量（后验均值）的全局均值/标准差，用于检查 0.18215 是否合适（期望 std 接近 1）
    st = torch.tensor([stat_sum, stat_sq, float(stat_n)], dtype=torch.float64, device=device)
    st = du.all_reduce_mean(st) * world
    mean_all = (st[0] / st[2]).item()
    std_all = (st[1] / st[2] - mean_all ** 2).clamp_min(0).sqrt().item()
    du.barrier()
    if rank == 0:
        write_json(marker, {
            "file": out_path.name, "shape": list(shape), "dtype": "float32", "content": "posterior [mean(4), std(4)]",
            "flip": nflip == 2, "vae": str(args.vae), "scale": VAE_SCALE,
            "scaled_mean_stats": {"mean": mean_all, "std": std_all},
            "num_classes": meta["num_classes"], "created": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        print(f"done in {time.time() - t0:.0f}s; scaled latent mean={mean_all:.4f} std={std_all:.4f}")
    du.cleanup()


if __name__ == "__main__":
    main()
