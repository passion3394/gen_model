#!/usr/bin/env python3
"""最终评测：加载 checkpoint（默认用 EMA 权重），多卡生成 N 张图，计算对测试集（和训练集，如果有统计量）的 FID。

默认 N = 测试集大小（25,250，每类 250 张，与参考集一致）、SDE 250 步、不用 CFG，对应 REPA 论文表格的设置
（论文用 50k 样本和 ImageNet 训练集统计量，这里换成 Food-101 测试集）。
测试集 FID 明显高于训练集 FID 时，说明模型在记忆训练图。

用法：python -m torch.distributed.run --nproc_per_node=8 scripts/sample_fid.py --ckpt RUN/ckpt/best.pt ...
结果写到 RUN/eval/<tag>.json 和 <tag>_grid.png。
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from gen_model import dist_utils as du  # noqa: E402
from gen_model.data import load_meta  # noqa: E402
from gen_model.encoders import load_vae  # noqa: E402
from gen_model.evaluation import SamplerConfig, fid_against, generate_features, parse_dtype  # noqa: E402
from gen_model.fid import load_inception, load_stats  # noqa: E402
from gen_model.models import build_sit  # noqa: E402
from gen_model.utils import load_checkpoint, read_json, save_image_grid, write_json  # noqa: E402


def build_from_ckpt(ckpt, num_classes, use_ema=True):
    a = ckpt["args"]
    sd = ckpt["ema"] if use_ema else ckpt["model"]
    z_dims, i = [], 0
    while f"projectors.{i}.4.weight" in sd:
        z_dims.append(sd[f"projectors.{i}.4.weight"].shape[0])
        i += 1
    model = build_sit(a["model"], num_classes, class_dropout_prob=a["cfg_prob"], z_dims=z_dims,
                      encoder_depth=a.get("encoder_depth"), projector_dim=a.get("projector_dim", 2048))
    model.load_state_dict(sd)
    return model.eval().requires_grad_(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="ckpt/step_XXXXXXX.pt 或 ckpt/best.pt")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--inception-weights", default=None)
    ap.add_argument("--fid-ref", nargs="*", default=None,
                    help="参考统计量 npz，可多个；默认 DATA_DIR/fid_ref_test.npz（以及存在的 fid_ref_train.npz）")
    ap.add_argument("--num-samples", type=int, default=None, help="默认等于测试集大小")
    ap.add_argument("--sampler", default="sde", choices=["euler", "heun", "sde"])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--guidance-low", type=float, default=0.0)
    ap.add_argument("--guidance-high", type=float, default=1.0)
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"], help="采样时模型前向精度")
    ap.add_argument("--batch-size", type=int, default=250, help="每卡采样 batch")
    ap.add_argument("--vae-batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", action="store_true", help="用非 EMA 权重")
    ap.add_argument("--grid", type=int, default=64, help="保存前多少张样本的拼图（0 不存）")
    ap.add_argument("--out-dir", default=None, help="默认 checkpoint 所在实验目录下的 eval/")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    rank, world, _, device = du.init_distributed()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data_dir = Path(args.data_dir)
    meta = load_meta(data_dir)
    num_classes = meta["num_classes"]
    n = args.num_samples or meta["splits"]["test"]["count"]
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.resolve().parent.parent / "eval"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    refs = [Path(p) for p in args.fid_ref] if args.fid_ref else \
        [p for p in (data_dir / "fid_ref_test.npz", data_dir / "fid_ref_train.npz") if p.is_file()]
    if not refs:
        raise SystemExit("没有找到 FID 参考统计量，请先运行 run/03_ref_stats.sh")

    ckpt = load_checkpoint(ckpt_path)
    if args.raw and "model" not in ckpt:
        raise SystemExit(f"{ckpt_path} 只含 EMA 权重（best.pt），--raw 请改用 step_*.pt")
    step = int(ckpt["step"])
    model = build_from_ckpt(ckpt, num_classes, use_ema=not args.raw).to(device)
    del ckpt
    vae = load_vae(args.vae, device)
    inception = load_inception(device, args.inception_weights)
    sampler = SamplerConfig(method=args.sampler, num_steps=args.steps, cfg_scale=args.cfg_scale,
                            guidance_low=args.guidance_low, guidance_high=args.guidance_high,
                            amp_dtype=parse_dtype(args.dtype))
    tag = args.tag or (f"{ckpt_path.stem}_{'raw' if args.raw else 'ema'}_{args.sampler}{args.steps}"
                       f"_cfg{args.cfg_scale:g}" + (f"_g{args.guidance_low:g}-{args.guidance_high:g}"
                                                    if args.cfg_scale > 1 else "") + f"_n{n}")
    if rank == 0:
        print(f"ckpt={ckpt_path} step={step} world={world} n={n} sampler={sampler.as_dict()}", flush=True)

    t0 = time.time()
    feats, kept = generate_features(model, vae, inception, num_samples=n, num_classes=num_classes, sampler=sampler,
                                    batch_size=args.batch_size, device=device, seed=args.seed,
                                    vae_batch=args.vae_batch, keep_images=args.grid,
                                    log=(lambda m: print(m, flush=True)) if rank == 0 else None)
    if rank == 0:
        result = {"ckpt": str(ckpt_path), "step": step, "weights": "raw" if args.raw else "ema", "num_samples": n,
                  "world_size": world, "sampler": sampler.as_dict(), "seed": args.seed, "fid": {}, "real_floor": {}}
        for ref in refs:
            mu, sigma, ref_n = load_stats(ref)
            name = ref.stem.replace("fid_ref_", "")
            result["fid"][name] = fid_against(feats, mu, sigma)
            floor_json = ref.with_suffix(".json")
            if floor_json.is_file():
                fl = read_json(floor_json).get("floor", {})
                if str(n) in fl:
                    result["real_floor"][name] = fl[str(n)]
            print(f"FID vs {name} (n_ref={ref_n}): {result['fid'][name]:.3f}", flush=True)
        result["seconds"] = time.time() - t0
        write_json(out_dir / f"{tag}.json", result)
        if args.grid and len(kept):
            save_image_grid(kept, out_dir / f"{tag}_grid.png", nrow=8)
        print(f"saved {out_dir / (tag + '.json')} ({result['seconds']:.0f}s)")
    du.barrier()
    du.cleanup()


if __name__ == "__main__":
    main()
