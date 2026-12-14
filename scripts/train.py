#!/usr/bin/env python3
"""SiT / SiT+REPA 训练（Food-101 潜空间，类条件）。DDP + bf16 autocast，单进程也能跑。

默认超参与 REPA 官方一致：AdamW lr 1e-4、无 weight decay、全局 batch 256、梯度裁剪 1.0、EMA 0.9999、
线性插值 + v 预测、t~U(0,1)、标签丢弃 0.1、λ_proj = 0.5、DINOv2-B 对齐第 encoder_depth 层。
与官方不同的是：默认开水平翻转（官方没有，--no-hflip 关闭）；训练用 bf16（官方 fp16 + loss scaling）。

周期评测：每 --eval-every 步用 EMA 模型生成 --eval-samples 张图，算对测试集参考统计量的 FID，写入
metrics.jsonl，保存固定噪声的样本拼图；FID 刷新最好成绩时另存 best.pt（只含 EMA 权重）。
--early-stop-patience K：连续 K 次评测 FID 没有刷新最好成绩就停止（Run 2 “FID 开始变差就停”）。

输出目录 RESULTS_DIR/EXP_NAME/：args.json、log.txt、metrics.jsonl、status.json、ckpt/step_XXXXXXX.pt、
ckpt/best.pt、samples/step_XXXXXXX.png。同名实验再次启动时默认从最新 checkpoint 续训（--resume auto）。
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from gen_model import dist_utils as du  # noqa: E402
from gen_model.data import InfiniteShardSampler, LatentImageDataset, load_meta  # noqa: E402
from gen_model.encoders import DinoV2Encoder, load_vae, sample_latents  # noqa: E402
from gen_model.evaluation import SamplerConfig, fid_against, generate_features, parse_dtype, sample_grid  # noqa: E402
from gen_model.fid import load_inception, load_stats  # noqa: E402
from gen_model.models import SIT_CONFIGS, build_sit, count_params  # noqa: E402
from gen_model.transport import interpolate, projection_loss, sample_time  # noqa: E402
from gen_model.utils import (append_jsonl, atomic_torch_save, load_checkpoint, read_jsonl,  # noqa: E402
                             restore_cpu_affinity, save_image_grid, setup_logger, write_json)

# 续训时必须一致的参数（决定模型结构/训练目标）
ARCH_KEYS = ["model", "repa", "encoder_depth", "projector_dim", "cfg_prob"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("路径")
    g.add_argument("--data-dir", required=True, help="预处理产物目录（DATA_DIR）")
    g.add_argument("--results-dir", required=True, help="实验输出根目录（RUNS_DIR）")
    g.add_argument("--exp-name", required=True)
    g.add_argument("--vae", required=True, help="SD-VAE 目录或 HF id，评测解码用")
    g.add_argument("--dino", default=None, help="DINOv2 目录或 HF id（facebook/dinov2-base），--repa 时必填")
    g.add_argument("--inception-weights", default=None, help="FID Inception 权重文件；不填则从 $TORCH_HOME 读取")
    g.add_argument("--fid-ref", default=None, help="FID 参考统计量，默认 DATA_DIR/fid_ref_test.npz")

    g = ap.add_argument_group("模型")
    g.add_argument("--model", default="SiT-B/2", choices=list(SIT_CONFIGS))
    g.add_argument("--repa", action=argparse.BooleanOptionalAction, default=False, help="是否加 REPA 对齐损失")
    g.add_argument("--encoder-depth", type=int, default=None, help="对齐第几层（默认 B/2=4，L/2、XL/2=8）")
    g.add_argument("--proj-coeff", type=float, default=0.5, help="REPA 损失权重 λ")
    g.add_argument("--projector-dim", type=int, default=2048)
    g.add_argument("--dino-dtype", default="fp16", choices=["fp16", "bf16", "fp32"],
                   help="DINOv2 前向的 autocast 精度。fp16 与 REPA 相同、和 bf16 一样快；bf16 下少数 token 的目标方向"
                        "偏差很大（实测与 fp32 的余弦最低 0.19，fp16 为 0.97）")
    g.add_argument("--cfg-prob", type=float, default=0.1, help="训练时标签丢弃概率（CFG 用）")

    g = ap.add_argument_group("优化")
    g.add_argument("--global-batch-size", type=int, default=256)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--adam-beta1", type=float, default=0.9)
    g.add_argument("--adam-beta2", type=float, default=0.999)
    g.add_argument("--adam-eps", type=float, default=1e-8)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--ema-decay", type=float, default=0.9999)
    g.add_argument("--max-steps", type=int, default=200000)
    g.add_argument("--weighting", default="uniform", choices=["uniform", "lognormal"], help="t 的采样分布")
    g.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True, help="随机水平翻转增广")
    g.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    g.add_argument("--grad-comm", default="fp32", choices=["fp32", "bf16"],
                   help="DDP 梯度 all-reduce 精度；bf16 通信量减半，PCIe 多卡时可以试")
    g.add_argument("--compile", action="store_true", help="torch.compile 训练模型")
    g.add_argument("--num-workers", type=int, default=4, help="每个 rank 的 DataLoader worker 数")
    g.add_argument("--seed", type=int, default=0)

    g = ap.add_argument_group("日志与 checkpoint")
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--ckpt-every", type=int, default=10000)
    g.add_argument("--keep-ckpts", type=int, default=3, help="保留最近几个 step_*.pt（best.pt 另存不计）")
    g.add_argument("--resume", default="auto", help="auto：有 checkpoint 就续训；none：从头训；或 checkpoint 路径")

    g = ap.add_argument_group("周期评测（FID）")
    g.add_argument("--eval-every", type=int, default=10000, help="0 表示不评测")
    g.add_argument("--eval-samples", type=int, default=10000)
    g.add_argument("--eval-sampler", default="sde", choices=["euler", "heun", "sde"])
    g.add_argument("--eval-steps", type=int, default=50)
    g.add_argument("--eval-cfg", type=float, default=1.0)
    g.add_argument("--eval-batch", type=int, default=250, help="每卡采样 batch")
    g.add_argument("--eval-vae-batch", type=int, default=32, help="VAE 解码小批大小（256² 下每张约 250 MB 激活）")
    g.add_argument("--eval-dtype", default="bf16", choices=["bf16", "fp32"])
    g.add_argument("--eval-seed", type=int, default=0)
    g.add_argument("--grid-samples", type=int, default=32, help="每次评测保存的固定噪声样本数（0 不存）")
    g.add_argument("--early-stop-patience", type=int, default=0, help="连续多少次评测没刷新最好 FID 就停（0 关闭）")
    return ap.parse_args()


def find_resume(resume, ckpt_dir: Path):
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    if resume == "auto":
        return ckpts[-1] if ckpts else None
    if resume == "none":
        if ckpts:
            raise SystemExit(f"{ckpt_dir} 里已有 checkpoint，--resume none 会覆盖实验记录；请换 --exp-name")
        return None
    p = Path(resume)
    if not p.is_file():
        raise SystemExit(f"--resume 指定的文件不存在: {p}")
    return p


def main():
    args = parse_args()
    rank, world, _, device = du.init_distributed()
    if args.global_batch_size % world:
        raise SystemExit(f"全局 batch {args.global_batch_size} 不能被卡数 {world} 整除")
    if args.repa and not args.dino:
        raise SystemExit("--repa 需要 --dino（DINOv2 权重路径）")
    local_batch = args.global_batch_size // world
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed = args.seed * world + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data_dir = Path(args.data_dir)
    run_dir = Path(args.results_dir) / args.exp_name
    ckpt_dir, samples_dir = run_dir / "ckpt", run_dir / "samples"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        samples_dir.mkdir(parents=True, exist_ok=True)
    du.barrier()
    logger = setup_logger(run_dir / "log.txt", rank)
    log = logger.info
    metrics_path = run_dir / "metrics.jsonl"

    meta = load_meta(data_dir)
    num_classes = meta["num_classes"]
    do_eval = args.eval_every > 0
    fid_ref = Path(args.fid_ref) if args.fid_ref else data_dir / "fid_ref_test.npz"
    if do_eval and not fid_ref.is_file():
        raise SystemExit(f"FID 参考统计量 {fid_ref} 不存在，请先运行 scripts/compute_ref_stats.py（run/03_ref_stats.sh）")

    # ---------------------------------------------------------- 续训
    ckpt_path = find_resume(args.resume, ckpt_dir)
    ckpt = load_checkpoint(ckpt_path) if ckpt_path else None
    if ckpt is not None:
        old = ckpt["args"]
        bad = [k for k in ARCH_KEYS if old.get(k) != getattr(args, k)]
        if bad:
            raise SystemExit(f"续训参数与 checkpoint 不一致: {[(k, old.get(k), getattr(args, k)) for k in bad]}")

    # ---------------------------------------------------------- 模型
    dino = DinoV2Encoder(args.dino, resolution=meta["resolution"]).to(device) if args.repa else None
    z_dims = [dino.embed_dim] if args.repa else []
    model = build_sit(args.model, num_classes, class_dropout_prob=args.cfg_prob, z_dims=z_dims,
                      encoder_depth=args.encoder_depth, projector_dim=args.projector_dim).to(device)
    if args.repa:
        res = meta["resolution"]
        n_dino = (224 * max(1, res // 256) // 14) ** 2
        if n_dino != model.num_patches:
            raise SystemExit(f"DINOv2 token 数 {n_dino} 与 SiT token 数 {model.num_patches} 不一致")
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.adam_beta1, args.adam_beta2),
                            eps=args.adam_eps, weight_decay=args.weight_decay, fused=device.type == "cuda")
    start_step = 0
    best = {"fid": None, "step": None, "bad_evals": 0}
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"])
        best = ckpt.get("best", best)
        del ckpt
    raw_model = model
    train_model = model
    if world > 1:
        train_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                          broadcast_buffers=False)
        if args.grad_comm == "bf16":
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

            train_model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
    if ckpt_path is None:
        # EMA 是在 DDP 构造之前 deepcopy 的。DDP 构造时只把 rank 0 的参数广播给训练模型，各 rank 的 EMA
        # 仍带着各自的随机初始化（每个 rank 种子不同），而评测时每个 rank 都用自己的 EMA 生成样本。
        # 这里用同步后的权重重置 EMA（与 DiT 的 update_ema(ema, model, decay=0) 作用相同）。
        ema.load_state_dict(raw_model.state_dict())
    if not (du.check_same_across_ranks(raw_model) and du.check_same_across_ranks(ema)):
        raise SystemExit("模型或 EMA 权重在各 rank 上不一致")
    if args.compile:
        train_model = torch.compile(train_model)
    ema_params, model_params = list(ema.parameters()), list(raw_model.parameters())

    # ---------------------------------------------------------- 数据
    ds = LatentImageDataset(data_dir, load_images=args.repa, hflip=args.hflip)
    sampler = InfiniteShardSampler(len(ds), rank, world, local_batch, seed=args.seed, start_step=start_step)
    loader = DataLoader(ds, batch_size=local_batch, sampler=sampler, num_workers=args.num_workers,
                        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
                        prefetch_factor=4 if args.num_workers > 0 else None, worker_init_fn=restore_cpu_affinity)
    data_iter = iter(loader)

    # ---------------------------------------------------------- 评测组件
    eval_sampler = SamplerConfig(method=args.eval_sampler, num_steps=args.eval_steps, cfg_scale=args.eval_cfg,
                                 amp_dtype=parse_dtype(args.eval_dtype))
    vae = inception = ref_mu = ref_sigma = None
    if do_eval:
        vae = load_vae(args.vae, device)
        inception = load_inception(device, args.inception_weights)
        ref_mu, ref_sigma, ref_n = load_stats(fid_ref)

    # ---------------------------------------------------------- 启动信息
    if rank == 0:
        write_json(run_dir / "args.json", {**vars(args), "world_size": world, "local_batch": local_batch,
                                           "num_classes": num_classes, "resumed_from": str(ckpt_path) if ckpt_path else None})
        # 清掉起点之后的旧记录：续训时丢掉 checkpoint 之后的，从头训练时（之前的运行没撑到第一个 checkpoint
        # 就被中断）全部丢掉，避免曲线上混进上一次运行的点
        if metrics_path.is_file():
            rows = [r for r in read_jsonl(metrics_path) if r.get("step", 0) <= start_step]
            with open(metrics_path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for p in samples_dir.glob("step_*.png"):
            if int(p.stem.split("_")[1]) > start_step:
                p.unlink()
        if start_step == 0 and (ckpt_dir / "best.pt").is_file():
            (ckpt_dir / "best.pt").unlink()  # 上一次被中断的运行留下的，不属于这次训练
    n_params = count_params(raw_model)
    n_proj = sum(p.numel() for p in raw_model.projectors.parameters())
    log(f"run_dir={run_dir}")
    log(f"model={args.model} params={n_params / 1e6:.1f}M (projector {n_proj / 1e6:.1f}M) repa={args.repa} "
        f"encoder_depth={raw_model.encoder_depth if args.repa else '-'} proj_coeff={args.proj_coeff if args.repa else 0}")
    log(f"world={world} backend={du.backend()} global_batch={args.global_batch_size} local_batch={local_batch} "
        f"train_images={len(ds)} steps/epoch={sampler.steps_per_epoch} hflip={ds.hflip} classes={num_classes}")
    if do_eval:
        log(f"eval every {args.eval_every} steps: {args.eval_samples} samples, {eval_sampler.as_dict()}, "
            f"ref={fid_ref} (n={ref_n})")
    log(f"start_step={start_step} max_steps={args.max_steps}" + (f" resumed from {ckpt_path}" if ckpt_path else ""))

    def run_eval(step):
        t0 = time.time()
        ema.eval()
        feats, _ = generate_features(ema, vae, inception, num_samples=args.eval_samples, num_classes=num_classes,
                                     sampler=eval_sampler, batch_size=args.eval_batch, device=device,
                                     seed=args.eval_seed, vae_batch=args.eval_vae_batch,
                                     log=log if rank == 0 else None)
        fid = fid_against(feats, ref_mu, ref_sigma) if rank == 0 else None
        fid = du.broadcast_object(fid)
        if rank == 0 and args.grid_samples > 0:
            grid = sample_grid(ema, vae, num_classes=num_classes, sampler=eval_sampler, device=device,
                               n=args.grid_samples, vae_batch=args.eval_vae_batch)
            save_image_grid(grid, samples_dir / f"step_{step:07d}.png", nrow=8)
        du.barrier()
        return fid, time.time() - t0

    def save_ckpt(step):
        if rank == 0:
            state = {"model": raw_model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                     "step": step, "args": vars(args), "best": best, "world_size": world}
            atomic_torch_save(state, ckpt_dir / f"step_{step:07d}.pt")
            for old in sorted(ckpt_dir.glob("step_*.pt"))[:-args.keep_ckpts]:
                old.unlink()
            log(f"saved checkpoint step {step}")
        du.barrier()

    def write_status(state, step):
        if rank == 0:
            write_json(run_dir / "status.json", {"state": state, "step": step, "best_fid": best["fid"],
                                                 "best_step": best["step"], "time": time.strftime("%Y-%m-%d %H:%M:%S")})

    # 先用极小规模走一遍评测流程，尽早暴露权重路径/显存等问题，而不是训练几小时后才报错
    if do_eval:
        sanity = SamplerConfig(method="sde", num_steps=2, amp_dtype=eval_sampler.amp_dtype)
        generate_features(ema, vae, inception, num_samples=2 * world, num_classes=num_classes, sampler=sanity,
                          batch_size=2, device=device, seed=0)
        du.barrier()
        log("eval pipeline sanity check passed")

    # ---------------------------------------------------------- 训练循环
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else None
    dino_dtype = parse_dtype(args.dino_dtype)
    acc = torch.zeros(4, device=device)
    acc_n, t_log = 0, time.time()
    step, stop_reason = start_step, None
    write_status("running", step)
    train_model.train()
    while step < args.max_steps:
        imgs, moments, y = next(data_iter)
        moments = moments.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x0 = sample_latents(moments)
        target = None
        if args.repa:
            imgs = imgs.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dino_dtype or torch.float32, enabled=dino_dtype is not None):
                target = dino(imgs)
        t = sample_time(x0.shape[0], device, args.weighting)
        noise = torch.randn_like(x0)
        xt, v_target = interpolate(x0, noise, t)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            v_pred, zs = train_model(xt, t, y)
        loss_dn = F.mse_loss(v_pred.float(), v_target)
        loss_proj = projection_loss(zs, [target]) if args.repa else torch.zeros((), device=device)
        loss = loss_dn + args.proj_coeff * loss_proj if args.repa else loss_dn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.max_grad_norm)
        opt.step()
        torch._foreach_lerp_(ema_params, model_params, 1.0 - args.ema_decay)
        step += 1
        acc += torch.stack([loss.detach(), loss_dn.detach(), loss_proj.detach(), grad_norm.detach().float()])
        acc_n += 1

        if step % args.log_every == 0 or step == args.max_steps:
            vals = (du.all_reduce_mean(acc) / acc_n).tolist()
            el = time.time() - t_log
            sps = acc_n / el
            if not all(math.isfinite(v) for v in vals):
                raise RuntimeError(f"step {step}: loss/grad 出现 NaN/Inf: {vals}")
            rec = {"step": step, "loss": vals[0], "loss_denoise": vals[1], "loss_proj": vals[2],
                   "grad_norm": vals[3], "steps_per_sec": sps, "imgs_per_sec": sps * args.global_batch_size,
                   "epoch": step / sampler.steps_per_epoch, "time": time.time(),
                   "mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0}
            if rank == 0:
                append_jsonl(metrics_path, rec)
                eta_h = (args.max_steps - step) / max(sps, 1e-9) / 3600
                log(f"step {step:7d} | loss {vals[0]:.4f} dn {vals[1]:.4f} proj {vals[2]:.4f} | gn {vals[3]:.3f} | "
                    f"{sps:.2f} it/s {rec['imgs_per_sec']:.0f} img/s | mem {rec['mem_gb']:.1f}G | "
                    f"ep {rec['epoch']:.1f} | eta {eta_h:.1f}h (train only)")
            acc.zero_()
            acc_n, t_log = 0, time.time()

        if do_eval and (step % args.eval_every == 0 or step == args.max_steps):
            fid, dt = run_eval(step)
            improved = best["fid"] is None or fid < best["fid"]
            if improved:
                best.update(fid=fid, step=step, bad_evals=0)
                if rank == 0:
                    atomic_torch_save({"ema": ema.state_dict(), "step": step, "fid": fid, "args": vars(args)},
                                      ckpt_dir / "best.pt")
            else:
                best["bad_evals"] += 1
            if rank == 0:
                append_jsonl(metrics_path, {"step": step, "fid": fid, "eval_samples": args.eval_samples,
                                            "eval_sampler": eval_sampler.as_dict(), "eval_seconds": dt,
                                            "best_fid": best["fid"], "best_step": best["step"], "time": time.time()})
            log(f"[eval] step {step} FID {fid:.3f} (best {best['fid']:.3f} @ {best['step']}, "
                f"no-improve {best['bad_evals']}) {dt:.0f}s")
            if args.early_stop_patience > 0 and best["bad_evals"] >= args.early_stop_patience:
                stop_reason = f"early stop: FID 连续 {best['bad_evals']} 次未刷新最好成绩"
            t_log = time.time()  # 评测时间不计入训练吞吐

        if step % args.ckpt_every == 0 or step == args.max_steps or stop_reason:
            save_ckpt(step)
            write_status("running", step)
            t_log = time.time()
        if stop_reason:
            log(stop_reason)
            break

    write_status("early_stopped" if stop_reason else "finished", step)
    log(f"done at step {step}; best FID {best['fid']} @ {best['step']}")
    du.cleanup()


if __name__ == "__main__":
    main()
