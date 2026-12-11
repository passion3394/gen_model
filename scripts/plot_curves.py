#!/usr/bin/env python3
"""画多个实验的 FID 曲线和损失曲线，并比较收敛速度。

收敛对比的算法与 REPA 论文的“加速倍数”一致：取基线（--baseline 指定，默认最后一个 run）的最好 FID 及其步数
S_base，找其他 run 第一次达到不高于该 FID 的步数 S，加速倍数 = S_base / S。

例：python scripts/plot_curves.py --runs RUNS/b2_repa RUNS/b2_base --labels "SiT-B/2+REPA" "SiT-B/2" \
        --floor-json DATA_DIR/fid_ref_test.json --out RUNS/b2_compare.png
同时输出同名 .md 汇总表。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gen_model.utils import read_json, read_jsonl  # noqa: E402


def load_run(run_dir: Path):
    rows = read_jsonl(run_dir / "metrics.jsonl")
    train, evals = {}, {}
    for r in rows:  # 同一步重复时保留最后一条
        (evals if "fid" in r else train)[r["step"]] = r
    train = [train[k] for k in sorted(train)]
    evals = [evals[k] for k in sorted(evals)]
    args = read_json(run_dir / "args.json") if (run_dir / "args.json").is_file() else {}
    return train, evals, args


def ema_smooth(x, alpha):
    out, m = [], None
    for v in x:
        m = v if m is None else alpha * m + (1 - alpha) * v
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", required=True, help="输出 PNG 路径")
    ap.add_argument("--floor-json", default=None, help="compute_ref_stats.py 生成的 fid_ref_test.json，画真实数据下限")
    ap.add_argument("--baseline", type=int, default=-1, help="作为基线的 run 下标")
    ap.add_argument("--smooth", type=float, default=0.9, help="损失曲线 EMA 平滑系数")
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs]
    labels = args.labels if args.labels else [r.name for r in runs]
    data = [load_run(r) for r in runs]
    floor = read_json(args.floor_json).get("floor", {}) if args.floor_json else {}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for (train, evals, a), lab in zip(data, labels):
        if evals:
            axes[0].plot([e["step"] / 1e3 for e in evals], [e["fid"] for e in evals], marker="o", ms=3, label=lab)
        if train:
            st = [r["step"] / 1e3 for r in train]
            axes[1].plot(st, ema_smooth([r["loss_denoise"] for r in train], args.smooth), label=lab)
            if a.get("repa"):
                axes[2].plot(st, ema_smooth([r["loss_proj"] for r in train], args.smooth), label=lab)
    n_eval = {e.get("eval_samples") for _, evals, _ in data for e in evals}
    if len(n_eval) == 1 and str(next(iter(n_eval))) in floor:
        n = next(iter(n_eval))
        axes[0].axhline(floor[str(n)], ls="--", c="gray", label=f"real-data floor (n={n})")
    axes[0].set(title="FID vs test set (EMA)", xlabel="step (k)", ylabel="FID", yscale="log")
    axes[1].set(title="denoising loss (v-MSE)", xlabel="step (k)")
    axes[2].set(title="REPA projection loss (-cos)", xlabel="step (k)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)

    # ---------------------------------------------------------- 汇总表
    lines = ["| run | steps | best FID (step) | last FID | img/s (median) | wall-clock h |", "|---|---|---|---|---|---|"]
    for (train, evals, _), lab in zip(data, labels):
        last_step = max([r["step"] for r in train] + [e["step"] for e in evals] + [0])
        if evals:
            b = min(evals, key=lambda e: e["fid"])
            best_s, last_fid = f"{b['fid']:.2f} ({b['step']})", f"{evals[-1]['fid']:.2f}"
        else:
            best_s = last_fid = "-"
        ips = f"{np.median([r['imgs_per_sec'] for r in train]):.0f}" if train else "-"
        times = [r["time"] for r in train + evals if "time" in r]
        hours = f"{(max(times) - min(times)) / 3600:.1f}" if len(times) > 1 else "-"
        lines.append(f"| {lab} | {last_step} | {best_s} | {last_fid} | {ips} | {hours} |")
    base_evals = data[args.baseline][1]
    if base_evals and len(data) > 1:
        b = min(base_evals, key=lambda e: e["fid"])
        lines += ["", f"基线 {labels[args.baseline]} 最好 FID {b['fid']:.2f} 出现在 step {b['step']}："]
        for i, ((_, evals, _), lab) in enumerate(zip(data, labels)):
            if i == (args.baseline % len(data)):
                continue
            hit = next((e for e in evals if e["fid"] <= b["fid"]), None)
            if hit is None:
                lines.append(f"- {lab}：尚未达到该 FID")
            else:
                lines.append(f"- {lab}：step {hit['step']} 达到（FID {hit['fid']:.2f}），加速 {b['step'] / hit['step']:.1f}×")
    text = "\n".join(lines)
    out.with_suffix(".md").write_text(text + "\n")
    print(text)
    print(f"saved {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
