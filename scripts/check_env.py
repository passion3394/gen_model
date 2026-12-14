#!/usr/bin/env python3
"""运行前检查：Python 包、GPU、预训练权重、数据集目录和预处理进度。只读，不写文件，单卡约 20 秒。

每一项打印 [ok] 或 [FAIL]，FAIL 后面给出修复命令；最后告诉你下一步该跑哪个 run/*.sh。
用法：bash run/check_env.sh（路径取自 run/env.sh）
"""
import argparse
import importlib
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROBLEMS = []


def ok(msg):
    print(f"  [ok]   {msg}")


def fail(msg, fix):
    print(f"  [FAIL] {msg}\n         修复: {fix}")
    PROBLEMS.append(msg)


def short_err(e):
    return traceback.format_exception_only(type(e), e)[-1].strip().splitlines()[0][:200]


def check_packages():
    print("1) Python 包")
    print(f"  python {sys.version.split()[0]}  ({sys.executable})")
    import shutil

    for cmd, use, pkg in (("setsid", "run/04–06 用它让任务与终端脱离", "util-linux"),
                          ("ps", "run/stop.sh、status.sh 用它查找任务的进程", "procps")):
        if shutil.which(cmd):
            ok(f"{cmd}（{use}）")
        else:
            fail(f"缺少 {cmd} 命令（{use}）", f"apt-get install -y {pkg}")
    required = [("torch", "按服务器 CUDA 版本安装"), ("torchvision", "按服务器 CUDA 版本安装"),
                ("numpy", "pip install numpy"), ("PIL", "pip install pillow"),
                ("safetensors", "pip install --no-deps safetensors"),
                ("pytorch_fid", "pip install --no-deps pytorch-fid==0.3.0"),
                ("matplotlib", "pip install matplotlib")]
    optional = [("pyarrow", "只有 parquet 布局的数据需要"), ("huggingface_hub", "只有 run/00_download_weights.sh 需要")]
    for mod, fix in required:
        try:
            m = importlib.import_module(mod)
            ok(f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            fail(f"import {mod}: {short_err(e)}", fix)
    for mod, note in optional:
        try:
            m = importlib.import_module(mod)
            ok(f"{mod} {getattr(m, '__version__', '')}（可选：{note}）")
        except Exception as e:  # noqa: BLE001
            print(f"  [--]   {mod} 不可用（可选：{note}）: {short_err(e)}")
    print("  本工程不使用 diffusers / transformers，它们的版本冲突不影响运行")


def check_gpu():
    print("2) GPU")
    import torch

    if not torch.cuda.is_available():
        fail("torch.cuda.is_available() 为 False", "检查驱动、CUDA_VISIBLE_DEVICES 和 torch 是否为 GPU 版")
        return None
    n = torch.cuda.device_count()
    names = {}
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        names.setdefault((p.name, p.total_memory // 2 ** 20), []).append(i)
    for (name, mem), ids in names.items():
        ok(f"{len(ids)} × {name}，{mem} MiB（GPU {ids}）")
    print(f"  torch {torch.__version__}，CUDA {torch.version.cuda}，bf16 {torch.cuda.is_bf16_supported()}，"
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(未设置)')}")
    try:
        ok(f"NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}")
    except Exception as e:  # noqa: BLE001
        fail(f"NCCL 不可用: {short_err(e)}", "多卡训练需要带 NCCL 的 torch")
    if n < 8:
        print(f"  [--]   只看到 {n} 张卡；Run 1 默认用 GPU 0-7（REPA_GPUS / BASE_GPUS 可改）")
    return torch.device("cuda", 0)


def check_weights(args, device):
    print("3) 预训练权重")
    import torch

    dev = device or torch.device("cpu")
    img = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8, device=dev)
    try:
        from gen_model.encoders import load_vae, vae_decode_uint8, vae_encode_moments

        vae = load_vae(args.vae, dev)
        m = vae_encode_moments(vae, img)
        x = vae_decode_uint8(vae, m[:, :4] * 0.18215)
        ok(f"SD-VAE {args.vae}: moments {tuple(m.shape)}，decode {tuple(x.shape)}")
        del vae
    except Exception as e:  # noqa: BLE001
        fail(f"SD-VAE {args.vae}: {short_err(e)}", "运行 run/00_download_weights.sh，或把本机 /data/weights 拷到 WEIGHTS_DIR")
    try:
        from gen_model.encoders import DinoV2Encoder

        enc = DinoV2Encoder(args.dino).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            f = enc(img)
        ok(f"DINOv2 {args.dino}: patch tokens {tuple(f.shape)}")
        del enc
    except Exception as e:  # noqa: BLE001
        fail(f"DINOv2 {args.dino}: {short_err(e)}", "运行 run/00_download_weights.sh，或把本机 /data/weights 拷到 WEIGHTS_DIR")
    w = Path(args.inception_weights)
    if not w.is_file():
        fail(f"Inception 权重不存在: {w}", "运行 run/00_download_weights.sh，或拷贝 pt_inception-2015-12-05-6726825d.pth")
        return
    try:
        from gen_model.fid import FID_WEIGHTS_SHA256_PREFIX, inception_features, load_inception, sha256_of

        if not sha256_of(w).startswith(FID_WEIGHTS_SHA256_PREFIX):
            fail(f"Inception 权重 sha256 不对: {w}", "重新下载（文件可能不完整）")
            return
        inc = load_inception(dev, str(w))
        f = inception_features(inc, img.repeat(2, 1, 1, 1))
        ok(f"Inception {w.name}: features {tuple(f.shape)}")
    except Exception as e:  # noqa: BLE001
        fail(f"Inception: {short_err(e)}", "pip install --no-deps pytorch-fid==0.3.0")


def check_data(args):
    print("4) 数据集与预处理进度")
    root, data_dir = Path(args.food101_root), Path(args.data_dir)
    nxt = None
    if root.is_dir():
        try:
            from prepare_food101 import detect_layout

            layout = detect_layout(root) if args.layout == "auto" else args.layout
            ok(f"FOOD101_ROOT={root}，布局 {layout}")
        except BaseException as e:  # detect_layout 识别失败时 SystemExit
            fail(f"FOOD101_ROOT={root} 无法识别布局: {e}", "见 README“路径接口”里的三种布局，或设置 FOOD101_LAYOUT")
    elif not (data_dir / "meta.json").is_file():
        fail(f"FOOD101_ROOT 不存在: {root}", "把数据集放到这里，或 export FOOD101_ROOT=实际路径")
    steps = [("meta.json", "01_prepare_data.sh", "预处理（裁剪后的图像数组）"),
             ("latents_meta.json", "02_encode_latents.sh", "SD-VAE 潜变量"),
             ("fid_ref_test.npz", "03_ref_stats.sh", "FID 参考统计量（测试集）"),
             ("fid_ref_train.npz", "03_ref_stats.sh", "FID 参考统计量（训练集）")]
    for fname, script, desc in steps:
        if (data_dir / fname).is_file():
            ok(f"{desc}: {data_dir / fname}")
        else:
            extra = ""
            if fname == "latents_meta.json" and (data_dir / "train_latents.npy").is_file():
                extra = "（train_latents.npy 存在但没有完成标记，上次编码中断了，重新运行即可）"
            print(f"  [--]   {desc}: 未完成{extra}")
            nxt = nxt or script
    return nxt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food101-root", required=True)
    ap.add_argument("--layout", default="auto")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--dino", required=True)
    ap.add_argument("--inception-weights", required=True)
    args = ap.parse_args()

    check_packages()
    try:
        device = check_gpu()
    except Exception as e:  # noqa: BLE001
        fail(f"GPU 检查出错: {short_err(e)}", "检查 torch 安装")
        device = None
    check_weights(args, device)
    nxt = check_data(args)
    print()
    if PROBLEMS:
        print(f"有 {len(PROBLEMS)} 项未通过，按上面的“修复”处理后重新运行 bash run/check_env.sh")
        sys.exit(1)
    if nxt:
        print(f"环境检查通过。下一步：bash run/{nxt}")
    else:
        print("环境检查通过，预处理已完成。建议先 NPROC=8 bash run/smoke_test.sh，再开始 run/04 / run/05")


if __name__ == "__main__":
    main()
