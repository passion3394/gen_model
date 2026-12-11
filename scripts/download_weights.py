#!/usr/bin/env python3
"""下载本工程用到的三份预训练权重，并逐个加载验证。

  SD-VAE         stabilityai/sd-vae-ft-ema   -> WEIGHTS_DIR/sd-vae-ft-ema      （约 335 MB）
  DINOv2-B/14    facebook/dinov2-base        -> WEIGHTS_DIR/dinov2-base        （约 346 MB）
  FID Inception  GitHub pytorch-fid release  -> TORCH_HOME/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth（约 92 MB）

服务器不能联网时，在能联网的机器上运行后把 WEIGHTS_DIR 整个拷过去即可（TORCH_HOME 默认在 WEIGHTS_DIR/torch 下）。
Hugging Face 慢时可设置 HF_ENDPOINT=https://hf-mirror.com。
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from gen_model.fid import FID_WEIGHTS_NAME, FID_WEIGHTS_SHA256_PREFIX, FID_WEIGHTS_URL, sha256_of  # noqa: E402

HF_MODELS = {
    "vae": ("stabilityai/sd-vae-ft-ema", "sd-vae-ft-ema", ["config.json", "diffusion_pytorch_model.safetensors"]),
    "dino": ("facebook/dinov2-base", "dinov2-base", ["config.json", "model.safetensors", "preprocessor_config.json"]),
}


def download_hf(repo_id, local_dir: Path, patterns):
    from huggingface_hub import snapshot_download

    print(f"[hf] {repo_id} -> {local_dir} (endpoint={os.environ.get('HF_ENDPOINT', 'https://huggingface.co')})")
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir), allow_patterns=patterns)


def download_inception(torch_home: Path) -> Path:
    dst = torch_home / "hub" / "checkpoints" / FID_WEIGHTS_NAME
    if dst.is_file() and sha256_of(dst).startswith(FID_WEIGHTS_SHA256_PREFIX):
        print(f"[inception] exists: {dst}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    print(f"[inception] {FID_WEIGHTS_URL} -> {dst}")
    urllib.request.urlretrieve(FID_WEIGHTS_URL, tmp)
    digest = sha256_of(tmp)
    if not digest.startswith(FID_WEIGHTS_SHA256_PREFIX):
        raise SystemExit(f"Inception 权重 sha256 不匹配: {digest}")
    tmp.replace(dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--torch-home", default=None, help="默认 WEIGHTS_DIR/torch")
    ap.add_argument("--only", nargs="*", default=["vae", "dino", "inception"], choices=["vae", "dino", "inception"])
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    wdir = Path(args.weights_dir).expanduser()
    torch_home = Path(args.torch_home).expanduser() if args.torch_home else wdir / "torch"
    wdir.mkdir(parents=True, exist_ok=True)
    for key in ("vae", "dino"):
        if key in args.only:
            repo, sub, patterns = HF_MODELS[key]
            download_hf(repo, wdir / sub, patterns)
    inc_path = download_inception(torch_home) if "inception" in args.only else None
    if args.no_verify:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "vae" in args.only:
        from gen_model.encoders import load_vae, vae_decode_uint8, vae_encode_moments

        vae = load_vae(str(wdir / "sd-vae-ft-ema"), device)
        m = vae_encode_moments(vae, torch.randint(0, 255, (1, 3, 256, 256), dtype=torch.uint8, device=device))
        x = vae_decode_uint8(vae, m[:, :4] * 0.18215)
        print(f"[verify] vae ok: moments {tuple(m.shape)} decode {tuple(x.shape)}")
        del vae
    if "dino" in args.only:
        from gen_model.encoders import DinoV2Encoder

        enc = DinoV2Encoder(str(wdir / "dinov2-base")).to(device)
        f = enc(torch.randint(0, 255, (1, 3, 256, 256), dtype=torch.uint8, device=device))
        print(f"[verify] dinov2 ok: patch tokens {tuple(f.shape)}")
        del enc
    if inc_path is not None:
        from gen_model.fid import inception_features, load_inception

        inc = load_inception(device, str(inc_path))
        f = inception_features(inc, torch.randint(0, 255, (2, 3, 256, 256), dtype=torch.uint8, device=device))
        print(f"[verify] inception ok: features {tuple(f.shape)}")
    print(f"weights ready under {wdir} (TORCH_HOME={torch_home})")


if __name__ == "__main__":
    main()
