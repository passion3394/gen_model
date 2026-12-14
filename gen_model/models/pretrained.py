"""预训练权重的定位与读取：本地目录优先；不是本地目录时当作 Hugging Face repo id 下载（只有这时才导入 huggingface_hub）。"""
from pathlib import Path

import torch


def resolve_pretrained_dir(path_or_repo, filenames) -> Path:
    p = Path(str(path_or_repo)).expanduser()
    if p.is_dir():
        return p
    s = str(path_or_repo)
    if s.startswith(("/", ".", "~")) or s.count("/") != 1:
        raise FileNotFoundError(f"权重目录不存在: {p}（先运行 run/00_download_weights.sh，或检查 VAE_PATH / DINO_PATH）")
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:  # noqa: BLE001
        raise FileNotFoundError(f"{s} 不是本地目录；按 HF repo id 下载需要 huggingface_hub，但导入失败: {e}") from e
    return Path(snapshot_download(repo_id=s, allow_patterns=list(filenames)))


def load_state_dict_file(directory, candidates) -> dict:
    """按 candidates 顺序找第一个存在的权重文件（.safetensors 或 .bin），读到 CPU。"""
    d = Path(directory)
    for name in candidates:
        f = d / name
        if not f.is_file():
            continue
        if f.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(f), device="cpu")
        return torch.load(f, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"{d} 下没有权重文件（找过 {list(candidates)}）")
