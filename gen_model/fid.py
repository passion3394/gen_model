"""FID：pytorch-fid 的 InceptionV3（移植自 TF 版的 FID 权重，pool3 2048 维特征）。

参考统计量来自 Food-101 测试集（scripts/compute_ref_stats.py），不是训练集，避免把“背下训练图”算成好分数。
特征提取时临时关闭 TF32，保证参考统计量和生成样本统计量在同一精度下计算。
"""
import contextlib
import hashlib
from pathlib import Path

import numpy as np
import torch

FID_WEIGHTS_URL = "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth"
FID_WEIGHTS_NAME = "pt_inception-2015-12-05-6726825d.pth"
FID_WEIGHTS_SHA256_PREFIX = "6726825d"


def sha256_of(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_inception(device, weights_path=None):
    """weights_path 为空时由 pytorch-fid 从 $TORCH_HOME/hub/checkpoints 读取（没有则联网下载）。"""
    from pytorch_fid import inception as pfi

    block = [pfi.InceptionV3.BLOCK_INDEX_BY_DIM[2048]]
    if weights_path and Path(weights_path).is_file():
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        orig = pfi.load_state_dict_from_url
        pfi.load_state_dict_from_url = lambda *a, **k: state
        try:
            model = pfi.InceptionV3(block)
        finally:
            pfi.load_state_dict_from_url = orig
    else:
        model = pfi.InceptionV3(block)
    return model.to(device).eval().requires_grad_(False)


@contextlib.contextmanager
def no_tf32():
    m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = m
        torch.backends.cudnn.allow_tf32 = c


@torch.no_grad()
def inception_features(model, img_u8: torch.Tensor, batch_size: int = 100) -> torch.Tensor:
    """(B,3,H,W) uint8（与模型同设备）-> (B,2048) float32。内部 resize 到 299 并归一化到 [-1,1]。"""
    feats = []
    with no_tf32():
        for i in range(0, img_u8.shape[0], batch_size):
            x = img_u8[i:i + batch_size].float() / 255.0
            feats.append(model(x)[0].flatten(1).float())
    if not feats:
        return torch.zeros((0, 2048), device=img_u8.device)
    return torch.cat(feats, dim=0)


def stats_from_features(feats) -> tuple:
    f = np.asarray(feats, dtype=np.float64)
    return f.mean(axis=0), np.cov(f, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """||mu1-mu2||² + Tr(S1) + Tr(S2) - 2 Tr((S1 S2)^½)。

    Tr((S1 S2)^½) 用对称形式 S1^½ S2 S1^½ 的特征值计算（与 scipy.linalg.sqrtm 结果一致，数值上更稳），
    样本数少于 2048 时协方差奇异也不会出复数。
    """
    mu1, mu2 = np.asarray(mu1, np.float64), np.asarray(mu2, np.float64)
    s1, s2 = np.asarray(sigma1, np.float64), np.asarray(sigma2, np.float64)
    diff = mu1 - mu2
    w, U = np.linalg.eigh((s1 + s1.T) / 2)
    sqrt_s1 = (U * np.sqrt(np.clip(w, 0, None))) @ U.T
    m = sqrt_s1 @ s2 @ sqrt_s1
    ev = np.linalg.eigvalsh((m + m.T) / 2)
    tr_covmean = np.sqrt(np.clip(ev, 0, None)).sum()
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)


def save_stats(path, mu, sigma, n: int) -> None:
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, mu=mu, sigma=sigma, n=np.int64(n))
    tmp.replace(path)


def load_stats(path):
    d = np.load(path)
    return d["mu"], d["sigma"], int(d["n"]) if "n" in d else -1
