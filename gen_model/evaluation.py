"""生成样本并计算 FID，训练中的周期评测（train.py）和最终评测（sample_fid.py）共用。"""
import time
from dataclasses import dataclass

import numpy as np
import torch

from .dist_utils import all_gather_uneven, get_rank, get_world_size
from .encoders import vae_decode_uint8
from .fid import frechet_distance, inception_features, stats_from_features
from .transport import balanced_labels, sample


@dataclass
class SamplerConfig:
    method: str = "sde"          # euler / heun / sde
    num_steps: int = 50
    cfg_scale: float = 1.0
    guidance_low: float = 0.0
    guidance_high: float = 1.0
    amp_dtype: object = torch.bfloat16  # None 表示 fp32

    def as_dict(self):
        d = dict(self.__dict__)
        d["amp_dtype"] = "fp32" if self.amp_dtype is None else str(self.amp_dtype).replace("torch.", "")
        return d


def parse_dtype(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[name]


@torch.no_grad()
def generate_features(model, vae, inception, *, num_samples, num_classes, sampler: SamplerConfig,
                      batch_size, device, seed=0, latent_shape=(4, 32, 32), vae_batch=32,
                      keep_images=0, log=None, log_every=10):
    """各 rank 分担 num_samples 个类别均衡的样本，返回 (全部 Inception 特征 [所有 rank 相同], 本 rank 保留的前若干张图)。

    同一个 seed 下每次评测用相同的标签和噪声（common random numbers），训练过程中不同 step 的 FID 可比性更好。
    """
    rank, world = get_rank(), get_world_size()
    labels = balanced_labels(num_samples, num_classes, seed=seed)[rank::world]
    gen = torch.Generator(device=device).manual_seed(seed * 100 + rank)
    feats, kept, kept_n = [], [], 0
    t0 = time.time()
    n_batches = (len(labels) + batch_size - 1) // batch_size
    for bi, i in enumerate(range(0, len(labels), batch_size)):
        y = labels[i:i + batch_size].to(device)
        z = torch.randn((len(y), *latent_shape), device=device, generator=gen)
        x0 = sample(model, z, y, method=sampler.method, num_steps=sampler.num_steps, cfg_scale=sampler.cfg_scale,
                    guidance_low=sampler.guidance_low, guidance_high=sampler.guidance_high,
                    null_class=num_classes, amp_dtype=sampler.amp_dtype, generator=gen)
        imgs = vae_decode_uint8(vae, x0, batch_size=vae_batch)
        feats.append(inception_features(inception, imgs))
        if kept_n < keep_images:
            k = imgs[: keep_images - kept_n].cpu()
            kept.append(k)
            kept_n += len(k)
        if log is not None and ((bi + 1) % log_every == 0 or bi + 1 == n_batches):
            el = time.time() - t0
            log(f"  sampling rank0 batch {bi + 1}/{n_batches}, {el:.0f}s elapsed, "
                f"eta {el / (bi + 1) * (n_batches - bi - 1):.0f}s")
    local = torch.cat(feats) if feats else torch.zeros((0, 2048), device=device)
    all_feats = all_gather_uneven(local)
    kept = torch.cat(kept) if kept else torch.zeros((0, 3, 256, 256), dtype=torch.uint8)
    return all_feats, kept


def fid_against(feats: torch.Tensor, ref_mu, ref_sigma) -> float:
    mu, sigma = stats_from_features(feats.cpu().numpy())
    return frechet_distance(mu, sigma, ref_mu, ref_sigma)


@torch.no_grad()
def sample_grid(model, vae, *, num_classes, sampler: SamplerConfig, device, n=32, seed=1234, vae_batch=32):
    """固定类别与噪声的一小批样本，用来直观看训练进展（每次评测同一组噪声）。"""
    n_cls = min(n, num_classes)
    cls = torch.from_numpy(np.linspace(0, num_classes - 1, n_cls).round().astype(np.int64))
    y = cls.repeat((n + n_cls - 1) // n_cls)[:n].to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((n, 4, 32, 32), device=device, generator=gen)
    x0 = sample(model, z, y, method=sampler.method, num_steps=sampler.num_steps, cfg_scale=sampler.cfg_scale,
                guidance_low=sampler.guidance_low, guidance_high=sampler.guidance_high,
                null_class=num_classes, amp_dtype=sampler.amp_dtype, generator=gen)
    return vae_decode_uint8(vae, x0, batch_size=vae_batch)
