"""冻结的预训练模块：SD-VAE（潜空间）和 DINOv2（REPA 对齐目标）。

两者都可以传 HF repo id 或本地目录；服务器不能联网时先用 scripts/download_weights.py 下好再拷过去。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VAE_SCALE = 0.18215  # SD-VAE 潜变量缩放系数（REPA latents_scale，latents_bias = 0）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_vae(path, device):
    from diffusers.models import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(path, torch_dtype=torch.float32, low_cpu_mem_usage=False)
    return vae.to(device).eval().requires_grad_(False)


@torch.no_grad()
def vae_encode_moments(vae, img_u8: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) uint8 -> (B,8,H/8,W/8) float32，前 4 通道是后验均值，后 4 通道是标准差（未乘 scale）。"""
    x = img_u8.float() / 127.5 - 1.0
    dist = vae.encode(x).latent_dist
    return torch.cat([dist.mean, dist.std], dim=1).float()


def sample_latents(moments: torch.Tensor) -> torch.Tensor:
    """从后验采样并乘 scale，得到扩散模型的训练数据 x0。"""
    mean, std = moments.chunk(2, dim=1)
    return (mean + std * torch.randn_like(mean)) * VAE_SCALE


@torch.no_grad()
def vae_decode_uint8(vae, z: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
    """已缩放的潜变量 -> (B,3,H,W) uint8。分小批解码，256² 下 SD-VAE 解码器每张图要几百 MB 激活。"""
    outs = []
    for i in range(0, z.shape[0], batch_size):
        x = vae.decode(z[i:i + batch_size].float() / VAE_SCALE).sample
        outs.append(((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8))
    if not outs:
        return torch.zeros((0, 3, z.shape[-2] * 8, z.shape[-1] * 8), dtype=torch.uint8, device=z.device)
    return torch.cat(outs, dim=0)


class DinoV2Encoder(nn.Module):
    """DINOv2 patch 特征。预处理与 REPA preprocess_raw_image 相同：
    /255 → ImageNet 归一化 → bicubic 缩放到 224（256 输入）→ 取去掉 CLS 的最后一层（已过 LayerNorm）token，
    对应 torch.hub 版的 x_norm_patchtokens。224/14 = 16，正好与 SiT 在 32×32 潜变量上的 16×16 token 对齐。

    位置编码：REPA 加载 DINOv2 后先用 timm resample_abs_pos_embed（bicubic + antialias）把 37×37 的位置编码
    重采样到 16×16 再前向。HF 在前向时插值不带 antialias，下采样结果不同（实测部分 token 余弦只有 0.1），
    所以这里在加载时按 REPA 的方式重采样，前向时 token 数相等，HF 直接使用重采样后的位置编码。
    """

    def __init__(self, path, resolution: int = 256):
        super().__init__()
        from transformers import Dinov2Model

        try:
            self.model = Dinov2Model.from_pretrained(path, attn_implementation="sdpa")
        except (ValueError, TypeError, ImportError):
            self.model = Dinov2Model.from_pretrained(path)
        self.model.eval().requires_grad_(False)
        self.embed_dim = self.model.config.hidden_size
        self.num_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.input_size = 224 * max(1, resolution // 256)
        self._resample_pos_embed(self.input_size // self.model.config.patch_size)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _resample_pos_embed(self, grid: int):
        emb = self.model.embeddings
        pe = emb.position_embeddings.data  # (1, 1 + M*M, D)，第 0 个是 CLS
        prefix, patch = pe[:, :1], pe[:, 1:]
        m = int(round(patch.shape[1] ** 0.5))
        if m == grid:
            return
        patch = patch.float().reshape(1, m, m, -1).permute(0, 3, 1, 2)
        patch = F.interpolate(patch, size=(grid, grid), mode="bicubic", antialias=True)
        patch = patch.permute(0, 2, 3, 1).reshape(1, grid * grid, -1).to(pe.dtype)
        emb.position_embeddings = nn.Parameter(torch.cat([prefix, patch], dim=1), requires_grad=False)

    def train(self, mode: bool = True):
        # 始终保持 eval 模式
        return super().train(False)

    @torch.no_grad()
    def forward(self, img_u8: torch.Tensor) -> torch.Tensor:
        x = (img_u8.float() / 255.0 - self.mean) / self.std
        size = 224 * max(1, img_u8.shape[-1] // 256)
        if size != self.input_size:
            raise ValueError(f"输入分辨率 {img_u8.shape[-1]} 与初始化时的 resolution 不一致（DINOv2 输入应为 {self.input_size}）")
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
        h = self.model(pixel_values=x).last_hidden_state
        return h[:, self.num_prefix:]
