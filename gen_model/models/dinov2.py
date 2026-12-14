"""DINOv2 ViT（facebook/dinov2-base 等）的纯 PyTorch 实现，直接读取 Hugging Face 格式的 model.safetensors。

不依赖 transformers：服务器上 transformers 4.x 与 huggingface_hub 1.x / 2.x 同时存在时，import transformers 就会失败。
模块名与 HF Dinov2Model 的权重键名一致，可以 strict 加载。前向与 HF Dinov2Model、torch.hub dinov2_vitb14 相同：
patch embedding → 拼 CLS → 加位置编码 → N 个 pre-norm block（带 LayerScale）→ 最后的 LayerNorm。
位置编码由 resample_pos_embed 按 REPA 的方式（timm resample_abs_pos_embed：bicubic + antialias）重采样到目标网格，
之后前向的输入边长必须等于 grid * patch_size，不在前向里插值。
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pretrained import load_state_dict_file, resolve_pretrained_dir

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class PatchEmbeddings(nn.Module):
    def __init__(self, patch, in_ch, dim):
        super().__init__()
        self.projection = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        return self.projection(x).flatten(2).transpose(1, 2)


class Embeddings(nn.Module):
    def __init__(self, patch, in_ch, dim, num_positions):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))  # 只为与权重键名对齐，前向不用
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_positions, dim))
        self.patch_embeddings = PatchEmbeddings(patch, in_ch, dim)

    def forward(self, x):
        t = self.patch_embeddings(x.to(self.patch_embeddings.projection.weight.dtype))
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], dim=1)
        if t.shape[1] != self.position_embeddings.shape[1]:
            raise ValueError(f"token 数 {t.shape[1]} 与位置编码 {self.position_embeddings.shape[1]} 不一致，"
                             "先调用 resample_pos_embed 或检查输入尺寸")
        return t + self.position_embeddings


class SelfAttention(nn.Module):
    def __init__(self, dim, heads, qkv_bias):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim, bias=qkv_bias)
        self.key = nn.Linear(dim, dim, bias=qkv_bias)
        self.value = nn.Linear(dim, dim, bias=qkv_bias)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (m(x).view(b, t, self.heads, c // self.heads).transpose(1, 2)
                   for m in (self.query, self.key, self.value))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, c)


class SelfOutput(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.dense(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, qkv_bias):
        super().__init__()
        self.attention = SelfAttention(dim, heads, qkv_bias)
        self.output = SelfOutput(dim)

    def forward(self, x):
        return self.output(self.attention(x))


class LayerScale(nn.Module):
    def __init__(self, dim, init):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x):
        return x * self.lambda1


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))  # 精确 GELU（HF hidden_act="gelu"、torch.hub nn.GELU）


class Layer(nn.Module):
    def __init__(self, dim, heads, mlp_hidden, eps, qkv_bias, ls_init):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attention = Attention(dim, heads, qkv_bias)
        self.layer_scale1 = LayerScale(dim, ls_init)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, mlp_hidden)
        self.layer_scale2 = LayerScale(dim, ls_init)

    def forward(self, x):
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class LayerStack(nn.Module):
    """对应 HF 的 encoder.layer.{i}。"""

    def __init__(self, layers):
        super().__init__()
        self.layer = nn.ModuleList(layers)


class DINOv2(nn.Module):
    def __init__(self, hidden_size=768, num_hidden_layers=12, num_attention_heads=12, mlp_ratio=4, patch_size=14,
                 num_channels=3, image_size=518, layer_norm_eps=1e-6, qkv_bias=True, layerscale_value=1.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        n_pos = (image_size // patch_size) ** 2 + 1
        self.embeddings = Embeddings(patch_size, num_channels, hidden_size, n_pos)
        self.encoder = LayerStack([Layer(hidden_size, num_attention_heads, int(hidden_size * mlp_ratio),
                                         layer_norm_eps, qkv_bias, layerscale_value)
                                   for _ in range(num_hidden_layers)])
        self.layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    @property
    def grid(self) -> int:
        return int(round((self.embeddings.position_embeddings.shape[1] - 1) ** 0.5))

    @torch.no_grad()
    def resample_pos_embed(self, grid: int) -> None:
        """与 timm resample_abs_pos_embed（REPA 加载 DINOv2 时调用）相同：CLS 位置不变，其余 bicubic + antialias。"""
        m = self.grid
        if m == grid:
            return
        pe = self.embeddings.position_embeddings.data
        prefix, patch = pe[:, :1], pe[:, 1:]
        patch = patch.float().reshape(1, m, m, -1).permute(0, 3, 1, 2)
        patch = F.interpolate(patch, size=(grid, grid), mode="bicubic", antialias=True)
        patch = patch.permute(0, 2, 3, 1).reshape(1, grid * grid, -1).to(pe.dtype)
        self.embeddings.position_embeddings = nn.Parameter(torch.cat([prefix, patch], dim=1),
                                                           requires_grad=pe.requires_grad)

    def forward(self, x):
        """x: (B,3,H,W)，已做 ImageNet 归一化，H = W = grid * patch_size。返回最后一层 LayerNorm 后的全部 token (B,1+grid²,D)。"""
        h = self.embeddings(x)
        for layer in self.encoder.layer:
            h = layer(h)
        return self.layernorm(h)


def load_dinov2(path_or_repo) -> DINOv2:
    """path_or_repo：含 config.json 和 model.safetensors 的目录（HF Dinov2Model 格式），或 HF repo id。返回 fp32、CPU 上的模型。"""
    d = resolve_pretrained_dir(path_or_repo, ("config.json",) + WEIGHT_FILES)
    cfg = json.loads((Path(d) / "config.json").read_text())
    bad = [f"{k}={cfg.get(k)}" for k, ok in (
        ("model_type", cfg.get("model_type", "dinov2") == "dinov2"),
        ("use_swiglu_ffn", not cfg.get("use_swiglu_ffn", False)),
        ("num_register_tokens", not cfg.get("num_register_tokens", 0)),
        ("hidden_act", cfg.get("hidden_act", "gelu") == "gelu")) if not ok]
    if bad:
        raise ValueError(f"不支持的 DINOv2 配置: {bad}（本实现支持 dinov2-small/base/large，不含 registers / SwiGLU）")
    model = DINOv2(hidden_size=cfg["hidden_size"], num_hidden_layers=cfg["num_hidden_layers"],
                   num_attention_heads=cfg["num_attention_heads"], mlp_ratio=cfg.get("mlp_ratio", 4),
                   patch_size=cfg.get("patch_size", 14), num_channels=cfg.get("num_channels", 3),
                   image_size=cfg.get("image_size", 518), layer_norm_eps=cfg.get("layer_norm_eps", 1e-6),
                   qkv_bias=cfg.get("qkv_bias", True), layerscale_value=cfg.get("layerscale_value", 1.0))
    sd = {k: v.float() for k, v in load_state_dict_file(d, WEIGHT_FILES).items()}
    model.load_state_dict(sd, strict=True)
    return model.eval()
