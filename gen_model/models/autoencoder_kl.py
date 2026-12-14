"""SD-VAE（KL-f8，stabilityai/sd-vae-ft-ema）的纯 PyTorch 实现，直接读取 diffusers 格式的权重文件。

不依赖 diffusers：服务器上 diffusers 会经由 peft 导入 transformers，而 transformers 与已装的 huggingface_hub
版本冲突时会直接导入失败。结构与 diffusers AutoencoderKL（Encoder / Decoder / UNetMidBlock2D / ResnetBlock2D /
Downsample2D / Upsample2D / Attention）一一对应，模块名与权重键名一致，可以 strict 加载；数值上与 diffusers
逐项对照过。只实现推理需要的部分（无 temb、无 dropout、无 tiling / slicing）。
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pretrained import load_state_dict_file, resolve_pretrained_dir

WEIGHT_FILES = ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin")
# diffusers 新格式的注意力键名 -> 本实现（与旧格式相同）
_NEW_ATTN_NAMES = {"to_q.": "query.", "to_k.": "key.", "to_v.": "value.", "to_out.0.": "proj_attn."}


class ResnetBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, groups, eps=1e-6):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch, eps=eps, affine=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch, eps=eps, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    """单头自注意力 + 残差（diffusers 中 heads = channels // attention_head_dim = 1）。"""

    def __init__(self, ch, groups, eps=1e-6):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, ch, eps=eps, affine=True)
        self.query = nn.Linear(ch, ch)
        self.key = nn.Linear(ch, ch)
        self.value = nn.Linear(ch, ch)
        self.proj_attn = nn.Linear(ch, ch)

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.group_norm(x).view(b, c, h * w).transpose(1, 2)  # (B, HW, C)
        q, k, v = (m(t).unsqueeze(1) for m in (self.query, self.key, self.value))  # (B, 1, HW, C)
        o = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        o = self.proj_attn(o).transpose(1, 2).reshape(b, c, h, w)
        return x + o


class MidBlock(nn.Module):
    def __init__(self, ch, groups, add_attention=True):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(ch, ch, groups), ResnetBlock2D(ch, ch, groups)])
        self.attentions = nn.ModuleList([AttnBlock(ch, groups)]) if add_attention else None

    def forward(self, x):
        x = self.resnets[0](x)
        if self.attentions is not None:
            x = self.attentions[0](x)
        return self.resnets[1](x)


class Downsample2D(nn.Module):
    """右、下各补一行 0，再做 stride 2 的 3×3 卷积（diffusers padding=0 的写法）。"""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0))


class Upsample2D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        dtype = x.dtype
        if dtype == torch.bfloat16:  # 与 diffusers 一致：bf16 下最近邻上采样先转 fp32
            x = x.float()
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x.to(dtype))


class DownEncoderBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, num_layers, groups, add_downsample):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(in_ch if i == 0 else out_ch, out_ch, groups)
                                      for i in range(num_layers)])
        self.downsamplers = nn.ModuleList([Downsample2D(out_ch)]) if add_downsample else None

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        if self.downsamplers is not None:
            x = self.downsamplers[0](x)
        return x


class UpDecoderBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, num_layers, groups, add_upsample):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(in_ch if i == 0 else out_ch, out_ch, groups)
                                      for i in range(num_layers)])
        self.upsamplers = nn.ModuleList([Upsample2D(out_ch)]) if add_upsample else None

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_ch, latent_ch, chs, layers_per_block, groups, mid_attention):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        blocks, prev = [], chs[0]
        for i, ch in enumerate(chs):
            blocks.append(DownEncoderBlock2D(prev, ch, layers_per_block, groups, add_downsample=i < len(chs) - 1))
            prev = ch
        self.down_blocks = nn.ModuleList(blocks)
        self.mid_block = MidBlock(chs[-1], groups, mid_attention)
        self.conv_norm_out = nn.GroupNorm(groups, chs[-1], eps=1e-6)
        self.conv_out = nn.Conv2d(chs[-1], 2 * latent_ch, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for b in self.down_blocks:
            x = b(x)
        x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class Decoder(nn.Module):
    def __init__(self, latent_ch, out_ch, chs, layers_per_block, groups, mid_attention):
        super().__init__()
        rev = list(reversed(chs))
        self.conv_in = nn.Conv2d(latent_ch, rev[0], 3, padding=1)
        self.mid_block = MidBlock(rev[0], groups, mid_attention)
        blocks, prev = [], rev[0]
        for i, ch in enumerate(rev):
            blocks.append(UpDecoderBlock2D(prev, ch, layers_per_block + 1, groups, add_upsample=i < len(chs) - 1))
            prev = ch
        self.up_blocks = nn.ModuleList(blocks)
        self.conv_norm_out = nn.GroupNorm(groups, chs[0], eps=1e-6)
        self.conv_out = nn.Conv2d(chs[0], out_ch, 3, padding=1)

    def forward(self, z):
        x = self.mid_block(self.conv_in(z))
        for b in self.up_blocks:
            x = b(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class AutoencoderKL(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(128, 256, 512, 512),
                 layers_per_block=2, norm_num_groups=32, mid_block_add_attention=True,
                 use_quant_conv=True, use_post_quant_conv=True):
        super().__init__()
        chs = list(block_out_channels)
        self.encoder = Encoder(in_channels, latent_channels, chs, layers_per_block, norm_num_groups,
                               mid_block_add_attention)
        self.decoder = Decoder(latent_channels, out_channels, chs, layers_per_block, norm_num_groups,
                               mid_block_add_attention)
        self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, 1) if use_quant_conv else None
        self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, 1) if use_post_quant_conv else None

    def encode_moments(self, x):
        """x ∈ [-1,1] (B,3,H,W) -> 后验 (mean, std)，各 (B,latent,H/8,W/8)；logvar 截断到 [-30,20]，与 diffusers 相同。"""
        h = self.encoder(x)
        if self.quant_conv is not None:
            h = self.quant_conv(h)
        mean, logvar = h.chunk(2, dim=1)
        return mean, torch.exp(0.5 * logvar.clamp(-30.0, 20.0))

    def decode(self, z):
        """未缩放的潜变量 -> 图像（约在 [-1,1]）。"""
        if self.post_quant_conv is not None:
            z = self.post_quant_conv(z)
        return self.decoder(z)


def _check_config(cfg):
    bad = []
    if cfg.get("act_fn", "silu") != "silu":
        bad.append(f"act_fn={cfg.get('act_fn')}")
    for k, want in (("down_block_types", "DownEncoderBlock2D"), ("up_block_types", "UpDecoderBlock2D")):
        if any(t != want for t in cfg.get(k, [want])):
            bad.append(f"{k}={cfg.get(k)}")
    if cfg.get("norm_type", "group") != "group":
        bad.append(f"norm_type={cfg.get('norm_type')}")
    if bad:
        raise ValueError(f"不支持的 VAE 配置: {bad}（本实现只支持 SD 系列 KL VAE）")


def load_autoencoder_kl(path_or_repo) -> AutoencoderKL:
    """path_or_repo：含 config.json 和 diffusion_pytorch_model.safetensors 的目录，或 HF repo id。返回 fp32、CPU 上的模型。"""
    d = resolve_pretrained_dir(path_or_repo, ("config.json",) + WEIGHT_FILES)
    cfg = json.loads((Path(d) / "config.json").read_text())
    _check_config(cfg)
    model = AutoencoderKL(
        in_channels=cfg.get("in_channels", 3), out_channels=cfg.get("out_channels", 3),
        latent_channels=cfg.get("latent_channels", 4), block_out_channels=cfg.get("block_out_channels", (128, 256, 512, 512)),
        layers_per_block=cfg.get("layers_per_block", 2), norm_num_groups=cfg.get("norm_num_groups", 32),
        mid_block_add_attention=cfg.get("mid_block_add_attention", True),
        use_quant_conv=cfg.get("use_quant_conv", True), use_post_quant_conv=cfg.get("use_post_quant_conv", True))
    sd = load_state_dict_file(d, WEIGHT_FILES)
    renamed = {}
    for k, v in sd.items():
        for new, old in _NEW_ATTN_NAMES.items():
            if ".attentions." in k and new in k:
                k = k.replace(new, old)
        if ".attentions." in k and v.dim() == 4 and v.shape[-2:] == (1, 1):  # 极旧格式用 1×1 卷积存注意力权重
            v = v[:, :, 0, 0]
        renamed[k] = v.float()
    model.load_state_dict(renamed, strict=True)
    model.scaling_factor = float(cfg.get("scaling_factor", 0.18215))
    return model.eval()
