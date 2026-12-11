"""线性插值的 flow matching（与 REPA 的 path_type=linear、prediction=v 一致）及采样器。

约定：t=0 是数据，t=1 是纯噪声。
    x_t = (1 - t) * x0 + t * eps，  目标速度 v = d x_t / dt = eps - x0。
由速度可以反推：eps_hat = x_t + (1 - t) v，  x0_hat = x_t - t v，  score = -eps_hat / t。

采样器（time 从 1 积分到 0）：
- euler / heun：概率流 ODE  dx = v dt；
- sde：Euler–Maruyama 解反向 SDE  dx = [v - ½ g² s] dt + g dW̄，取 g² = 2t（REPA 默认）；
  时间网格 linspace(1, 0.04, N) 再接 0，最后一步只走漂移项不加噪声。共 N 次网络前向。
CFG 在 [guidance_low, guidance_high] 区间内生效，空类别索引为 num_classes。
"""
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- 训练
def sample_time(batch_size, device, weighting="uniform"):
    if weighting == "uniform":
        return torch.rand(batch_size, device=device)
    if weighting == "lognormal":
        # REPA 的 lognormal：sigma = exp(N(0,1))，t = sigma / (1 + sigma)，即 logit(t) ~ N(0,1)
        return torch.sigmoid(torch.randn(batch_size, device=device))
    raise ValueError(f"未知 weighting {weighting}")


def interpolate(x0, noise, t):
    t_ = t.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - t_) * x0 + t_ * noise, noise - x0


def projection_loss(zs_tilde, zs_target):
    """REPA 对齐损失：逐 token 负余弦相似度，对 token、样本、投影头取平均。"""
    loss = 0.0
    for z_t, z in zip(zs_tilde, zs_target):
        z_t = F.normalize(z_t.float(), dim=-1)
        z = F.normalize(z.float(), dim=-1)
        loss = loss + (-(z_t * z).sum(dim=-1)).mean()
    return loss / len(zs_target)


# ---------------------------------------------------------------- 采样
def _velocity(model, x, t_scalar, y, cfg_scale, use_cfg, null_class, amp_dtype):
    if use_cfg:
        x_in = torch.cat([x, x], dim=0)
        y_in = torch.cat([y, torch.full_like(y, null_class)], dim=0)
    else:
        x_in, y_in = x, y
    t_in = torch.full((x_in.shape[0],), t_scalar, device=x.device, dtype=torch.float32)
    with torch.autocast(device_type=x.device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
        v = model(x_in, t_in, y_in, return_proj=False)[0]
    v = v.float()
    if use_cfg:
        v_cond, v_uncond = v.chunk(2)
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
    return v


def _randn_like(x, generator):
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


@torch.no_grad()
def sample(model, z, y, method="sde", num_steps=50, cfg_scale=1.0, guidance_low=0.0, guidance_high=1.0,
           null_class=None, amp_dtype=torch.bfloat16, generator=None):
    """从初始噪声 z（t=1）积分到 t=0，返回潜变量（已乘 VAE scale 的空间）。

    amp_dtype=None 表示 fp32（矩阵乘仍受 TF32 开关影响）。
    """
    if cfg_scale > 1.0 and null_class is None:
        raise ValueError("使用 CFG 需要提供 null_class（= num_classes）")
    def vel(x_, t_, gate_t=None):
        # gate_t：按哪个时刻判断是否落在 CFG 区间内（默认就是 t_）
        g = t_ if gate_t is None else gate_t
        use_cfg = cfg_scale > 1.0 and guidance_low <= g <= guidance_high
        return _velocity(model, x_, t_, y, cfg_scale, use_cfg, null_class, amp_dtype)

    x = z.float()

    if method in ("euler", "heun"):
        ts = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64).tolist()
        for i, (t_cur, t_next) in enumerate(zip(ts[:-1], ts[1:])):
            d_cur = vel(x, t_cur)
            x_next = x + (t_next - t_cur) * d_cur
            if method == "heun" and i < num_steps - 1:
                # 与 REPA euler_sampler 一致：校正步是否用 CFG 也按 t_cur 判断
                d_prime = vel(x_next, t_next, gate_t=t_cur)
                x_next = x + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
            x = x_next
        return x

    if method == "sde":
        if num_steps < 2:
            raise ValueError("sde 采样至少 2 步")
        ts = torch.linspace(1.0, 0.04, num_steps, dtype=torch.float64).tolist() + [0.0]

        def drift(x_, t_):
            v = vel(x_, t_)
            score = -(x_ + (1 - t_) * v) / t_
            return v - 0.5 * (2 * t_) * score  # g² = 2t

        for t_cur, t_next in zip(ts[:-2], ts[1:-1]):
            dt = t_next - t_cur  # 负数
            d = drift(x, t_cur)
            x = x + d * dt + (2 * t_cur) ** 0.5 * (abs(dt) ** 0.5) * _randn_like(x, generator)
        t_cur, t_next = ts[-2], ts[-1]
        return x + drift(x, t_cur) * (t_next - t_cur)  # 最后一步只走均值

    raise ValueError(f"未知采样方法 {method}，可选 euler / heun / sde")


def balanced_labels(num_samples, num_classes, seed=0):
    """每类数量尽量相等的标签序列（再用固定种子打乱），用于 FID 评测。"""
    labels = torch.arange(num_samples) % num_classes
    g = torch.Generator().manual_seed(seed)
    return labels[torch.randperm(num_samples, generator=g)]
