"""分布式工具：同时支持 torchrun 多进程和普通单进程运行。

没有 torchrun 环境变量（或 WORLD_SIZE=1）时不初始化进程组，所有集合通信退化为空操作。
环境变量 DIST_BACKEND 可以强制指定后端，例如单卡机器上用 gloo 起 2 个进程测试多卡逻辑。
"""
import datetime
import os

import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def init_distributed(timeout_minutes: int = 30):
    """按 torchrun 设置的环境变量初始化，返回 (rank, world_size, local_rank, device)。"""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        dev_idx = local_rank % torch.cuda.device_count()
        torch.cuda.set_device(dev_idx)
        device = torch.device("cuda", dev_idx)
    else:
        device = torch.device("cpu")
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        backend = os.environ.get("DIST_BACKEND") or ("nccl" if device.type == "cuda" else "gloo")
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=timeout_minutes))
    return get_rank(), get_world_size(), local_rank, device


def cleanup():
    if is_dist():
        dist.destroy_process_group()


def backend() -> str:
    return dist.get_backend() if is_dist() else "none"


def barrier():
    if not is_dist():
        return
    if dist.get_backend() == "nccl":
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def _to_comm(t: torch.Tensor) -> torch.Tensor:
    # gloo 不支持 GPU 张量的 all_gather，统一搬到 CPU 上通信
    return t if dist.get_backend() == "nccl" else t.cpu()


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if not is_dist():
        return t
    work = _to_comm(t.detach().clone())
    dist.all_reduce(work, op=dist.ReduceOp.SUM)
    return (work / get_world_size()).to(t.device)


def all_gather_uneven(t: torch.Tensor) -> torch.Tensor:
    """收集各 rank 第 0 维长度不同的张量，按 rank 顺序拼接；每个 rank 都得到完整结果。

    做法：先交换各自长度，补零到最大长度后 all_gather，再按真实长度截断。
    """
    if not is_dist():
        return t
    world = get_world_size()
    work = _to_comm(t.contiguous())
    n = torch.tensor([work.shape[0]], dtype=torch.long, device=work.device)
    sizes = [torch.zeros_like(n) for _ in range(world)]
    dist.all_gather(sizes, n)
    sizes = [int(s.item()) for s in sizes]
    max_n = max(sizes)
    if work.shape[0] < max_n:
        pad = work.new_zeros((max_n - work.shape[0], *work.shape[1:]))
        work = torch.cat([work, pad], dim=0)
    gathered = [torch.empty_like(work) for _ in range(world)]
    dist.all_gather(gathered, work)
    out = torch.cat([g[:s] for g, s in zip(gathered, sizes)], dim=0)
    return out.to(t.device)


def check_same_across_ranks(module: torch.nn.Module) -> bool:
    """各 rank 上 module 的参数是否逐个相同（比较每个参数的 float64 求和）。集合通信，所有 rank 都要调用。"""
    if not is_dist():
        return True
    with torch.no_grad():
        sig = torch.stack([p.detach().double().sum() for p in module.parameters()]).view(1, -1)
    allsig = all_gather_uneven(sig)
    return bool((allsig == allsig[:1]).all().item())


def broadcast_object(obj, src: int = 0):
    if not is_dist():
        return obj
    buf = [obj]
    dist.broadcast_object_list(buf, src=src)
    return buf[0]
