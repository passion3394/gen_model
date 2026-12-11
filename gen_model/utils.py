"""日志、JSON 读写、原子保存、样本拼图等杂项。"""
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

# 导入时（父进程）的 CPU 亲和性，供 fork 出的子进程恢复
_CPU_AFFINITY = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None


def restore_cpu_affinity(*_):
    """在 fork 出的子进程（multiprocessing.Pool initializer、DataLoader worker_init_fn）里恢复父进程的 CPU 亲和性。

    anaconda 的 MKL 版 numpy 先于 torch 导入时，fork 出的子进程会被 OpenMP 运行时绑到同一个物理核上。
    本机实测 16 个解码进程因此从 875 img/s 掉到 161 img/s；DataLoader worker 也会被绑到同一个核。
    """
    if _CPU_AFFINITY:
        try:
            os.sched_setaffinity(0, _CPU_AFFINITY)
        except OSError:
            pass


def setup_logger(log_file=None, rank: int = 0, name: str = "gen_model") -> logging.Logger:
    """只有 rank 0 输出日志（屏幕 + 文件），其他 rank 静默。"""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.propagate = False
    if rank != 0:
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.WARNING)
        return logger
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.setLevel(logging.INFO)
    return logger


def write_json(path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def append_jsonl(path, obj) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    path = Path(path)
    if not path.is_file():
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_checkpoint(path):
    """以 mmap 方式把 checkpoint 加载到 CPU。多个 rank 同时续训时不必各自把整份文件读进内存
    （SiT-L/2 完整 checkpoint 约 7.4 GB，8 个 rank 就是约 60 GB）。torch < 2.1 没有 mmap 参数时退回普通加载。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def atomic_torch_save(obj, path) -> None:
    """先写临时文件再改名，避免中途被杀时留下半个 checkpoint。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_image_grid(imgs, path, nrow: int = 8, pad: int = 2) -> None:
    """imgs: (N, 3, H, W) uint8，按 nrow 列拼成一张 PNG。"""
    from PIL import Image

    a = imgs.cpu().numpy() if torch.is_tensor(imgs) else np.asarray(imgs)
    n, _, h, w = a.shape
    ncol = max(1, min(nrow, n))
    nrows = math.ceil(n / ncol)
    grid = np.full((nrows * (h + pad) + pad, ncol * (w + pad) + pad, 3), 255, dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, ncol)
        y0, x0 = pad + r * (h + pad), pad + c * (w + pad)
        grid[y0:y0 + h, x0:x0 + w] = a[i].transpose(1, 2, 0)
    Image.fromarray(grid).save(path)
