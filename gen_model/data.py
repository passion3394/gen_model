"""数据：ADM 中心裁剪、预处理产物（.npy memmap）的读取、可续训的分布式采样器。

预处理产物都在 DATA_DIR 下（由 scripts/prepare_food101.py 和 scripts/encode_latents.py 生成）：
    meta.json                        类别名、各划分样本数、分辨率
    {split}_images.npy               (N, 256, 256, 3) uint8，ADM 中心裁剪后的图像
    {split}_labels.npy               (N,) int64
    train_latents.npy                (N, F, 8, 32, 32) float32，SD-VAE 后验 [mean, std]；
                                     F=2 时第 0 份是原图、第 1 份是水平翻转图
    latents_meta.json                VAE 名称、scale、是否含翻转
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .utils import read_json

# Food-101 官方类别顺序（与 ETH meta/classes.txt、HF ethz/food101 的 ClassLabel 一致），行号即标签。
# 注意它不是严格的字典序：cheesecake(16) 在 cheese_plate(17) 之前。
FOOD101_CLASSES = (
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare", "beet_salad", "beignets",
    "bibimbap", "bread_pudding", "breakfast_burrito", "bruschetta", "caesar_salad", "cannoli", "caprese_salad",
    "carrot_cake", "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder", "club_sandwich",
    "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes", "deviled_eggs", "donuts", "dumplings",
    "edamame", "eggs_benedict", "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari", "fried_rice", "frozen_yogurt",
    "garlic_bread", "gnocchi", "greek_salad", "grilled_cheese_sandwich", "grilled_salmon", "guacamole",
    "gyoza", "hamburger", "hot_and_sour_soup", "hot_dog", "huevos_rancheros", "hummus", "ice_cream",
    "lasagna", "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese", "macarons", "miso_soup",
    "mussels", "nachos", "omelette", "onion_rings", "oysters", "pad_thai", "paella", "pancakes",
    "panna_cotta", "peking_duck", "pho", "pizza", "pork_chop", "poutine", "prime_rib",
    "pulled_pork_sandwich", "ramen", "ravioli", "red_velvet_cake", "risotto", "samosa", "sashimi",
    "scallops", "seaweed_salad", "shrimp_and_grits", "spaghetti_bolognese", "spaghetti_carbonara",
    "spring_rolls", "steak", "strawberry_shortcake", "sushi", "tacos", "takoyaki", "tiramisu",
    "tuna_tartare", "waffles",
)
assert len(FOOD101_CLASSES) == 101


def center_crop_arr(pil_image: Image.Image, image_size: int) -> np.ndarray:
    """ADM 的中心裁剪（guided-diffusion image_datasets.py），REPA/DiT/SiT 都用它。

    先用 BOX 反复减半到短边 < 2*image_size，再 BICUBIC 缩放到短边 = image_size，最后居中裁剪。
    返回 (H, W, 3) uint8。
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y:crop_y + image_size, crop_x:crop_x + image_size]


def load_meta(data_dir) -> dict:
    p = Path(data_dir) / "meta.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p} 不存在，请先运行 scripts/prepare_food101.py（run/01_prepare_data.sh）")
    return read_json(p)


def open_images(data_dir, split: str) -> np.ndarray:
    return np.load(Path(data_dir) / f"{split}_images.npy", mmap_mode="r")


def open_labels(data_dir, split: str) -> np.ndarray:
    return np.load(Path(data_dir) / f"{split}_labels.npy")


class LatentImageDataset(Dataset):
    """训练集：返回 (图像 uint8 CHW 或空张量, VAE 后验 moments (8,32,32) float32, 标签)。

    hflip=True 且潜变量里存了翻转版本时，每次随机取原图或翻转图，图像与潜变量保持一致
    （翻转图的潜变量是对翻转图重新编码得到的，不是把潜变量直接翻转）。
    load_images=False（不开 REPA）时不读图像，省 IO。
    """

    def __init__(self, data_dir, load_images: bool, hflip: bool = True):
        self.data_dir = Path(data_dir)
        self.load_images = load_images
        self.labels = open_labels(data_dir, "train").astype(np.int64)
        lat_meta_path = self.data_dir / "latents_meta.json"
        if not lat_meta_path.is_file():
            raise FileNotFoundError(f"{lat_meta_path} 不存在，请先运行 scripts/encode_latents.py（run/02_encode_latents.sh）")
        self.lat_meta = read_json(lat_meta_path)
        self.num_flips = int(self.lat_meta["shape"][1])
        self.hflip = hflip and self.num_flips == 2
        self._images = None
        self._latents = None

    def __len__(self):
        return len(self.labels)

    def _lazy_open(self):
        # 每个 DataLoader worker 自己打开 memmap；memmap 对象被 pickle 时会把整个数组拷贝过去
        if self._latents is None:
            self._latents = np.load(self.data_dir / "train_latents.npy", mmap_mode="r")
            if self.load_images:
                self._images = open_images(self.data_dir, "train")

    def __getitem__(self, idx):
        self._lazy_open()
        flip = 1 if (self.hflip and random.random() < 0.5) else 0
        moments = torch.from_numpy(np.array(self._latents[idx, flip], dtype=np.float32))
        if self.load_images:
            img = self._images[idx]
            if flip:
                img = img[:, ::-1]
            img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        else:
            img = torch.zeros(0, dtype=torch.uint8)
        return img, moments, int(self.labels[idx])


class InfiniteShardSampler(Sampler):
    """无限循环的分布式采样器，可从任意全局 step 精确续训。

    第 e 个 epoch 用 (seed + e) 生成全局随机排列，第 s 步的全局 batch 是排列中的第 s 段（长度 = 全局 batch），
    再按 rank 均分。全局 batch 的组成与卡数无关，所以换卡数续训时数据顺序不变。每个 epoch 末尾不足一个全局
    batch 的样本丢弃。
    """

    def __init__(self, num_samples, rank, world_size, local_batch, seed=0, start_step=0):
        self.n = num_samples
        self.rank = rank
        self.world = world_size
        self.local_batch = local_batch
        self.global_batch = local_batch * world_size
        self.steps_per_epoch = num_samples // self.global_batch
        if self.steps_per_epoch == 0:
            raise ValueError(f"样本数 {num_samples} 小于全局 batch {self.global_batch}")
        self.seed = seed
        self.start_step = start_step

    def __iter__(self):
        epoch, skip = divmod(self.start_step, self.steps_per_epoch)
        while True:
            g = torch.Generator().manual_seed(self.seed + epoch)
            perm = torch.randperm(self.n, generator=g)[: self.steps_per_epoch * self.global_batch]
            idx = perm.view(self.steps_per_epoch, self.world, self.local_batch)[skip:, self.rank]
            skip = 0
            yield from idx.reshape(-1).tolist()
            epoch += 1
