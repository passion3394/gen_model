# gen_model：SiT / SiT+REPA 在 Food-101 潜空间上的类条件生成模型，生成模型的helloworld

自学路线 §3.1“生成模型”一行的练习代码，目标机器是 8×L20（每卡 46068 MiB，PCIe，无 NVLink）。

| 实验 | 模型 | GPU | 步数 | 看什么 |
|---|---|---|---|---|
| Run 1 | SiT-B/2 + REPA vs SiT-B/2 | 0-3 / 4-7，同时跑 | 各 200k，全局 batch 256 | 测试集 FID 曲线、达到同一 FID 所需步数 |
| Run 2 | SiT-L/2 + REPA | 0-7 | 最多 200k，全局 batch 256 | 测试集 FID 开始变差就停（连续 3 次评测没刷新最好成绩） |

- 数据：Food-101，101 类，训练 75,750 张、测试 25,250 张。ADM 中心裁剪到 256×256，再用 SD-VAE（`stabilityai/sd-vae-ft-ema`）编码成 32×32×4 潜变量。
- REPA：SiT 第 `encoder_depth` 层（B/2 第 4 层，L/2 第 8 层）的 token 经 3 层 MLP 投影后，与 DINOv2-B/14 的 patch 特征逐 token 做余弦对齐，λ=0.5。
- FID 的参考统计量来自**测试集**，不是训练集，避免把“背下训练图”算成好分数。最终评测同时报告对训练集的 FID，两者差距可以看出记忆程度。

## 目录

```
gen_model/            Python 包
  models/sit.py       SiT（adaLN-Zero）+ REPA 投影头，S/B/L/XL 四种尺寸
  transport.py        线性插值 flow matching（v 预测）、REPA 损失、euler / heun / sde 采样器、CFG
  models/autoencoder_kl.py  SD-VAE 的纯 PyTorch 实现（读 diffusers 格式权重，不依赖 diffusers）
  models/dinov2.py    DINOv2 的纯 PyTorch 实现（读 HF 格式权重，不依赖 transformers）
  encoders.py         SD-VAE 编解码、DINOv2 特征（与 REPA 的 torch.hub 版逐位一致）
  fid.py              pytorch-fid 的 InceptionV3、Fréchet 距离
  evaluation.py       多卡生成样本 + 算 FID（训练中评测和最终评测共用）
  data.py             ADM 裁剪、memmap 数据集、可精确续训的分布式采样器
  dist_utils.py       torchrun / 单进程两用的分布式工具
scripts/              各步骤的 Python 入口（参数全部走命令行）
run/                  各步骤的 shell 包装，路径统一从 run/env.sh 读取
  env.sh              路径接口
  check_env.sh        运行前检查：Python 包、GPU、权重、数据目录、预处理进度（只读，约 20 秒）
  00_download_weights.sh … 08_nearest_train.sh
  status.sh / stop.sh 查看 / 停止后台任务（04–06 在后台运行）
  launch_lib.sh       后台启动、跟踪启动日志的公共函数
  smoke_test.sh       5 类 × 40 张的全流程冒烟测试（单卡几分钟）
results/              服务器上的测试结果：样本拼图和训练集最近邻对照（见文末“测试过程”）
```

## 环境

先跑检查，缺什么再装什么：

```bash
bash run/check_env.sh                       # 每项 [ok] / [FAIL]，FAIL 后面给出修复命令，最后提示下一步
pip install --no-deps pytorch-fid==0.3.0    # 例：检查提示缺 pytorch_fid 时（--no-deps 不会动已装的 torch）
```

运行时只需要 torch（>=2.1）、torchvision、numpy、pillow、safetensors、pytorch-fid、matplotlib，parquet 布局另需 pyarrow，
`00_download_weights.sh` 另需 huggingface_hub（版本不限）。**不需要 diffusers 和 transformers**：SD-VAE 和 DINOv2 用本工程自带的实现
读取官方权重文件，服务器上这两个库是什么版本、能不能导入都不影响。

## 把代码、数据、权重放到服务器上

- 代码：服务器能访问 `git.n.xiaomi.com` 就直接 `git clone`；不能的话在本机 `git archive --format=tar.gz -o gen_model.tar.gz HEAD`，上传后解压。
- 数据：放到 `FOOD101_ROOT`（默认 `/data/datasets/food-101`），三种布局都行（见下一节）。本机的
  `/data/datasets/food-101/food-101.zip` 解压后就是 `train/`、`test/` 两个目录，即 imagefolder 布局。
- 权重：服务器能访问 Hugging Face 和 GitHub 就跑 `bash run/00_download_weights.sh`；不能的话把本机 `/data/weights`
  整个上传到服务器同一路径（约 0.8 GB，三份权重本机已下载并加载验证过）。`VAE_PATH`、`DINO_PATH` 是本地目录时不会联网。

## 路径接口

所有 `run/*.sh` 只从 `run/env.sh` 取路径。修改方式（优先级从高到低）：

1. 命令前临时指定：`FOOD101_ROOT=/mnt/food-101 bash run/01_prepare_data.sh`
2. `cp run/env.local.sh.example run/env.local.sh` 后按机器修改（不入 git）
3. `run/env.sh` 里的默认值

| 变量 | 默认值 | 说明 |
|---|---|---|
| `FOOD101_ROOT` | `/data/datasets/food-101` | 数据集目录 |
| `FOOD101_LAYOUT` | `auto` | `imagefolder` / `eth` / `parquet`，auto 自动识别 |
| `WORK_DIR` | `/data/gen_model` | 下面两个目录的父目录 |
| `DATA_DIR` | `$WORK_DIR/data` | 预处理产物，全量约 25 GB |
| `RUNS_DIR` | `$WORK_DIR/runs` | checkpoint、日志、曲线 |
| `WEIGHTS_DIR` | `/data/weights` | 预训练权重 |
| `VAE_PATH` / `DINO_PATH` | `$WEIGHTS_DIR/sd-vae-ft-ema`、`$WEIGHTS_DIR/dinov2-base` | 也可以填 HF repo id |
| `TORCH_HOME` / `INCEPTION_WEIGHTS` | `$WEIGHTS_DIR/torch`、其下 `hub/checkpoints/pt_inception-2015-12-05-6726825d.pth` | FID 用的 Inception |
| `PYTHON` | `python3` | 指定解释器 |

三种数据布局：

- `imagefolder`：`ROOT/train/<类别>/*.jpg` + `ROOT/test/<类别>/*.jpg`（本机 `/data/datasets/food-101` 就是这种，`classes.txt` 可有可无）
- `eth`：ETH 官方 tar 包解压后的 `ROOT/images/` + `ROOT/meta/{classes,train,test}.txt`（ROOT 也可以是上一级目录）
- `parquet`：HF `ethz/food101` 的 parquet 文件，ROOT 下递归查找。在服务器上直接下载：
  `huggingface-cli download ethz/food101 --repo-type dataset --local-dir /data/datasets/food-101`（慢就加 `HF_ENDPOINT=https://hf-mirror.com`）

类别编号统一用 Food-101 官方顺序（`classes.txt` 的行号），它不是严格字典序：`cheesecake` 是 16、`cheese_plate` 是 17。

## 在 8×L20 上运行

01–03 和冒烟测试几分钟就结束，直接在前台跑。04、05、06 会自动放到后台运行，与网页终端脱离：
在终端里按 Ctrl+C、关闭或刷新网页终端都不会中断它们，不需要再套 nohup 或 tmux。
04 / 05 启动后会显示启动日志，等每个实验都打出第一条训练步日志（约 1–3 分钟，含 img/s、显存和预计剩余时间）后退出；
06 会一直显示采样进度直到评测结束。之后用 `bash run/status.sh` 看进度，`bash run/stop.sh <实验名>` 停止。

```bash
cd gen_model
bash run/check_env.sh                  # 先检查环境和路径；之后每一步出问题都可以再跑一次，它会告诉你卡在哪一步
bash run/00_download_weights.sh        # 约 0.8 GB；服务器不能联网就在别处跑完，把 WEIGHTS_DIR 整个拷过去
bash run/01_prepare_data.sh            # 解码 + 裁剪，写 DATA_DIR/*_images.npy（约 20 GB）
bash run/02_encode_latents.sh          # 8 卡 SD-VAE 编码原图和翻转图，写 train_latents.npy（约 5 GB）
bash run/03_ref_stats.sh               # 测试集 / 训练集 Inception 统计量，以及真实数据 FID 下限
NPROC=8 bash run/smoke_test.sh         # 建议：5 类小子集用 8 卡走一遍全流程（几分钟），确认 NCCL、多卡评测、续训都正常
                                       #       产物在 /tmp/gen_model_smoke，不影响 WORK_DIR

bash run/04_train_b2_compare.sh        # Run 1：两个实验在后台开始训练
bash run/status.sh                     # 随时看进度：是否在运行、最新训练步、最近一次 FID、各 GPU 利用率
bash run/07_plot.sh                    # 训练途中随时画曲线：RUNS_DIR/plots/b2_compare.{png,md}

bash run/05_train_l2_repa.sh           # Run 2（等 Run 1 结束后再跑）

RUN=b2_repa bash run/06_eval.sh        # 最终评测：25,250 样本、SDE 250 步、不用 CFG
RUN=b2_base bash run/06_eval.sh
RUN=l2_repa bash run/06_eval.sh
RUN=l2_repa bash run/06_eval.sh --cfg-scale 1.8 --guidance-high 0.7   # 加 CFG（REPA 论文的最佳设置）
bash run/07_plot.sh
```

常用的覆盖方式：`STEPS=100000`、`REPA_GPUS=0,1 BASE_GPUS=2,3`、`GPUS=0,1,2,3`、`PATIENCE=5`；
脚本末尾的额外参数原样传给 `scripts/train.py`，例如 `bash run/04_train_b2_compare.sh --eval-every 5000`。

### 停止、中断与续训

- 停止：`bash run/stop.sh b2_repa b2_base`（不带参数列出正在运行的任务）。它会结束任务的全部进程，60 秒内没退出的强制结束。
- 续训：同名实验再次启动（重新跑 04 / 05）时自动从 `ckpt/` 里最新的 `step_*.pt` 续训，每 10k 步存一次、保留最近 3 个，
  所以停止或机器重启最多损失 10k 步。数据顺序由全局步数决定，和卡数无关，换卡数续训也能接上。
  决定模型结构的参数（模型、是否 REPA、encoder_depth 等）和 checkpoint 不一致时会直接报错。
- 上一次运行在第一个 checkpoint 之前就被中断时，再启动会从头训练，并清掉上次留下的 `metrics.jsonl` 记录、样本图和 `best.pt`；
  续训时只清掉 checkpoint 之后的记录。
- 同一个实验已经在运行时，再跑 04 / 05 不会重复启动。

### 输出

`RUNS_DIR/<实验名>/` 下：

| 文件 | 内容 |
|---|---|
| `log.txt` | 训练日志：损失、梯度范数、吞吐、显存、ETA、每次评测的 FID |
| `metrics.jsonl` | 每 100 步一行训练指标；每次评测一行 `fid` |
| `status.json` | `running` / `finished` / `early_stopped`，当前步数、最好 FID |
| `ckpt/step_XXXXXXX.pt` | 完整 checkpoint（模型、EMA、优化器） |
| `ckpt/best.pt` | 测试集 FID 最好时的 EMA 权重 |
| `samples/step_XXXXXXX.png` | 每次评测时固定噪声、固定类别的 32 张样本 |
| `eval/*.json`、`eval/*_grid.png` | `06_eval.sh` 的结果：对测试集和训练集的 FID、对应样本数的真实数据下限 |
| `vis/`（06 用 `--out-dir` 指定） | 看图用的小批样本 `cfg4_grid.png`，以及 `08_nearest_train.sh` 的最近邻对比 `cfg4_nn_dinov2/`（见下一节） |

`RUNS_DIR/` 下每个后台任务（实验名，评测任务是 `eval_<实验名>`）还有三个文件：`<任务名>.stdout.log` 是全部 rank 的
原始输出（报错堆栈在这里，每次启动前有一行 `===== 时间 启动 =====`），`<任务名>.pid` 是进程组号，`<任务名>.exitcode` 是结束时的退出码。

`RUNS_DIR/plots/*.md` 里有汇总表和收敛对比：取基线最好 FID 及其步数，找 REPA 第一次达到这个 FID 的步数，两者之比就是 REPA 论文里说的加速倍数。

### 看样本图、检查是否背下训练图

训练中每次评测存的 `samples/step_XXXXXXX.png` 用固定的噪声和类别，同一实验按步数往后翻能看到训练进展，
不同实验同一步的格子一一对应。想看开 CFG 的样本，用 06 只生成 64 张，放到单独的 `vis/` 目录
（两个模型用同一组类别和噪声；日志里的 FID 只有 64 个样本，忽略即可）：

```bash
source run/env.sh                      # 让命令行里的 $RUNS_DIR 有值
GPUS=0 RUN=b2_repa bash run/06_eval.sh --num-samples 64 --cfg-scale 4.0 --tag cfg4 --out-dir "$RUNS_DIR/b2_repa/vis"
GPUS=0 RUN=b2_base bash run/06_eval.sh --num-samples 64 --cfg-scale 4.0 --tag cfg4 --out-dir "$RUNS_DIR/b2_base/vis"
RUN=b2_repa bash run/08_nearest_train.sh   # 在训练集里找与这 64 张最相似的图，并排显示（前台运行）
RUN=b2_base bash run/08_nearest_train.sh
```

- 08 读 `vis/cfg4_grid.png` 和 `vis/cfg4.json`，把拼图切回 64 张，类别按 json 里的样本数、卡数、种子还原（与 06 的分配方式相同）。
  其他拼图用 `TAG=`、`SRC_DIR=` 指定，例如 `SRC_DIR="$RUNS_DIR/b2_repa/eval" TAG=<json 文件名去掉 .json>`。
- 结果在 `vis/cfg4_nn_dinov2/`：先看 `summary.txt`；`row1.jpg` … `row8.jpg` 对应拼图的第 1～8 行，每行最左是生成图，
  右边是训练集里最相似的 5 张（`--topk` 改），标相似度、训练集编号和类别，类别与生成图不同时标红。
- 特征默认是 DINOv2-B/14 的 CLS token，`--feature inception` 换成 FID 用的 Inception，都用余弦相似度。训练时用了随机水平翻转，
  所以生成图的原图和翻转图都参与匹配；翻转后匹配上的训练图也翻转后显示，标 `flip`。
- 真实图基线：随机 1000 张测试图（模型没见过）同样在训练集里找最近邻，`summary.txt` 给出它的分位数；
  不低于基线 99% 分位的训练图加红框。
- 第一次运行要给 75,750 张训练图提特征（本机 3090 约 1.5 分钟），缓存到 `DATA_DIR/nn_train_<特征>.npy`，之后几秒钟；
  训练集文件变了会自动重算。

## 显存与时间（估算，以服务器日志为准）

| 实验 | 每卡 batch | 每卡显存峰值 | 预计吞吐 | 200k 步训练时间 |
|---|---|---|---|---|
| SiT-B/2 + REPA，GPU 0-3 | 64 | 约 12 GiB | 约 1000 img/s | 约 14.5 h |
| SiT-B/2，GPU 4-7 | 64 | 约 11 GiB | 约 1400 img/s | 约 10 h |
| SiT-L/2 + REPA，GPU 0-7 | 32 | 约 22 GiB | 约 700 img/s | 约 20 h |

- 显存：参数、梯度、Adam 两个状态和 EMA 每个参数共 20 字节（L/2 约 9.3 GB），DDP 梯度桶再加 4 字节，再加激活。
  激活按本机 SiT-S/2 的实测值（bf16，每个 token、每层、每个隐藏维度约 51–58 字节）按宽度外推；B/2 每卡 64 张和
  L/2 每卡 32 张的“token 数 × 层数”相同（196,608）。评测时训练激活已释放，VAE 每批解码 32 张的激活峰值约 7.5 GiB（本机实测），
  不会超过训练峰值。
- 时间：每张图的训练计算量取前向的 3 倍（B/2 前向 46 GFLOPs，L/2 161 GFLOPs），REPA 另加一次 DINOv2-B 前向 46 GFLOPs；
  按每卡 bf16 稠密峰值 120 TFLOPS（[L20 规格](https://flopper.io/gpu/nvidia-l20-48gb)）的 40% 计算。
  每 10k 步一次评测，20 次另计约 1–2 h。
- 实际值看 `log.txt`：每 100 步打印 `img/s`、`mem`（max_allocated）和只含训练的 ETA。
- L/2 走 PCIe 时每步要 all-reduce 1.86 GB 的 fp32 梯度。img/s 明显低于上表时，先看 `nvidia-smi topo -m`，再试 `--grad-comm bf16`。

## 读结果时要注意

- **EMA 滞后**：EMA 衰减 0.9999（与 REPA 相同），第 10k 步时 EMA 权重里还有 37% 是初始化权重（0.9999^10000），20k 步时 14%，
  所以 30k 步之前的 FID 主要反映 EMA 滞后，两组实验滞后程度相同，可以比较相对高低，但不要看绝对值。
- **训练中的 FID 只看趋势**：默认 10k 样本、SDE 50 步，比最终评测（25,250 样本、SDE 250 步）偏高。FID 随样本数有偏，
  不同样本数的 FID 不能比较；`fid_ref_test.json` 里记录了 10k 和 25,250 张真实训练图对测试集的 FID，作为同样本数下的下限。
- **和论文数字不可比**：数据集不同；本工程用 pytorch-fid 的 Inception，REPA 论文用 ADM 的 TensorFlow 评测脚本。
- **REPA 那一组每步更慢**：每步要多跑一次 DINOv2-B 前向。B/2 下这部分开销占比明显，同样 200k 步 REPA 组会晚结束，
  比较时按步数对齐，不按墙钟时间对齐。
- **最近邻相似度只用来初筛**：本机全量 Food-101 上，随机 1000 张测试图到训练集最近邻的 DINOv2 余弦 p50 0.818、p99 0.950；
  其中 2 张不低于 0.99，1 张与训练集里的图逐像素相同，说明 Food-101 的训练集和测试集之间本身就有重复照片。
  同一道菜（例如蒸笼里的小笼包）不同照片的相似度也能到 0.94 左右。判断是否背图要看并排图：构图、餐具、背景都和某张训练图一致，
  只差细节，才算背下了训练图。

## 与 REPA 官方实现的关系

与 [REPA 官方代码](https://github.com/sihyun-yu/REPA) 一致的部分（已在本机数值对照，见下一节）：SiT 结构与初始化、线性插值 + v 预测损失、
投影损失、t~U(0,1)、标签丢弃 0.1、AdamW（lr 1e-4、无 weight decay）、全局 batch 256、梯度裁剪 1.0、EMA 0.9999、
DINOv2 预处理与位置编码重采样、euler / heun / Euler–Maruyama 采样器及带区间的 CFG。

有意不同的部分：

| 项 | 本工程 | REPA 官方 | 原因 |
|---|---|---|---|
| 水平翻转 | 默认开（`--no-hflip` 关闭） | 无 | Food-101 训练集只有 75k 张，200k 步约 680 个 epoch；翻转图单独编码，不是把潜变量直接翻转 |
| 训练精度 | bf16 autocast | fp16 + loss scaling | Ada 支持 bf16，不需要 loss scaling |
| DINOv2 前向精度 | fp16 autocast（`--dino-dtype`） | fp16 autocast | bf16 下少数 token 的对齐目标偏差很大，见下一节 |
| DINOv2 实现 | 自带实现，读 HF `facebook/dinov2-base` 权重 | torch.hub `dinov2_vitb14` | 不依赖 transformers、方便离线拷贝；加载时按 REPA 的方式重采样位置编码，输出与 torch.hub 版逐位一致 |
| SD-VAE 实现 | 自带实现，读 `stabilityai/sd-vae-ft-ema` 权重 | diffusers `AutoencoderKL` | 不依赖 diffusers；编码结果与 diffusers 逐位一致，解码差异在浮点误差以内 |
| 训练中评测 | 每 10k 步算测试集 FID | 只存样本，训练后单独评测 | 练习要比较 FID 曲线 |

## 已做的验证（本机 3090 / CPU，只做数值对照和小子集流程检查，没有做正式训练）

与 REPA 官方代码逐项对照（fp32、关闭 TF32、随机权重）：

| 项目 | 结果 |
|---|---|
| SiT S/B/L/XL 结构 | 参数量、state_dict 键完全一致（权重可互相加载）；速度输出与投影特征最大相对误差 ≤ 8e-7 |
| 训练损失 | 去噪损失、投影损失与官方 `SILoss` 一致（相对误差 ≤ 1e-7） |
| 采样器 | euler / heun / Euler–Maruyama，CFG 1.8–4、引导区间 [0,0.7] 和 [0.3,0.8]，注入同一组噪声后最大相对误差 ≤ 3e-7 |
| DINOv2 目标 | 自带实现在 64 张真实图上与官方 torch.hub `dinov2_vitb14`（含位置编码重采样）、transformers `Dinov2Model` 的 fp32 输出逐位一致；fp16 autocast 下与 torch.hub 逐 token 余弦最低 1.0000 |
| SD-VAE | 自带实现与 diffusers `AutoencoderKL` 参数量相同（83,653,863）；16 张真实图编码的后验均值、标准差逐位一致；解码在 CPU 单张时逐位一致，批量时相对差 ≤ 1.4e-5，小于 diffusers 自身改变 batch 大小造成的差异；解码成 uint8 后 99.992% 的像素相同，其余差 1 |
| FID | Fréchet 距离与 pytorch-fid 的实现一致（2048 维相对差 < 1e-7，快约 30 倍）；整条流程与 `python -m pytorch_fid` 读 PNG 的结果相对差 5.6e-4 |

其他检查：

- 采样器在高斯数据的解析速度场上，生成分布的均值和标准差与目标一致。
- 分布式工具：gloo 1/2/3 进程下，不等长 all_gather、采样器分片、中途续训的数据顺序都与单进程一致。
- 三种数据布局（imagefolder 全量、parquet、ETH）的预处理结果逐像素一致，类别编号符合官方顺序。
- 冒烟测试（5 类 × 40 张）单进程和 2 进程全流程通过：预处理、编码、参考统计量、训练、续训、best.pt、最终评测、画图。
- `run/04`–`07` 用 `TORCHRUN=echo` 空跑检查了拼出的命令。
- `08_nearest_train.sh`：用已知答案的拼图检查（64 格里训练图原样、水平翻转、加 ±12 的噪声、换成测试图各 16 张）。DINOv2 特征下，
  前三种 48 张全部找回原图，翻转全部识别正确；Inception 特征下也全部找回原图，但加噪声的有 1 张把翻转判反。
  2 卡评测、最后一行没填满（13 张）的拼图也能正确切分、还原类别。全量训练集在本机 3090 上首次提特征 92 秒，整个脚本 101 秒。
- 在本机复现了服务器的包组合（huggingface_hub 2.7.0 + transformers 4.57 + diffusers + peft，`import transformers` 报的错与服务器相同），
  在这个环境里跑通了 `check_env.sh`、01–03（极小子集，02 用 2 进程）和 `train.py --max-steps 0`（单进程和 2 进程，含 REPA、评测自检）。

验证中发现并已修复的问题：

1. HF 版 DINOv2 在前向时插值位置编码，不带 antialias，与 REPA 不同，部分 token 的对齐目标与 REPA 的余弦只有 0.11。
   改为加载时按 REPA 的方式重采样。
2. DINOv2 在 bf16 下少数 token 的目标方向偏差大（与 fp32 的余弦最低 0.19，fp16 为 0.97，两者速度相同），默认改为 fp16。
3. 多卡时各 rank 的 EMA 初始化不一致（DDP 只同步了训练模型），评测会混用不同的 EMA。改为 DDP 同步后重置 EMA，
   启动时检查各 rank 的模型和 EMA 完全一致。
4. anaconda 的 MKL 版 numpy 先于 torch 导入时，fork 出的子进程被绑到 2 个核上，预处理从 875 img/s 掉到 161 img/s。
   子进程启动时恢复 CPU 亲和性。
5. 服务器上 transformers 4.x 要求 huggingface_hub < 1.0，而装的是 2.7.0，`import transformers` 直接失败；diffusers 又会经由 peft
   导入 transformers，所以 02 加载 VAE 时报错。改为自带 SD-VAE 和 DINOv2 实现，不再导入这两个库。

没有验证的：真实 8 卡 NCCL 运行、L20 上的实际显存和吞吐、完整 200k 步的训练结果。所以服务器上先跑 `NPROC=8 bash run/smoke_test.sh`。

## 常见问题

- `stdout.log` 里有 `SignalException: Process ... got signal: 2`（或 `15`）和 `Sending process ... closing signal SIGTERM`：
  这不是训练报错，是 torchrun 收到中断信号（2 = Ctrl+C，15 = 终止）后在结束各 rank。旧版 04 在前台等待，终端里按 Ctrl+C
  就会停掉训练；当前版本的任务与终端脱离，不会再这样。真正的训练报错是 `[rankN]: Traceback ...` 加最后一行异常。
- 报 `huggingface-hub>=0.34.0,<1.0 is required ... but found huggingface-hub==2.x`：这是旧版代码通过 diffusers / transformers
  加载权重时的错误，更新到当前代码即可，不需要改服务器上的包。
- 02 中途失败后重跑：`train_latents.npy` 在 `latents_meta.json` 写入前都算未完成，直接重新运行 `bash run/02_encode_latents.sh` 会从头编码。
- 容器里 NCCL 卡住：先试 `export NCCL_P2P_DISABLE=1`（可写进 `run/env.local.sh`）。
- PCIe 多卡梯度同步慢：`nvidia-smi topo -m` 看卡间连接，`NCCL_DEBUG=INFO` 看 NCCL 走的是 P2P 还是 SHM；
  训练日志的 img/s 明显低于上面的估算时可以加 `--grad-comm bf16`，梯度 all-reduce 通信量减半。
- 两组评测同时跑：先 `GPUS=0,1,2,3 RUN=b2_repa bash run/06_eval.sh`，看到采样进度后按 Ctrl+C（只停止查看，评测继续），
  再 `GPUS=4,5,6,7 RUN=b2_base bash run/06_eval.sh`；进度用 `bash run/status.sh` 看（`--standalone` 会各自选空闲端口）。
- 评测时显存不够：减小 `--eval-batch`（每卡采样 batch，默认 250）或 `--eval-vae-batch`（VAE 解码小批，默认 32）。
- 服务器不能访问 Hugging Face：权重目录拷过去，`VAE_PATH`、`DINO_PATH` 指向本地目录即可，加载时不会联网。
- 两组实验端口冲突：`PORT_REPA`、`PORT_BASE`、`PORT` 改成别的端口。

## 测试过程

服务器（8×L20）上 Run 1 训练完后做的检查：用 b2_repa 和 b2_base 的 `best.pt`（测试集 FID 最好时的 EMA 权重，
分别在第 170k 步和第 190k 步）各生成 64 张开 CFG 的样本，再到训练集里找与每张样本最相似的图，看模型有没有背下训练图。
`results/` 里是服务器上的原始输出，`summary.txt` 和 `nn.json` 里的路径是服务器上的路径。

### 1. 生成样本

```bash
source run/env.sh
GPUS=0 RUN=b2_repa bash run/06_eval.sh --num-samples 64 --cfg-scale 4.0 --tag cfg4 --out-dir "$RUNS_DIR/b2_repa/vis"
GPUS=0 RUN=b2_base bash run/06_eval.sh --num-samples 64 --cfg-scale 4.0 --tag cfg4 --out-dir "$RUNS_DIR/b2_base/vis"
```

采样设置：SDE 250 步、fp32，整条轨迹都用 CFG 4.0，单卡、seed 0。两个模型用的是同一组类别和初始噪声，
所以两张拼图的同一格一一对应。两个实验的 `vis/cfg4_grid.png` 拷出后分别改名为 `results/cfg4_grid_repa.png` 和
`results/cfg4_grid_base.png`：

| b2_repa（SiT-B/2 + REPA，170k 步） | b2_base（SiT-B/2，190k 步） |
|---|---|
| ![b2_repa 的 64 张样本](results/cfg4_grid_repa.png) | ![b2_base 的 64 张样本](results/cfg4_grid_base.png) |

<details>
<summary>每格的类别（两张拼图相同）</summary>

| 行 | 第 1 列 | 第 2 列 | 第 3 列 | 第 4 列 | 第 5 列 | 第 6 列 | 第 7 列 | 第 8 列 |
|---|---|---|---|---|---|---|---|---|
| 1 | fried_rice | garlic_bread | cheese_plate | beef_carpaccio | gnocchi | chocolate_cake | escargots | beignets |
| 2 | edamame | baklava | macarons | chicken_quesadilla | croque_madame | chocolate_mousse | french_toast | caesar_salad |
| 3 | french_fries | beef_tartare | carrot_cake | caprese_salad | ceviche | gyoza | bread_pudding | frozen_yogurt |
| 4 | greek_salad | lobster_bisque | hot_dog | cheesecake | lobster_roll_sandwich | hot_and_sour_soup | breakfast_burrito | baby_back_ribs |
| 5 | guacamole | dumplings | lasagna | grilled_cheese_sandwich | donuts | bruschetta | crab_cakes | beet_salad |
| 6 | chicken_curry | apple_pie | macaroni_and_cheese | creme_brulee | fish_and_chips | grilled_salmon | eggs_benedict | french_onion_soup |
| 7 | fried_calamari | churros | huevos_rancheros | club_sandwich | hummus | filet_mignon | deviled_eggs | chicken_wings |
| 8 | hamburger | cannoli | cup_cakes | foie_gras | bibimbap | clam_chowder | ice_cream | falafel |

</details>

两张拼图里的样本基本都能认出是对应的菜。同一格的构图很像、细节不同，例如第 2 行第 3 格的马卡龙都是粉、黄、蓝叠在一起，
第 4 行第 4 格都是黄盘子中间一摊红色酱汁。这是同一个初始噪声分别经过两个模型的结果，真实照片之间不会有这种逐格对应。

### 2. 在训练集里找最相似的图

```bash
RUN=b2_repa bash run/08_nearest_train.sh
RUN=b2_base bash run/08_nearest_train.sh
```

两个实验的 `vis/cfg4_nn_dinov2/` 拷出后分别改名为 `results/cfg4_nn_dinov2_repa/` 和 `results/cfg4_nn_dinov2_base/`。
`rowN.jpg` 对应拼图第 N 行，每行最左是生成图，右边是训练集里 DINOv2 特征最相似的 5 张；`summary.txt` 是汇总。

| | 最近邻相似度 p50 | p90 | 最高 | 不低于真实图基线 p99（0.950）的张数 |
|---|---|---|---|---|
| 真实图基线：随机 1000 张测试图 | 0.818 | 0.906 | 1.000 | |
| b2_repa | 0.833 | 0.897 | 0.943 | 0 |
| b2_base | 0.834 | 0.910 | 0.950 | 1（第 5 行第 2 格） |

两个模型相似度最高的都是第 5 行第 2 格的小笼包（b2_repa 0.943，b2_base 0.950）。b2_base 这张是唯一加了红框的，
对照在 `results/cfg4_nn_dinov2_base/row5.jpg` 的第 2 行：最相似的 5 张训练图都是蒸笼里的小笼包，
但个数、摆放、垫纸和背景都和生成图不同。

![b2_base 拼图第 5 行的最近邻对照](results/cfg4_nn_dinov2_base/row5.jpg)

### 3. 结论

- 两个模型的 64 张样本里没有发现背下训练图的情况。两个模型相似度最高的前 5 张都逐张对比过（小笼包、总汇三明治、薯条、
  魔鬼蛋、胡萝卜蛋糕、炸鱼薯条），和最近的训练图只是同一道菜、构图相近，摆放、餐具和背景都不同。
- 生成图最近邻相似度的中位数（0.833、0.834）比真实测试图（0.818）略高，CFG 4.0 让样本更接近各类菜最常见的样子。
  b2_base 的 p90 和最高值比 b2_repa 略高，但只有 64 张样本，这点差别说明不了哪个模型更容易背图。
- 最相似的训练图和生成图不是同一类的：b2_repa 有 5 张（例如第 4 行第 4 格的 cheesecake 最像 panna_cotta，
  第 1 行第 6 格的 chocolate_cake 最像 red_velvet_cake），b2_base 有 1 张（第 8 行第 7 格的 ice_cream 最像 chocolate_cake）。
  这几张的最高相似度只有 0.50～0.78，低于真实图基线的中位数，和训练集里的图都不太像，更可能是这几张画得不太像本类，不是背图。
- 真实图基线的最高值是 1.000，原因在 Food-101 本身：训练集和测试集之间有重复照片。本机核对过同样抽到的 1000 张测试图，
  其中 1 张和训练集里的图逐像素相同。
- 这里只看了 64 张开 CFG 的样本。要更全面地判断是否背图，还要看完整评测（`RUN=b2_repa bash run/06_eval.sh`，
  25,250 张、不开 CFG）里测试集 FID 和训练集 FID 的差距。
