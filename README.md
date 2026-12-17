<div align="center">

# LeWorldModel on a Laptop GPU

**在一块 8GB 笔记本显卡上复现 LeWorldModel（JEPA 世界模型 + SIGReg），并做干净的消融**

*Reproducing [LeWorldModel](https://arxiv.org/abs/2603.19312) on a single 8 GB laptop GPU — with multi-seed evaluation and controlled ablations*

[论文 Paper](https://arxiv.org/pdf/2603.19312v1) · [上游代码 Upstream](https://github.com/lucas-maes/le-wm) · [数据与权重 Data](https://huggingface.co/collections/quentinll/lewm) · [项目主页 Website](https://le-wm.github.io/)

<img src="assets/lewm.gif" width="70%">

</div>

---

## TL;DR

| | 本仓库 | 论文 |
|---|---|---|
| 硬件 | RTX 2000 Ada **Laptop，8 GB，40 W** | 单张数据中心 GPU |
| 训练预算 | 10 epoch · batch 128（与论文相同） | 10 epoch · batch 128 |
| 分辨率 | **112 px** | 224 px |
| 墙钟时间 | **≈ 8.3 小时 / 次** | "a few hours" |
| PushT 成功率（最好） | **95.0 ± 2.0 %**（v2） | 96.0 ± 2.83 % |
| PushT 成功率（最接近论文配方：从零训练） | **89.5 ± 3.8 %** | 96.0 ± 2.83 % |

- **复现：基本成功。** 在 8GB 笔记本 GPU 上，论文同等的 10 epoch 预算即可让 PushT 规划成功率达到论文水平的误差范围附近。
- **一个干净的消融：** 在 LeWM 的单步预测目标上加一个 **2 步链式预测损失**，同一管线下成功率 **82.5 % → 92.0 %（+9.5 pp）**。
- **一个实用的坑：** 从零训练的 encoder 在训练中途，BatchNorm 的运行统计量明显滞后，导致**中途快照的评测被低估最多 20 pp**；用 precise-BN 重校准即可修正。

<p align="center"><img src="images/results_success.png" width="92%"></p>

<sub>所有数字：PushT，评测 seed 42 / 0 / 1 / 2 × 每个 50 局，均值 ± 样本标准差；CEM 300 样本 × 30 轮，horizon 5，eval budget 50，goal offset 25（论文协议）。蓝色为本项目训练的模型，灰色为基线。</sub>

---

## 主要发现

### 1 · 2 步链式损失是最关键的改动（+9.5 pp）

上游 LeWM 只训练**单步**预测（`num_preds: 1`）。但规划时 CEM 会把模型**自回归展开 5 步**，并且会主动寻找模型预测出错的动作序列（adversarial planning）。我们用五个诊断探针定位到了这个问题（见下文），于是在训练中加入一步"用自己的预测当历史，再往前预测一步"：

```text
单步（teacher forcing）:   [e0 e1 e2] + a0..a2  ──predictor──▶  ê1 ê2 ê3      L1 = ‖ê1:3 − e1:3‖²
链式第 2 步（自回归）:      [e1 e2 ê3] + a1..a3  ──predictor──▶           ê4  L2 = ‖ê4 − e4‖²

Loss = L1 + 0.5 · L2 + 0.09 · SIGReg
```

只多一次 predictor 前向，几乎不增加算力。**其余设置完全相同**的两次训练：

| 训练 | 链式损失 | 成功率（4 seed） | 执行探针 | 验证集 1 步误差 | 验证集 2 步误差 |
|---|:---:|---|:---:|:---:|:---:|
| `#1`  `v15-ms0.0-ep10` | ✗ | 82.5 ± 4.4 % | 12 / 20 | 0.0051 | 0.0131 |
| `B`   `v15-ms0.5-ep10` | ✓ | **92.0 ± 3.7 %** | 15 / 20 | 0.0034 | **0.0078（−40 %）** |
| `v2`（旧数据管线） | ✓ | **95.0 ± 2.0 %** | 17 / 20 | — | — |

<sub>执行探针：20 对起点/目标，CEM 计划在真实环境中执行的成功数。验证误差在按 episode 划分的同一验证集上计算（`scripts/val_metrics.py`）；v2 使用旧的按帧划分，误差不可比，故不列。</sub>

链式损失让 2 步自回归预测误差下降约 40 %，规划时 CEM 可利用的预测误差随之变少，成功率提高。多步隐空间一致性损失本身不是新方法（PlaNet 的 latent overshooting、TD-MPC、V-JEPA 2-AC 都用过类似思路），这里的贡献是**在 LeWM + SIGReg 设定下的受控实证**。

### 2 · 预训练 encoder：加速前期，但不决定终点

| 训练 | Encoder | 第 1 epoch | 第 10 epoch（4 seed） |
|---|---|:---:|:---:|
| `B` | ImageNet-21k 预训练 ViT-Tiny | 82 % | **92.0 ± 3.7 %** |
| `A` | **从零训练**（与论文一致） | 28 % | **89.5 ± 3.8 %** |

两者终点差异不显著（Welch t ≈ 0.9）。预训练的价值主要在前 5 个 epoch——**训练预算很短时才重要**。

<p align="center"><img src="images/results_per_epoch.png" width="92%"></p>

### 3 · 从零训练时，中途快照需要重校准 BatchNorm

从零训练的 encoder 在较高学习率下特征分布漂移很快。训练时 BN 用的是当前 batch 的统计量，看不出问题；但评测（eval 模式）用的是**滞后的指数滑动平均**，于是：

- 第 1 epoch 快照：projector BN 的均值偏差达 **0.82 个标准差**（预训练 encoder 只有 0.05），推理模式下验证集 SIGReg 高达 52（重校准后 1.7，正常值约 1.4）；
- 成功率被低估：第 1 / 2 / 3 epoch 分别 **8 → 28 %、46 → 58 %、56 → 72 %**（重校准前 → 后）；
- 学习率衰减到 0 后问题自行消失，**最终模型不受影响**。

修正方法：`scripts/recalibrate_bn.py`（precise-BN：用 200 个训练 batch 重新统计 BN，写入新的 checkpoint 目录）。画学习曲线时，所有被比较的模型都应同样处理。

### 4 · 评测要多 seed

同一个模型在不同评测 seed 上可以相差 10 pp 以上（v1：4 % ~ 22 %）。单 seed 结论曾让我们误判"v1 与随机策略无异"——多 seed 后 v1 为 12.0 ± 7.8 %，随机策略 5.0 ± 2.6 %。本仓库所有结果都是 4 seed × 50 局。

---

## 与论文的差异（全部显式声明）

| 项目 | 论文 / 上游 | 本仓库 |
|---|---|---|
| 训练与评测分辨率 | 224 px | **112 px**（patch 16 → 每帧 49 个 token） |
| 预测损失 | 单步 | 单步 + **0.5 × 2 步链式**（`MULTISTEP_WEIGHT`，设 0 即原版） |
| Encoder | ViT-Tiny 从零 | `B` / `v2`：ImageNet-21k 预训练并微调；`A`：从零 |
| 学习率 | 全部参数 5e-5，按 epoch warmup | encoder 5e-5、其余模块 **5e-4**；**按 step** warmup 1400 步 + cosine |
| 数据划分 | 按帧随机 | **按 episode** 划分（避免 train/val 泄漏） |
| 评测协议 | 起点/目标取自数据集轨迹 | 相同 |

另有一个**有意保留**的已知问题：timm 的 in21k encoder 期望归一化参数 mean = std = 0.5，而管线用的是 ImageNet 统计量。为了让各组对比只差一个变量，所有训练都保持一致，未修正。

---

## 快速开始

### 1. 环境

```bash
uv venv --python=3.10 && source .venv/bin/activate
uv pip install "stable-worldmodel[train,env]" timm hdf5plugin
# 已知依赖冲突（numpy 2.x / pyarrow）：
uv pip install "numpy<2" "pyarrow>=12,<14" "datasets>=2.0,<3.0"

export STABLEWM_HOME=$PWD/data
```

### 2. 数据

从 HuggingFace 下载 [`quentinll/lewm-pusht`](https://huggingface.co/datasets/quentinll/lewm-pusht)（国内可用 `hf-mirror.com`），解压到 `data/pusht_expert_train.h5`，再预处理成 112 px 版本（46 GB → 7.25 GB，训练数据吞吐提升约 4 倍）：

```bash
zstd -d data/pusht_expert_train.h5.zst -o data/pusht_expert_train.h5
python scripts/preprocess_112.py          # → data/pusht_expert_train_112.h5
python scripts/verify_pipeline_equiv.py   # 可选：验证与原始管线逐像素等价
```

### 3. 训练

PushT 训练在 notebook `reproduce-local-pusht.ipynb` 里（可直接在 Jupyter 中运行）。也可以无头运行，超参用 `--set` 覆盖，不改 notebook 文件：

```bash
# B：预训练 encoder + 链式损失（默认配置）
python scripts/run_notebook_headless.py

# A：从零训练 encoder
python scripts/run_notebook_headless.py --set PRETRAINED_ENCODER=False

# #1：去掉链式损失（消融）
python scripts/run_notebook_headless.py --set MULTISTEP_WEIGHT=0.0
```

每个实验写入独立目录 `data/checkpoints/pusht/lewm-<EXP_NAME>/`（含逐 epoch 快照 `epochs/epNN/`），日志在 `data/runs/<EXP_NAME>.log`，并生成一份带输出的 notebook 副本。如果目录与 wandb run id 不一致，训练会拒绝启动，避免误续训覆盖已有结果。

### 4. 评测

```bash
# 多 seed 评测：每次写入独立目录，不覆盖
python scripts/run_eval.py --policy pusht/lewm-v15-ms0.5-ep10 --img-size 112 --seeds 42 0 1 2
python scripts/run_eval.py --policy random --seeds 42 0 1 2
python scripts/run_eval.py --summary                     # 汇总成 均值 ± 标准差

# 评测训练中途的快照（从零训练的模型需先重校准 BN）
python scripts/recalibrate_bn.py --policy pusht/lewm-<EXP_NAME>/epochs/ep01 \
                                 --out    pusht/lewm-<EXP_NAME>/epochs-bnrecal/ep01
```

> ⚠️ 不要在训练时同时跑评测或探针：两个任务会争抢同一块 8 GB GPU。

### 5. 诊断探针

当成功率远低于预期时，这五个探针能逐层定位问题出在**表示 → 代价函数 → 求解器 → 真实执行**的哪一环：

```bash
python scripts/probe_cost_ranking.py   --img-size 112 --policy pusht/lewm-<EXP_NAME>  # 代价能否区分专家/随机动作
python scripts/probe_cem_offline.py    --img-size 112 --policy pusht/lewm-<EXP_NAME>  # CEM 能否找到低代价解
python scripts/probe_execution.py      --img-size 112 --policy pusht/lewm-<EXP_NAME> --n-pairs 20  # 计划在真实物理中能否成功
python scripts/probe_rollout_error.py  --img-size 112 --policy pusht/lewm-<EXP_NAME>  # 多步 rollout 误差增长
python scripts/val_metrics.py --policy pusht/lewm-<EXP_NAME>                           # 统一验证集指标（1 步 / 2 步误差、SIGReg）
```

正是这条证据链（代价排序正常、CEM 收敛正常，但执行时专家 10/10 vs CEM 3/10）指向了"CEM 在利用模型的多步预测误差"，从而引出了链式损失。

---

## 项目历程

| 阶段 | 做了什么 | PushT 成功率 |
|---|---|:---:|
| 上游配方 1 epoch | 224 px，从零；发现上游按 epoch warmup，1 epoch 全程处于 warmup | 10.0 % |
| v1 | 冻结预训练 encoder，112 px，5 epoch；训练损失健康但规划失败 | 12.0 % |
| 诊断 | 五个探针 → 根因：CEM 利用多步 rollout 误差 | — |
| **v2** | 解冻 encoder + 2 步链式损失 + 10 epoch（11.5 h） | **95.0 %** |
| 审计 | 全项目代码/配置/口径审计，修正基准数字与若干配置风险 | — |
| v1.5 管线 | 112 px 预处理、按 episode 划分；训练 3.3 → 4.4 it/s | — |
| 消融 | `#1` 无链式损失 / `B` 新管线复现 v2 / `A` 从零 encoder | 82.5 / 92.0 / 89.5 % |

完整实验记录（含审计、每个探针的数据、逐 epoch 表格）见 [`OPTIMIZATION_PLAN.md`](OPTIMIZATION_PLAN.md)。

---

## 局限

- **每个配置只训练了 1 次。** 我们的 ± 是评测 seed 间的波动；论文的 ± 2.83 是 3 次独立训练间的波动，二者口径不同。+9.5 pp 的结论还需要补训练 seed 才能完全确认。
- **只在 PushT 上做了消融**，并且是 112 px。链式损失的收益在 224 px 或其他环境中是否同样成立，尚未验证。
- 本地数据集为 18,685 条 episode、平均 125 步，与论文描述的 20,000 条、平均 196 步不一致，原因未查明。

**下一步：** `#1` 和 `B` 各补 2 个训练 seed；在 TwoRoom / Cube 上验证链式损失；6 epoch 短训练；224 px 从零训练。

---

## 仓库结构

```text
reproduce-local-pusht.ipynb   PushT 训练 notebook（v2 配方 + v1.5 数据管线 + 实验隔离）
reproduce.ipynb               Colab / Mac 版复现 notebook（TwoRoom）
jepa.py · module.py · train.py · eval.py    上游 LeWM 代码（eval.py 未改动）
mods/
  timm_encoder.py             ImageNet-21k ViT-Tiny 适配（checkpoint 依赖此路径，勿改名）
  episode_data.py             按 episode 划分 + batch 采样器
scripts/
  run_notebook_headless.py    无头训练（--set 覆盖超参，生成带输出副本）
  run_eval.py                 多 seed 隔离评测 + 汇总
  recalibrate_bn.py           precise-BN 重校准
  val_metrics.py              统一验证集指标
  probe_*.py                  五个诊断探针
  preprocess_112.py · verify_pipeline_equiv.py · bench_dataloader.py   数据管线工具
  make_readme_figures.py      生成本页图表
docs/
  RUNBOOK.md                  逐步运行手册（含 wandb run id 检查清单）
  ANALYSIS.md                 LeWM 原理与源码解析（架构、SIGReg、训练与规划）
接手文件-2026-12-15.md          项目交接文档（入口）
OPTIMIZATION_PLAN.md          详细实验记录与审计
archive/                      各阶段 notebook 快照与旧文档
```

`data/`（数据集、权重、评测视频）、`wandb/`、`outputs/` 体积较大，不入库。

---

## 致谢与引用

本项目基于 Lucas Maes、Quentin Le Lidec、Damien Scieur、Yann LeCun、Randall Balestriero 的 [LeWorldModel](https://github.com/lucas-maes/le-wm)，以及 [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) 与 [stable-pretraining](https://github.com/galilai-group/stable-pretraining)。上游原版 README 见 [`README_original.md`](README_original.md)。

```bibtex
@article{maes_lelidec2026lewm,
  title   = {LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2603.19312},
  year    = {2026}
}
```

License: MIT（同上游）。
