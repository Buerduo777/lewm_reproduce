# LeWM 笔记本 GPU 低 Epoch 优化方案（pusht）

> 目标：在 RTX 2000 Ada（8GB / 40W）上，用 3-5 个 epoch 让 pusht 达到有竞争力的成功率（目标区间 50-70%，stretch goal 82%）。
> 项目卖点定位：**算力/样本效率**，而不是 epoch 数本身。

---

## 0. 当前进度（2026-09-27 更新）

**状态：v2 已完成 ✅ → 进入收尾（README + 发布）**

| 里程碑 | 结果 | 状态 |
|---|---|---|
| Stage 0 冒烟 | 50 步验证 compile + bs128 + 112px 不炸 | ✅ |
| v1 主力（5ep 冻结） | eval 0%@224 / 4%@112 → 进入根因诊断 | ✅ |
| 根因诊断（五连探针） | 锁定：CEM 利用多步 rollout 噪声（adversarial planning） | ✅ |
| v2 重训（解冻 encoder + 2 步链式损失，10ep @112） | ~11h / 3.3 it/s；wandb `pusht-v2-ep10-bs128-unfrozen-ms-0925-151450` | ✅ |
| probe 三连门控 | cost-rank 1/64；离线 CEM 0.52 vs 1.57；执行 **17/20=85%**（≥70% ✓） | ✅ |
| 完整 eval @112（50 episodes） | **94.0%（47/50）**；5ep 快照消融 88.0% | ✅ |
| README 消融表 + 发布 | 按 §6 清单执行 | ⏳ 进行中 |
| v0 从零对照 / v1.5 数据管线 | 原计划标"时间允许时补充" | ⏸ 可选，不阻塞发布 |

**产物落位**：
- 权重：`data/checkpoints/pusht/lewm/`（v2 终版）；`data/checkpoints/pusht-v2-final/lewm/`（重评用同权重副本）
- 视频：`data/pusht-v2-final/`（94% 那批：50 个 `env_*.mp4` + `pusht_results.txt`）；`data/pusht-ep4-snapshot/`（88% 快照视频，已改名保留）
- 回归套件：`scripts/probe_*.py`（五连探针可复跑）

**eval 细节备注**：
- 失败集索引 15/32/38（env_34 为成功集，视频"还想动"是 anytime 达标冻结所致）
- 成功判定：anytime（达标即冻结），阈值 位置差<20px 且角度差<20°；eval_budget=50 为论文协议（50 帧 @15fps ≈ 3.3s 视频）
- 扩展预算评测（eval_budget=150）经确认取消，不列入计划

---

## 1. 核心结论：为什么"epoch 数"不能直接对比

| | 步数/epoch | 总步数 |
|---|---|---|
| 论文（100 epochs, bs128） | ~13,934 | ~139 万步 |
| 我们（5 epochs, bs64） | 27,867 | ~13.9 万步 ≈ **论文的 10%** |

- 如果 10% 算力能达到 82%，这是很好的开源项目——但要写成
  **"LeWM-lite：用约 10% 算力达到 X%"**，而不是 "3 epochs 媲美 100 epochs"。
- 82% 不是承诺目标，是 stretch goal；必须附"同等步数下 从零训练 vs 预训练编码器"的消融表，才算站得住。
- **收益前载**：大模型训练普遍遵循"前期取得大部分精度、后段边际递减"（DeepSeek-V4.1-Flash 的 effort 消融同样如此）→ 这是低 epoch 方案的理论依据，也是 README 叙事的核心论据。

## 2. 现状诊断：上一轮 1 epoch 只有 10% 的原因

| # | 问题 | 影响 |
|---|---|---|
| 1 | **LR 调度退化**：`warmup = 0.1 × max_epochs = 1`（epoch 级），cosine `T_max = 0→1` → 整个 epoch 都在 warmup，从没进入正常学习区间 | 致命，模型等于"没怎么学" |
| 2 | **Encoder 冷启动**：ViT 从头训练，前几个 epoch 提取的特征近乎随机，predictor 在垃圾特征上做回归 | JEPA 前期大部分算力在"磨"编码器 |
| 3 | **吞吐低**：2.27 it/s（224px + 无 compile + 4 workers），1 epoch 需 3.4 小时 | 5 epoch 需 17 小时 |
| 4 | **数据冗余**：pusht 专家数据 178 万步高度自相似（慢速推块 + frameskip 5） | 每 epoch 有效信息远低于名义值 |
| 5 | **没用上已有资产**（tworoom checkpoint） | 白扔了已有的视觉特征 |

## 3. 优化杠杆（按性价比排序）

### S 级：预训练编码器（零训练成本、收益最大）

- **首选：`google/vit-tiny-patch16-224`（ImageNet-21k，192 维）**
  - `vit_hf(pretrained=True)` 一行改动，维度零变化（192 维、12 层、3 头）
  - 冻结 encoder，只训 projector / predictor
  - 已验证 `jepa.encode` 总是传 `interpolate_pos_encoding=True`，
    **训练 112px、评估保持 224px** 完全兼容（eval.py 不动）
  - ✅ 大厂背书（DeepSeek-V4.1-Flash）：编码器先 SigLIP 对比预训练（224px 足够）→ 主训练阶段**冻结** → **LR 衰减期才解冻**微调。我们 v1 冻结、v2 衰减期解冻末 4 层与之完全一致
- **Stretch：`timm` 的 `vit_small_patch14_dinov2.lvd142m`（384 维）**
  - 特征质量更强（DINOv2 对细粒度定位远好于 ImageNet 监督）
  - 代价：需在 `mods/` 下新建 timm wrapper（pos embedding 插值）+ `EMBED_DIM` 改 384
  - 留作 Plan B（环境已确认：timm 1.0.29 已装，无 dinov2 tiny，只有 small）

### S 级：修复 LR 调度

- 改为 **step 级** warmup 300 步，峰值 LR 提到 **5e-4**（冻结编码器后新 head 可 10× LR）
- cosine 衰减覆盖剩余全部步数
- 冻结 encoder 时 optimizer 只喂 `requires_grad=True` 的参数（省显存 + 防噪声）
- ✅ 大厂背书：DeepSeek-V4.1-Flash 在 45T token 训练中同样使用"线性 warmup（2000 步）+ 余弦衰减"，步级 warmup 是大模型训练的标准纪律

### A 级：吞吐翻倍（3.4 h/epoch → 1-1.5 h/epoch）

| 手段 | 预期 |
|---|---|
| `IMG_SIZE=112`（仅训练端，eval 保持 224） | 64 tokens vs 256 → encoder 快 3-4× |
| `torch.compile(mode="reduce-overhead")` | +10-30% |
| `BATCH_SIZE=128`（112px 下 8GB 放得下，BN 统计更好） | 步数减半 |
| `NUM_WORKERS=8` + prefetch 4 | 喂饱 GPU |

### A 级：数据去冗余（✅ 已获背书，升级为 v1.5）

- ✅ DeepSeek-V4.1-Flash 明确指出：**后训练收益几乎全部来自数据清洗/去重**（过滤隐性重复内容）——pusht 专家数据 178 万步高度自相似，正是"隐性重复"重灾区
- **不要按步降采样**：会破坏 frameskip=5 的 next-step 语义，eval rollout 会错位
- 正确做法：**按 episode 采样**（整条 episode 保留/丢弃），保留窗口连续性
- 执行顺序：v1 先不动数据（控制变量）；若 v1 结果仍受数据冗余拖累，再跑 v1.5

### B 级 / C 级

- **优化器**：schedule-free AdamW（比 Prodigy 稳，免调 warmup）——可选
- **eval 端**：CEM `num_samples=300` 已是论文默认；可试 `solver=adam` 或 horizon 微调
  （只影响最终成功率数字，不影响训练；若调了必须在 README 声明）
- **tworoom checkpoint 迁移**：特征风格差太远，收益不确定，放最后测

## 3.5 外部背书：DeepSeek-V4.1-Flash 训练纪律（arXiv:2609.19969）

> 该论文是 KV Cache 压缩方向的 LLM 部署工作，方法本身与视觉世界模型无关；
> 但其**训练方法论**与我们方案逐条吻合，可作为方案合理性的大厂背书。

| 论文做法 | 我们的对应方案 | 状态 |
|---|---|---|
| 编码器分阶段：SigLIP 预训练（224px 够）→ 主训练冻结 → LR 衰减期才解冻 | 预训练 encoder 冻结（v1）→ 衰减期解冻末 4 层小 LR（v2） | ✅ 已计划 |
| 线性 warmup + 余弦衰减 | 步级 warmup 300 步 + cosine | ✅ 已计划 |
| 后训练收益几乎全来自数据清洗/去重 | 按 episode 采样去冗余（v1.5） | ✅ 升级为 v1.5 |
| effort 消融：前期已取得大部分精度，后段边际递减 | "低 epoch 取得大部分收益"的叙事依据 | ✅ 写进 README |
| Muon / Sinkhorn 省优化器显存 | tiny 模型收益有限，不采纳（可选实验） | ⚠️ 不采纳 |

## 4. 实验矩阵

```mermaid
flowchart LR
    A["Stage 0 冒烟 ✅"] --> B["v1 主力 ✅<br/>5 ep 训练完成<br/>eval 0%@224 / 4%@112"]
    B --> C["根因诊断 ✅<br/>probe_* 五连探针<br/>CEM利用模型盲区"]
    C --> E["v2 修正重训 ✅<br/>解冻encoder(小LR)<br/>+2步链式损失(算法改进)<br/>10ep @112px 训练完成"]
    E --> P{"probe_execution ≥70%?<br/>✅ 17/20=85%"}
    P -->|否| Q["继续加epoch / 调损失权重"]
    P -->|是| R["完整 eval @112px ✅<br/>94.0%（47/50）"]
    Q --> E
    R --> G["README 消融表 + 发布<br/>（⏳ 进行中）"]
    C -. 可选 .-> D["v0 从零对照 / v1.5 数据管线<br/>（时间允许时补充）"]
    D --> G
```

### 各阶段说明与时间估计

| 阶段 | 内容 | 时长 | 目标 |
|---|---|---|---|
| Stage 0 冒烟 | 50 步验证 compile + bs128 + 112px 不炸 | ~30 min | ✅ 完成 |
| v1 主力 | 预训练 tiny 冻结 + 112px + 步级 warmup，5 epochs | ~7 h 实际 | ✅ 训练完成；eval 4%@112（≈随机） |
| 根因诊断 | probe 五连：cost-ranking / 离线CEM / 真实执行 / 历史帧 / rollout误差 | ~1 h | ✅ 根因锁定：模型多步预测不可靠 |
| v2 修正 | 解冻 encoder + 2 步链式损失 + 10 ep @112 | ~11 h 实际 | ✅ 探针 85% → 完整 eval 94.0%（47/50） |
| v0 / v1.5 | 从零对照 / episode 级采样（可选补充） | 视情况 | ⏸ 可选，不阻塞发布 |
| 收尾 | eval ✅ + README 对比表 + 发布 | ~1 h | ⏳ 进行中 |

> v1 实测 3.7 it/s（冻结编码器），解冻后预计 ~2.5-3 it/s；10 ep ≈ 46-55k 步。
> 探针脚本即回归测试：重训后先跑三条 probe，真实执行成功率达标再进完整 eval。

## 5. 风险与回退

| 风险 | 回退 |
|---|---|
| `torch.compile` + HF ViT + bf16 不兼容/编译慢 | 冒烟阶段直接关掉 compile，损失 10-30% 速度 |
| bs128 爆 8GB 显存 | 回 bs64（112px 下每 epoch 1.2-2 h，仍可接受） |
| `google/vit-tiny-patch16-224` 下载失败 | 走 hf-mirror / 代理；或直接上 DINOv2-S（timm 走同一镜像） |
| 冻结编码器效果不如预期 | 解冻最后 4 层（小 LR 1e-5）微调 |
| 5e-4 LR 过猛 | 降回 1e-4 重跑（有 last.ckpt 断点续训兜底） |

## 5.5 MPC 失效根因（v1 评估 0% @224 / 4% @112 的完整证据链，2026 诊断）

训练损失健康（pred 0.046 / sigreg 1.16）但 MPC 成功率≈随机。逐一排除后锁定根因。

**证据链**（所有探针脚本在 `scripts/probe_*.py`，可复跑）：

1. **动作归一化无错配**。`get_column_normalizer` 的统计量是 2 维（对 `get_col_data('action')` 即原始 (N,2) 列），窗口 action 是 (4,10)；`Compose` 不吞异常，而训练 69,665 步没崩 ⇒ transform 在窗口化之前按 2 维生效（训练动作被正确 z-score）。CEM 候选直接在 N(0,1) 采样，与 z-score 后训练分布一致 ⇒ 动作流两端一致。
2. **eval 只有 1 帧历史**。`swm.World` 的 `infos['pixels']` 恒为 `(n_envs, 1, H, W, C)`（实测 step 后仍是 T=1）⇒ `rollout()` 的 H=1，前两步预测只用 1/2 帧历史（训练时 predictor 从未见过短序列）。但喂满 3 帧历史 + 2 个历史动作块的探针成功率仍 3/10 ⇒ **不是主因**。
3. **代价函数有判别力**（`probe_cost_ranking.py`，112px）：专家动作序列平均排名 3/64，90% 严格优于全部随机候选（专家代价 22 vs 随机 210）⇒ 模型能区分好/坏动作。
4. **CEM 求解器工作正常**（`probe_cem_offline.py`）：CEM 计划的模型代价 4.01 < 专家 13.84，100% 优于专家 ⇒ 求解器找到了模型眼中的更优解。
5. **真实执行失败**（`probe_execution.py`）：同样 (state, goal) 对，专家序列真实环境 10/10 成功；CEM 计划仅 3/10 成功，其余把块推飞 46–205px ⇒ **CEM 在利用模型预测误差**（classic adversarial planning：代价函数对 OOD 动作序列的估计失真，argmin 选中的是模型噪声谷）。
6. **rollout 误差量化**（`probe_rollout_error.py`）：沿专家轨迹 k=1..5 块归一化误差 ~0.45（中位 0.25-0.48），不爆炸但噪声水平与"起点→真值"距离同量级 ⇒ cost 信号被噪声淹没，argmin 不可靠。
7. **保守 CEM 无效**：var_scale 0.25–0.5、clip ±1、迭代 10 次、topk 60 的网格全部 1–2/10 ⇒ 调求解器救不回来。

**根因结论**：5-epoch 冻结编码器模型的隐空间动态对 5 步 MPC 不够可靠（1 步预测准 ≠ 多步规划准）。分辨率错配（112 训练 / 224 评估）是真实存在的次生问题，但即使 112@112 同样失败。

**✅ v2 修正已验证成功（2026-09-26）**：

| 指标 | v1（5ep 冻结） | v2 探针门控 | v2 完整 eval |
|---|---|---|---|
| 探针 1 cost-ranking（专家排名/64） | 3.0 | **1.0**（100% 优于随机） | — |
| 探针 2 离线 CEM（计划代价 vs 专家） | 4.01 vs 13.84 | **0.52 vs 1.57** | — |
| 探针 3 真实执行成功率 | 3/10 = 30% | **17/20 = 85%**（门控≥70% ✓） | — |
| 完整 eval（50 episodes） | 4% | — | **94.0%**（5ep 快照 88.0%） |

论文 100 epochs 端到端从零训练 ~82%；v2 用 **10% 步数 + in21k 暖启动 + 2 步链式损失**达到 94%。消融点：5ep 快照 88.0% vs 10ep 终版 94.0%（cosine 后半段仍有 6% 收益）。

**v2 修正方案**（对齐 DeepSeek"衰减期解冻"与"多步一致性"训练纪律）：

1. **解冻编码器**：in21k 初始化，encoder 小 LR（~5e-5）+ heads 正常 LR（5e-4），让特征适应 pusht 状态空间；
2. **新增多步预测损失**：训练时用 predictor 自回归 2–3 步并与真实未来隐变量对比（只多 1–2 次 predictor 前向，算力可忽略），直接压制 rollout 噪声——这是本项目对原论文的**算法级改进点**（论文只有 1 步损失）；
3. **10 epochs @ 112px**，评估保持 112px；
4. **回归测试**：重训后先跑 `probe_cost_ranking` → `probe_cem_offline` → `probe_execution` 三条探针，真实执行成功率 ≥70% 再进完整 eval。

## 6. 发布口径（"不被嘲笑"清单）

- [ ] 标题/README 用**算力效率**表述："~10% of paper compute"，不用 epoch 数做核心卖点
- [ ] README 引用**收益前载**论据（大模型 effort 消融边际递减），论证低 epoch 方案的合理性
- [ ] 附**消融表**：已有 5ep 88% vs 10ep 94% + v1 4% vs v2 94%；v0 从零对照未跑（可选补充，发布时标注缺口）
- [x] 附**训练曲线**（WandB `pusht-v2-ep10-bs128-unfrozen-ms-0925-151450`）与 **eval 视频/成功率**（`data/pusht-v2-final/`，94.0%）
- [ ] 所有偏离论文的改动（112px 训练、预训练 encoder、eval solver 调整）在 README 显式声明
- [x] 给出完整复现命令（notebook 已具备），注明硬件与墙钟时间
- [ ] pusht random 基线补跑（对照成功率）

## 7. 落地改动清单（notebook）

1. **超参 cell**：`IMG_SIZE=112`、`BATCH_SIZE=128`、`NUM_WORKERS=8`、`MAX_EPOCHS=5`
2. **模型 cell**：
   - `encoder`: `pretrained=True, patch_size=16, image_size=IMG_SIZE`
   - 冻结：`for p in encoder.parameters(): p.requires_grad = False`
3. **LeWMModule.configure_optimizers**：
   - step 级 `LinearLR(warmup=300)` + `CosineAnnealingLR(T_max=总步数-300)`
   - peak LR `5e-4`；optimizer 只传 `p for p in self.model.parameters() if p.requires_grad`
4. **训练 cell**：
   - `model = torch.compile(model, mode="reduce-overhead")`（放冒烟后决定去留）
   - 新 WandB `run_id`（避免已删除 id 的 CommError）
5. **eval 不变**：`eval.py --config-name=pusht.yaml policy=pusht/lewm`（224px 自动兼容）

## 8. v1.5 实现细则：数据管线工程化（护盘 + 喂饱 GPU）

> **定位**：只换"数据供给层"，**不改动 v1/v0/v2 任何主线训练超参**（模型、LR、损失、分辨率策略全部不变）。
> **前提**：必须在 v1 正式训练结束后执行——预处理要独占磁盘 I/O，不能与训练抢带宽。

### 8.1 动机（已确诊）

v1 实测为 I/O-bound：磁盘随机读满载（2-3 GB/s）、CPU 50-84%（解压+resize）、GPU 忙占比 ~15%（显存仅 1GB）。
瓶颈链：`磁盘随机读放大 → 解压 → 224→112 resize → GPU 秒算 → 空转等待`。

### 8.2 三步方案与读盘量化（5 epochs）

| 步骤 | 内容 | 读盘量 |
|---|---|---|
| 现状 | 43GB 224px 随机读 + 每轮 resize | ~200-300 GB |
| ① 112px 预处理数据集 | 一次性读 43GB → 存 ~10-12GB 新 h5 | **~50-100 GB** |
| ② episode 级顺序采样 | 只打乱 episode、窗口内顺序读 | **接近文件本身大小** |
| ③ 像素列 RAM 缓存（可选） | 预处理后 10-12GB 可全量 cache（30GB 内存） | **~12GB 一次 + 之后 ≈ 0** |

做完 ①②③ 后：训练提速（3 → 6-8 it/s）且对硬盘更友好，双赢。

### 8.3 预处理数据集设计（待实现）

- 输入 `data/pusht_expert_train.h5`；输出 `data/pusht_expert_train_112.h5`
- pixels 列逐帧 resize 到 112×112（双线性），其余列（action/proprio/state/episode_idx/step_idx）原样拷贝
- 压缩沿用 hdf5plugin；预期 ~10-12GB
- **训练侧改动**：`dataset_file` 指向新文件、移除 Resize transform（`IMG_SIZE` 仅作校验）
- **eval 不受影响**：eval.py 读的是原始 224px 文件（`datasets/pusht_expert_train.h5`）——原 43GB 文件必须保留
- ⚠️ 预处理只改变输入分辨率供给方式，不改 `IMG_SIZE=112` 的训练语义

### 8.4 episode 级采样（待实现）

- 读 `episode_idx` 列 → 构建 episode 边界索引
- 训练侧：episode 顺序打乱 + episode 内窗口顺序读（消除随机读放大）
- **顺带修复一个严谨性问题**：train/val 划分改为**按 episode**（现 random_split 按样本划分，同一 episode 会同时出现在 train/val，存在泄漏）——注意这属于数据侧改进，要在 README 声明
- ⚠️ 窗口语义不变：`num_steps × frameskip` 的窗口必须完整落在同一 episode 内

### 8.5 吞吐测量（`scripts/bench_dataloader.py`）

两个上限测量，判断剩余瓶颈：

| Phase | 测什么 | 解读 |
|---|---|---|
| data | 纯迭代 loader（不跑模型）| 数据供给 it/s 上限 |
| gpu | 固定 batch 循环前向+反向 | GPU 计算每步耗时 |

对比结论：
- 数据上限 ≈ 当前训练 it/s → I/O-bound → 做 ①/②
- 计算上限 ≈ 数据上限 → 已平衡
- 计算上限 ≪ 数据上限 → GPU-bound → 把省下的计算量加回（解冻/升分辨率/v2）

### 8.6 长期工程纪律（写进 README）

1. **数据预处理一次、复用多次**：训练循环内绝不重复 decode/resize
2. **采样顺序局部化**：episode 级采样为默认，不做全随机跳读
3. **磁盘吞吐纳入监控**：每次实验观察 `hardware/disk_read_mb_s`（HardwareMonitor 已记录）
4. **train/val 按 episode 划分**：防泄漏

## 9. 执行顺序（实际进度）

```
v1 训练 ✅ → v1 eval ✅（4%@112）→ 根因诊断 ✅ → v2 重训 ✅（10ep @112）
→ probe 门控 ✅（85%）→ 完整 eval ✅（94.0%）→ 【当前】README + 发布（§6 清单）
→ （可选）v0 对照 / v1.5 数据管线
```

v1.5 不改主线超参，只优化数据供给；其收益（提速 + 护盘）惠及 v0/v2 及所有后续实验。
