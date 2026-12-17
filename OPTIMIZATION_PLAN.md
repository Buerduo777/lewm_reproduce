# LeWM 笔记本 GPU 低 Epoch 优化方案（pusht）

> 目标：在 RTX 2000 Ada（8GB / 40W）上，用有限算力让 pusht 达到论文水平的成功率（论文 LeWM PushT = **96.0±2.83%**，3 训练 seed × 50 条轨迹；原文档写的"82%"有误，已更正）。
> 项目卖点定位：**算力/样本效率**，而不是 epoch 数本身。
>
> 原文（审计前版本）已存档：`archive/OPTIMIZATION_PLAN.before-audit-2026-12-15.md`。

---

## 0. 当前进度（2026-12-15 审计后更新）

**状态：v2 已完成 ✅（结果可信）→ 审计 ✅ → v1.5 数据管线 D1–D4 ✅ + random 基线 D7 ✅ → 待定：训练排期（见 §9）**

| 里程碑 | 结果 | 状态 |
|---|---|---|
| Stage 0 冒烟 | 50 步验证 compile + bs128 + 112px 不炸 | ✅ |
| v1 主力（5ep 冻结） | eval 0%@224 / 4%@112 → 进入根因诊断 | ✅ |
| 根因诊断（五连探针） | 锁定：CEM 利用多步 rollout 噪声（adversarial planning） | ✅ |
| v2 重训（解冻 encoder + 2 步链式损失，10ep @112） | ~11h / 3.3 it/s；132,770 步；wandb `pusht-v2-ep10-bs128-unfrozen-ms-0925-151450` | ✅ |
| probe 三连门控 | cost-rank 1/64；离线 CEM 0.52 vs 1.57；执行 **17/20=85%**（≥70% ✓） | ✅ |
| 完整 eval @112（50 episodes，seed 42） | **94.0%（47/50）**；第 5 epoch 末中途快照 88.0%（**非**独立 5ep 训练，见 §0.5） | ✅ |
| 全项目审计（代码/配置/实验设计） | 无推翻 94% 的 Bug；发现口径错误 + 配置风险，见 §0.5 | ✅ 2026-12-15 |
| v2 产物隔离（防误续训覆盖） | `checkpoints/pusht/lewm` → `checkpoints/pusht/lewm-v2-final` | ✅ 2026-12-15 |
| v1.5 数据管线 D1–D4 | 112px 文件 7.25GB；数据上限 4.39→~17-19 it/s；语义等价已验证；**局部化采样被否决**（扭曲 SIGReg），见 §8.7 | ✅ 2026-12-15 |
| D7 pusht random 基线 | **4.0%（2/50）/ 8.0%（4/50）**，同为 seed 42、同一组 episode（上游 `RandomPolicy()` 未设 seed，动作不可复现）→ 〔12-16 更正〕多 seed 后 random 5.0±2.6%、v1 12.0±7.8%，v1 弱于可用但**高于**随机，seed 42 的 4% 是低值 | ✅ 2026-12-15 |
| 训练 #1 `v15-ms0.0-ep10`（链式损失消融） | 8.4h（v2 11.5h）；4 seed **82.5±4.4%**（seed 42：88% vs v2 94%）；2步/1步误差比 2.58 vs v2 1.59；见 §8.8 | ✅ 2026-12-16 |
| 多 seed 重评（RUNBOOK 第 6 步） | v2 终版 **95.0±2.0%**（seed 42 重跑仍为 94%，评测给定 seed 可复现）；v1 12.0±7.8%（**高于**随机 5.0±2.6%）；见 §8.9 | ✅ 2026-12-16 |
| 训练 B `v15-ms0.5-ep10`（v2 配方 + 新管线） | **92.0±3.7%**（4 seed）；同管线链式损失贡献 **9.5 pp**；逐 epoch 曲线 82→96；见 §8.10 | ✅ 2026-12-16 |
| 训练 A `v15-ms0.5-ep10-scratch`（v0 从零对照） | **89.5±3.8%**（4 seed），与 B 92.0% 差异不显著 → 预训练对终点非必需，主要加速前期；见 §8.11 | ✅ 2026-12-17 |
| README 改写 + 发布 | 消融表（#1 / B / A）、多 seed 结果图、逐 epoch 曲线、偏离论文清单、局限；图由 `scripts/make_readme_figures.py` 生成 | ✅ 2026-12-17 |

**产物落位**：
- 权重：`data/checkpoints/pusht/lewm-v2-final/`（v2 终版，含 `last.ckpt` 与 `wandb_run_id.txt`；评测用 `policy=pusht/lewm-v2-final`）；`data/checkpoints/pusht-v2-final/lewm/`（逐字节相同的副本）；`data/checkpoints/pusht/lewm-ep4-probe/`（第 5 epoch 末快照，BN 计数 66,385 = 5×13,277 步）
- 视频：`data/pusht-v2-final/`（94% 那批：50 个 `env_*.mp4` + `pusht_results.txt`）；`data/pusht-v2-ep4-snapshot/`（88% 快照视频；注意该目录的 `pusht_results.txt` 追加了 5 次评测：v1@224 0% / v1@112 4% / v2 94% / 快照 88% ×2）
- 回归套件：`scripts/probe_*.py`（五连探针可复跑）

**eval 细节备注**：
- 失败集索引 15/32/38（env_34 为成功集，视频"还想动"是 anytime 达标冻结所致）
- 成功判定：anytime（达标即冻结），阈值 位置差<20px 且角度差<20°；eval_budget=50 为论文协议（50 帧 @15fps ≈ 3.3s 视频）
- 扩展预算评测（eval_budget=150）经确认取消，不列入计划（`data/pusht-v2-budget150/` 为中断残留空目录）

---

## 0.5 审计结论（2026-12-15）

**总判断**（审计当日）：优化成功（8GB 笔记本 GPU、~11h，PushT 94% ≈ 论文 96.0±2.83%，在误差范围内持平）；原配方复现为部分完成（TwoRoom 原配方 3ep 达 94%，PushT 从未按原配方完整训练）；各改动的单独贡献尚无法拆分。

> 〔2026-12-17 更新〕消融补齐后：复现**基本成功**（从零训练 A 89.5±3.8%）；链式损失同管线贡献 9.5 pp；预训练对终点不显著。贡献定位为**复现 + 受控消融报告**（低资源复现、链式损失消融、预训练消融、中途快照 BN 滞后），无方法新颖性、未超过论文；主要缺口是每个配置仅 1 个训练 seed。见 §8.8–§8.11 与 README。

### 已核实无问题
- 2 步链式损失下标正确（`[e0,e1,e2]→e1..e3`；`[e1,e2,ê3]+a1..a3→e4`），回灌 `pred_proj` 输出与 `jepa.rollout()` 一致
- 训练/评估图像预处理完全一致（spt `ToImage+Resize` 底层即 torchvision v2：先归一化后 bilinear antialias resize）
- 动作归一化两端一致（原始 2 维列 z-score；ddof 差异可忽略）
- 权重导出正确（已解包 `_orig_mod`，255 个 key 匹配）；v2 encoder 相对 in21k 初始化相对变化 11.3%（确实被微调）
- step 级 warmup 1400 + cosine→0 与 dashboard 吻合；探针与 eval 的变换/CEM/成功判定一致

### P0 口径更正
1. **论文 PushT 基准是 96.0±2.83%（Table 5，3 训练 seed × 50 条轨迹），不是 82%**。外部用官方 checkpoint 复测为 89–93%。→ v2 的 94% 是"持平论文"，不是"超越论文"。
2. **删除 DeepSeek-V4.1-Flash"背书"**：arXiv 号无法核实，且为 LLM 论文、与视觉世界模型领域不符。相关先例应引用世界模型文献（多步隐空间一致性：TD-MPC 系列；预训练编码器：DINO-WM；PLDM）。
3. **〔已核实，2026-12-15〕"~10% 算力"口径不成立**：论文附录 E 原文 "However, we train each world model for only 10 epochs. Empirically, we observe that 10 epochs are sufficient to reach the best performance"（PushT 主实验；TwoRoom/Cube/Reacher 同为 10 epochs），附录 D："We use a batch size of 128 with sub-trajectories of size 4"。上游 `config/train/lewm.yaml` 的 `max_epochs: 100` 与论文不符。→ v2（10 epochs, bs128）与论文**训练预算相同**；真实的效率差异只有：112px（encoder 每步约 1/4 token）与 ImageNet-21k 预训练暖启动（未计入算力）。对外口径改为"8GB 笔记本 GPU、论文同等 10 epoch 预算、~8–11h，PushT 94% vs 论文 96.0±2.83%"。附注：论文称 PushT 数据为 20,000 条 episode、平均 196 步，本地 `pusht_expert_train.h5` 为 18,685 条、平均 125 步（2,336,736 帧），差异原因未查明；论文 §3.1 称 predictor 为 6 层 transformer（~10M），附录 D 称"ViT-S backbone"，二者表述不一致（以代码为准：depth=6, heads=16）。

### P1 配置风险
4. **（已修复）重跑 notebook 会续训并覆盖 v2**：`CKPT_DIR=checkpoints/<TASK>/lewm` 内残留 v2 的 `last.ckpt` + `wandb_run_id.txt`，任何新的 pusht 训练都会从 v2 断点恢复、覆盖 `weights.pt` 并续接 v2 的 wandb 曲线。→ 已将目录改名为 `lewm-v2-final`。新训练前仍需为每个实验设独立目录名。
5. **预训练 encoder 输入归一化错配（确认的 Bug）**：timm `vit_tiny_patch16_224.augreg_in21k` 期望 mean=std=0.5，管线用 ImageNet 统计量（0.485/0.229）→ 输入约放大 2.2×、各通道偏移 0.07–0.42。v2 解冻微调已适应且训练/评估一致，94% 不受影响；但 v1（冻结）的失败可能部分源于此，"冻结 encoder 是根因"不能单独成立，in21k 暖启动的收益也被低估。后续对照实验保持现状以控制变量，修复单独作为一项实验。

### P2 实验设计漏洞（削弱结论力度）
6. v1→v2 同时改了 6 处（解冻、链式损失、10ep、eval 分辨率、warmup 长度，外加第 5 条的归一化），94% 无法归因于"算法级改进"（链式损失）→ 需要 `MULTISTEP_WEIGHT=0` 对照。
7. 单 seed、50 局，且所有决策（224→112、探针门控、v2 设计）都基于同一 seed=42 的 50 局（测试集反复使用）。47/50 的 95% CI ≈ 84–98%；88% vs 94% 不显著 → 发布前用新 seed（如 0/1/2）重评终版、v1、基线。
8. "5ep 快照 88%"是 10ep cosine 调度的中途快照（LR 未衰减完），**不是**独立 5ep 训练；"cosine 后半段仍有 6% 收益"不成立（在噪声内）。
9. 评测起点/目标取自训练集轨迹（论文协议同此，可比，但 README 需注明）。
10. §5.5 第 2 条推理有误：因果 Transformer 对窗口内每个位置都计损失，位置 0 训练的正是"只有 1 帧历史"的情形，predictor 并非"从未见过短序列"。结论"不是主因"仍成立。

### P3 技术债
11. 每 epoch 覆盖同一个 `weights.pt`，无逐 epoch 权重，画不出"成功率-epoch"曲线。
12. `eval.py` 结果写到 `data/<task>/`（random 策略写到仓库根目录）：重复评测覆盖视频、追加结果文件，至今靠手动改目录名保存。
13. Dashboard：LR 面板画的是 `param_groups[0]`（encoder 组 5e-5，注释误写为 heads 组）；"Train vs Val"图 train/val 的 epoch 轴错开一格。
14. 根目录 `wandb_resume.json` 非 notebook 生成，来源不明。
15. ~~`mods/`、`scripts/`、v2 notebook、本文档均未入 git~~ → 已提交到分支 `handoff-2026-12-15`（2026-12-15）。

### 审计后续发现与处理（2026-12-15 晚）
16. **（已修复，本人引入）v1.5 验证集 loader 按升序切 batch**：每个 val batch 只含 1–2 条 episode 的相邻窗口 → batch 统计量失真。训练 #1 实测 `val/sigreg_loss≈42.5`（train≈0.92）；CPU 复核：升序 batch SIGReg=60.1（2 条 episode）vs 打乱后 1.46（122 条）。已改为固定 seed 打乱一次（`mods/episode_data.py`）。**训练 #1 的 `val/sigreg_loss`、`val/loss` 曲线无效**，`val/pred_loss`（逐样本）与训练本身不受影响。
17. 上游 `eval.py` 的 `RandomPolicy()` 未设 seed：同一组 episode 上 random 基线两次分别为 4% / 8%，须报多次均值。
18. `stable_pretraining` 通过 Lightning entry point 自动注入 14 个回调（PrintProgressBar、HardwareMonitor、HuggingFaceCheckpoint 等）。已核查均为一次性或低频/后台线程，不是主要开销；需要时可用 `spt.set(default_callbacks={...})` 逐个关闭。
19. **（已修，下一轮生效）P3-11/13 与 CPU 瓶颈**：`LossHistory` 原每步对 4 个指标 `.cpu()`（每步强制 GPU 同步）→ 改为每 50 步采样；新增逐 epoch 权重快照 `<CKPT_DIR>/epochs/epNN/`（`policy=<TASK>/lewm-<EXP>/epochs/ep05` 可直接评测）；LR 面板画两个参数组；val 横轴改为"已完成 epoch 数"；dashboard 存 `<CKPT_DIR>/training_dashboard.png`。已用模拟 trainer + 临时目录测试。
20. **（已做）P3-12 统一评测脚本** `scripts/run_eval.py`：每次评测在临时沙箱（软链接 datasets/checkpoints/eval.py/config）里跑，结果整体移到 `data/evals/<policy>-img<size>-seed<k>/`，已存在则拒绝覆盖，成功率追加到 `data/evals/summary.jsonl`（`--summary` 出均值±标准差表）。
21. **无头运行输出副本**：`scripts/run_notebook_headless.py` 现按单元捕获输出（含图、报错），增量写 `data/runs/<EXP>.ipynb`，并存启动时快照 `<EXP>.source.ipynb`；`--from-log` 可从旧日志还原（训练 #1 用此方式，快照已存 `data/runs/v15-ms0.0-ep10.source.ipynb`）。
22. **（2026-12-16 发现）从零 encoder 的 BN 运行统计量滞后**：训练 A（`v15-ms0.5-ep10-scratch`）第 1 epoch 末 val pred1=0.31、SIGReg=50（train 0.022 / 1.28）。CPU 诊断：eval 模式下训练集同样坏（非过拟合）；BN 改用 batch 统计量即正常（0.023 / 1.35）；projector BN 的 running_mean 与真实均值差 ≈0.82 std（B 仅 0.05）→ 从零 encoder 在高 LR 下 pre-BN 特征均值快速漂移，BN 在训练中把它减掉（无感），EMA(momentum 0.1) 跟不上 → **规划（eval 模式）会用错误的统计量**。precise-BN 重校准（`scripts/recalibrate_bn.py`，冻结权重、用训练 episode 重估统计量）后恢复 0.022 / 1.69。处理：A 终版先按原样评测（LR→0 时可能自行追上）；若 eval 模式 val 指标仍异常，则 A、B **同样**重校准后再比，两种数字都报告。

---

## 1. 核心结论：为什么"epoch 数"不能直接对比

| | 步数/epoch | 总步数 |
|---|---|---|
| 论文（附录 E：10 epochs, bs128, 4 帧窗口） | ~13,934 | ~13.9 万步 |
| 上游默认配置（`max_epochs=100`，与论文不符） | ~13,934 | ~139 万步 |
| v2 实际（10 epochs, bs128, 5 帧窗口） | 13,277 | 132,770 步 ≈ **论文同等预算** |

> 〔已核实〕论文 PushT 只训 10 epochs（§0.5 第 3 条）。本节原"约 10% 算力"的结论是拿上游错误的 `max_epochs=100` 当基准得出的，**作废**。

- 口径应写成 **"8GB 笔记本 GPU 上以论文同等 10 epoch 预算、112px、~8–11h 复现 PushT：94%（论文 96.0±2.83%）"**；若用了 in21k 暖启动须注明，并以 v0 从零对照说明其是否必要。
- 必须附"同等步数下 从零训练 vs 预训练编码器"、"链式损失开/关"的消融，才算站得住（见 §6）。
- ~~收益前载 / DeepSeek 背书~~（2026-12-15 删除：无法核实且领域不符；"前期取得大部分精度"应以本项目自己的逐 epoch 评测曲线为证）。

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
  - ⚠️ 审计更正：实际用的是 timm `vit_tiny_patch16_224.augreg_in21k`（HF 上无 google/vit-tiny），其期望输入归一化为 mean=std=0.5，而管线用 ImageNet 统计量——见 §0.5 第 5 条。v2 实际做法是全程解冻 encoder（ENCODER_LR=5e-5），并非"衰减期解冻末 4 层"
- **Stretch：`timm` 的 `vit_small_patch14_dinov2.lvd142m`（384 维）**
  - 特征质量更强（DINOv2 对细粒度定位远好于 ImageNet 监督）
  - 代价：需在 `mods/` 下新建 timm wrapper（pos embedding 插值）+ `EMBED_DIM` 改 384
  - 留作 Plan B（环境已确认：timm 1.0.29 已装，无 dinov2 tiny，只有 small）

### S 级：修复 LR 调度

- 改为 **step 级** warmup 300 步，峰值 LR 提到 **5e-4**（冻结编码器后新 head 可 10× LR）
- cosine 衰减覆盖剩余全部步数
- 冻结 encoder 时 optimizer 只喂 `requires_grad=True` 的参数（省显存 + 防噪声）
- 依据：上游 `LinearWarmupCosineAnnealingLR` 按 epoch 调度，1 epoch 训练时整轮都在 warmup——这是短训练失败的直接机理，无需外部背书

### A 级：吞吐翻倍（3.4 h/epoch → 1-1.5 h/epoch）

| 手段 | 预期 |
|---|---|
| `IMG_SIZE=112`（仅训练端，eval 保持 224） | 64 tokens vs 256 → encoder 快 3-4× |
| `torch.compile(mode="reduce-overhead")` | +10-30% |
| `BATCH_SIZE=128`（112px 下 8GB 放得下，BN 统计更好） | 步数减半 |
| `NUM_WORKERS=8` + prefetch 4 | 喂饱 GPU |

### A 级：数据去冗余（v1.5 候选，收益未验证）

- 假设：pusht 专家数据 233 万帧（18,685 条 episode）高度自相似，存在"隐性重复"；是否真能提效需实验验证
- **不要按步降采样**：会破坏 frameskip=5 的 next-step 语义，eval rollout 会错位
- 正确做法：**按 episode 采样**（整条 episode 保留/丢弃），保留窗口连续性
- 执行顺序：v1 先不动数据（控制变量）；若 v1 结果仍受数据冗余拖累，再跑 v1.5

### B 级 / C 级

- **优化器**：schedule-free AdamW（比 Prodigy 稳，免调 warmup）——可选
- **eval 端**：CEM `num_samples=300` 已是论文默认；可试 `solver=adam` 或 horizon 微调
  （只影响最终成功率数字，不影响训练；若调了必须在 README 声明）
- **tworoom checkpoint 迁移**：特征风格差太远，收益不确定，放最后测

## 3.5 外部背书（2026-12-15 删除）

> 原节以 "DeepSeek-V4.1-Flash（arXiv:2609.19969）" 作为方案背书。审计结论：该 arXiv 号无法核实，且为 LLM 论文、与视觉世界模型领域不符，**不得用于 README**。原文见 `archive/OPTIMIZATION_PLAN.before-audit-2026-12-15.md`。
> 应引用的领域内先例：多步隐空间一致性损失（TD-MPC 系列）、冻结预训练视觉编码器的世界模型（DINO-WM）、PLDM。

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
2. **eval 只有 1 帧历史**。`swm.World` 的 `infos['pixels']` 恒为 `(n_envs, 1, H, W, C)`（实测 step 后仍是 T=1）⇒ `rollout()` 的 H=1，前两步预测只用 1/2 帧历史（〔审计更正〕因果 Transformer 对每个位置都计损失，短历史本就在训练分布内，原"从未见过短序列"的推理不成立）。但喂满 3 帧历史 + 2 个历史动作块的探针成功率仍 3/10 ⇒ **不是主因**。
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
| 〔2026-12-16 补〕训练 #1（无链式损失）同探针 | — | 1.0 / 0.69 vs 2.67 / **12/20 = 60%** | 82.5±4.4%（4 seed） |
| 完整 eval（50 episodes） | 4% | — | **94.0%**（5ep 快照 88.0%） |

〔审计更正〕论文 LeWM PushT 为 **96.0±2.83%**（端到端从零训练，3 训练 seed × 50 条轨迹），原写"~82%"有误；v2 用 **论文同等 10 epoch 预算（112px）+ in21k 暖启动 + 2 步链式损失**达到 94%（单 seed，95% CI ≈ 84–98%），与论文持平。5ep 快照 88.0% vs 终版 94.0% 是同一 cosine 调度的中途/终点对比，差异在噪声内，不构成"后半段收益"的证据。

**v2 修正方案**（多步一致性思路，领域先例见 TD-MPC 系列）：

1. **解冻编码器**：in21k 初始化，encoder 小 LR（~5e-5）+ heads 正常 LR（5e-4），让特征适应 pusht 状态空间；
2. **新增多步预测损失**：训练时用 predictor 自回归 2–3 步并与真实未来隐变量对比（只多 1–2 次 predictor 前向，算力可忽略），直接压制 rollout 噪声——这是本项目对原论文的改进点（论文只有 1 步损失；〔审计〕思路有领域先例，且**单独贡献尚未经 `MULTISTEP_WEIGHT=0` 消融验证**）；
3. **10 epochs @ 112px**，评估保持 112px；
4. **回归测试**：重训后先跑 `probe_cost_ranking` → `probe_cem_offline` → `probe_execution` 三条探针，真实执行成功率 ≥70% 再进完整 eval。

## 6. 发布口径（"不被嘲笑"清单）

- [x] 标题/README 用**可及性/墙钟**表述（8GB 笔记本 GPU、论文同等 10 epoch、112px、~8–11h），**不写**"~10% of paper compute"（已核实论文即 10 epochs，§0.5 第 3 条）
- [x] 结果表述为"持平论文 96.0±2.83%"，不写"超越论文"
- [ ] ~~README 引用收益前载 / DeepSeek 论据~~（已删除，§3.5）
- [x] 附**消融表**（2026-12-17 README：#1 / B / A 均已补齐）：已有 v1 4% vs v2 94%、第 5 epoch 中途快照 88% vs 终版 94%（注明是同一调度的中途快照）；待补 `MULTISTEP_WEIGHT=0` 对照与 v0 从零对照，未补齐则标注缺口
- [x] **多 seed 重评**（2026-12-16，§8.9）：终版 / 快照 / v1 / 基线 / random，seed 42/0/1/2 各 50 局，报均值±标准差
- [x] 附**训练曲线**（WandB `pusht-v2-ep10-bs128-unfrozen-ms-0925-151450`）与 **eval 视频/成功率**（`data/pusht-v2-final/`，94.0%）
- [x] 所有偏离论文的改动显式声明（README "与论文的差异"）：112px 训练+评估、patch16、ImageNet-21k 预训练 encoder（放弃"无预训练表征"设定）、encoder 归一化错配（§0.5 第 5 条）、2 步链式损失、评测起点取自训练集轨迹（论文同协议）
- [x] 给出完整复现命令（notebook 已具备），注明硬件与墙钟时间
- [x] pusht random 基线补跑（D7）：**4.0%（2/50）**，seed 42；多 seed 重评时一并重测

## 7. 落地改动清单（notebook）

> 〔审计〕本节是 **v1** 的历史清单，已被 v2 取代；当前配置以 `reproduce-local-pusht.ipynb` 超参 cell 为准（10ep / 112px 训练+评估 / encoder 解冻 ENCODER_LR=5e-5 / HEAD_LR=5e-4 / WARMUP 1400 / NUM_PREDS=2 / MULTISTEP_WEIGHT=0.5）。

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
| ② 局部化采样（块级打乱） | 打乱"窗口块"顺序、块内顺序读，每个 batch 混合多个 episode | **显著低于全随机读** |
| ③ 像素列 RAM 缓存（〔审计〕不可行） | 10-12GB 是**压缩后**大小；解压后 112px 像素 = 2,336,736×112×112×3 ≈ **88GB**，30GB 内存放不下 | 仅能缓存压缩块、读时解压，收益待 D2 测量 |

做完 ①② 后预期训练提速且对硬盘更友好；具体提速以 D2 实测为准（原"6-8 it/s"为未验证估计）。

### 8.3 预处理数据集设计（待实现）

- 输入 `data/pusht_expert_train.h5`；输出 `data/pusht_expert_train_112.h5`
- pixels 列逐帧 resize 到 112×112，其余列（action/ep_len/ep_offset/episode_idx/proprio/state/step_idx）原样拷贝
- 〔审计〕**存 uint8 原始像素（归一化之前）**：resize 是线性运算，与 ImageNet 归一化可交换，故"先 float resize 再取整存 uint8"与训练端"先归一化再 resize"仅差 uint8 取整误差（≤0.5/255，归一化后 ≤≈0.009）；且保留了日后修复 encoder 归一化 Bug（§0.5 第 5 条）的自由度
- resize 用与训练端完全相同的 torchvision v2 `Resize(112, bilinear, antialias=True)`，在 float 上计算后 round
- 压缩沿用原文件的 hdf5plugin 过滤器；预期 ~10-12GB
- **训练侧改动**：`dataset_file` 指向新文件；保留 Resize transform（112→112 为恒等，D4 验证）
- **eval 不受影响**：eval.py 读的是原始 224px 文件（`datasets/pusht_expert_train.h5`）——原 43GB 文件必须保留
- ⚠️ 预处理只改变输入分辨率供给方式，不改 `IMG_SIZE=112` 的训练语义

### 8.4 episode 级采样（待实现）

- 〔审计〕h5 已有 `ep_offset` / `ep_len` 列（18,685 条 episode），直接用作 episode 边界
- 〔审计〕**不能让一个 batch 只来自一条 episode**：SIGReg（按 batch 估计分布是否为各向同性高斯）与 projector/pred_proj 的 BatchNorm 都假设 batch 近似 iid；整批取自同一 episode 会严重偏置。做法：窗口按块（与 HDF5 chunk 对齐）打乱，块内顺序读，用 shuffle buffer 让每个 batch 混合多个块/episode
- 训练侧：局部化读取 + batch 内多 episode 混合（替代原"episode 顺序打乱 + episode 内顺序读"）
- **顺带修复一个严谨性问题**：train/val 划分改为**按 episode**（现 random_split 按样本划分，同一 episode 会同时出现在 train/val，存在泄漏）——注意这属于数据侧改进，要在 README 声明
- 〔审计〕该泄漏只让 **val loss** 偏乐观；94% 是闭环环境成功率，不受影响。改划分后 val 曲线与 v2 历史曲线不可直接比较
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
→ probe 门控 ✅（85%）→ 完整 eval ✅（94.0%）→ 全项目审计 ✅（2026-12-15，§0.5）
→ 文档更正 ✅ → v2 产物隔离 ✅ → D1 预处理 ✅ → D2 吞吐 ✅ → D3 按 episode 划分 ✅ → D4 等价验证 ✅ → D7 random 基线 ✅
→ notebook 接入 v1.5 管线 ✅（DATA_PIPELINE='v15'；EXP_NAME 自动命名独立 CKPT_DIR；wandb run id 启动前强制校验）
→ 训练 #1 `v15-ms0.0-ep10`（链式损失消融）✅ 2026-12-15 21:50 → 12-16 06:15，wandb `pusht-v15-ms0.0-ep10-bs128-1215-215055`，4.42 it/s（v2 3.3，×1.34）→ 统一验证指标 / 探针 / 4 seed 评测 ✅ **82.5±4.4%**（§8.8）
→ 下一轮（2026-12-16 定）：先 `v15-ms0.5-ep10`（v2 配方 + 新管线：同管线链式损失对照 + 新管线基准），再 v0 从零 `v15-ms0.5-ep10-scratch`；每次启动先核对 wandb run id
→ 多 seed 重评 ✅ 2026-12-16（§8.9）→ 训练 B `v15-ms0.5-ep10` ✅ 92.0±3.7%（§8.10）→ 训练 A v0 从零 ✅ 89.5±3.8%（§8.11） → README + 发布（§6 清单）
```

v1.5 不改主线超参，只优化数据供给；其收益（提速 + 护盘）惠及 v0/v2 及所有后续实验。

## 8.7 v1.5 实测结果（2026-12-15）

原始记录：`data/v15-results/`（d1_preprocess.log / d2_results.jsonl / d2.log / d4_results.json / d7_random.log）。

**D1 预处理**（`scripts/preprocess_112.py`）：2,336,736 帧，6.4 min（~6,150 帧/s，GPU resize），46.30GB → **7.25GB**（`data/pusht_expert_train_112.h5`，Blosc-lz4，chunk 100 帧，存归一化前 uint8）；64 帧随机抽查逐字节一致，其余列逐元素一致。

**D3 划分与采样**（`mods/episode_data.py`）：
- 旧 `random_split`：val 中 **100%** 的 episode 同时出现在 train（泄漏确认）
- `episode_split`：18,685 条 episode 按 9:1 划分，train/val episode 重叠 0；train 1,698,862 / val 189,434 窗口
- `LocalityBatchSampler`：每 epoch 每个训练窗口恰好一次；run_len=1 时与全随机同分布
- 发现：`_load_slice` 每个窗口读连续 25 帧再 `[::5]` 抽 5 帧（读放大 5×），且以 100 帧 chunk 为解压单位——这是原管线 I/O 重的直接原因

**D4 等价验证**（`scripts/verify_pipeline_equiv.py`，512 个窗口）：

| 检查 | 结果 |
|---|---|
| 归一化后像素差 | max **0.008754**（理论上界 0.5/255/0.224 = 0.008754，恰好贴界）/ mean 0.0009 |
| 112 文件上 Resize(112) | 恒等（逐元素相等） |
| action/proprio/state、z-score 统计量 | 逐元素相等 |
| v2 终版模型 emb 相对差 | **0.085%**；1 步损失 0.001839 vs 0.001841，2 步 0.002535 vs 0.002534 |

→ 112 预处理文件与原管线**语义等价** ✅

**采样器对 batch 统计的影响**（同一 v2 模型、12 batch 平均）：

| run_len | episode/batch | SIGReg（batch 级） | projector BN 均值偏离 |
|---|---|---|---|
| 1（全随机） | 127 | **1.41**±0.07 | 0.072 |
| 4 | 37.8 | 3.63±0.36（2.6×） | 0.138 |
| 8 | 21.9 | 5.44±0.59（3.9×） | 0.169 |

→ **局部化采样会改变训练目标**：batch 内相关样本让 SIGReg 把"假非高斯"当成要惩罚的信号，BN 统计也偏移。**训练一律 run_len=1**；局部化采样只保留为工具，不用于训练。

**D2 吞吐**（`scripts/bench_dataloader.py`，8 workers，bs128，150 批，热缓存）：

| 配置 | 数据上限 |
|---|---|
| 原管线：224 文件 + sample 划分 + 随机 | **4.39 it/s** |
| 224 文件 + episode 划分 + run_len 8 | 4.86 it/s（+11%） |
| 112 文件 + sample 划分 + 随机 | 16.84 it/s |
| **112 文件 + episode 划分 + 随机（推荐）** | **19.48 it/s** |
| 112 文件 + episode + run_len 4 / 8 | 20.85 / 21.42 it/s（仅 +7–10%） |
| GPU 计算上限（v2 训练步，bf16，**未** compile，固定 batch） | **4.78 it/s** |

解读：
- 原管线数据上限（4.39）≈ GPU 上限（4.78），两侧同时吃紧；v2 实际 3.3 it/s 还叠加了 worker 解码与主进程的 CPU 争用、Lightning/日志/验证开销
- 换 112 文件后数据侧有 ~4× 余量，训练完全转为 GPU-bound。**预期提速约 1.3–1.5×**（≈3.3 → 4.3–5 it/s，10ep 约 11h → 7.5–8.5h），须在真实训练中确认；原文档"6-8 it/s"不成立
- 112 文件 7.25GB 可被 30GB 内存的页缓存完全容纳（224 文件 46GB 不能）——这是真实收益的一部分；冷缓存首轮会慢一些
- 局部化采样收益仅 7–10%，且扭曲 SIGReg（见上），放弃代价极小

**D7 random 基线**：seed 42、50 局，**4.0%（2/50，成功集 19/28）**，14 s。v1@112 的 4% 与随机无异；1ep 原配方 10% 仅略高于随机。

**notebook 接入（2026-12-15 ✅）**：`reproduce-local-pusht.ipynb` 新增 `DATA_PIPELINE`（'v15' 默认 / 'legacy' 逐位复现 v2 原管线）与 `EXP_NAME`（= `{DATA_PIPELINE}-ms{MULTISTEP_WEIGHT}-ep{MAX_EPOCHS}[-{EXP_TAG}][-smoke]`，改超参即自动换目录）。`CKPT_DIR = checkpoints/<TASK>/lewm-<EXP_NAME>/`；评测 `policy=<TASK>/lewm-<EXP_NAME>`。归一化保持 ImageNet（控制变量）。改前原版：`archive/notebooks/reproduce-local-pusht.before-v15-2026-12-15.ipynb`（代码区的历史输出仍是 v2 那次运行的记录）。

**wandb run id 规则（每次训练启动前强制校验，cell 22）**：

| 目录状态 | 行为 |
|---|---|
| 无 id、无 last.ckpt | 新实验，新建 id `<TASK>-<EXP_NAME>-bs<BS>-<时间戳>` |
| 有 id、有 last.ckpt、id 含 EXP_NAME | 断线续训，复用 id |
| 有 id、无 last.ckpt | **拒绝**（首个断点前中断的半截 run；人工删 id 文件后重跑） |
| 有 last.ckpt、无 id | **拒绝**（来源不明） |
| id 不含 EXP_NAME | **拒绝**（目录被拷贝/改名，防串 run） |

已在临时目录逐一测试 5 种情况，行为符合预期；数据单元（cell 1–13）离线试跑通过（train 1,698,862 / val 189,434，13,272 批/epoch）。

## 8.8 训练 #1 结果：链式损失消融 `v15-ms0.0-ep10`（2026-12-16）

配置：v2 配方（in21k 解冻、两组 LR、step warmup+cosine、112px、bs128、10 epoch），**唯一改动 `MULTISTEP_WEIGHT=0`**（只训 1 步预测；2 步损失仍记录但不回传）；数据走 v1.5 管线（112 预处理文件、按 episode 划分）。wandb `pusht-v15-ms0.0-ep10-bs128-1215-215055`，全程同一 id、无续训。产物 `data/checkpoints/pusht/lewm-v15-ms0.0-ep10/`；带输出 notebook `data/runs/v15-ms0.0-ep10.ipynb`；后续步骤日志 `data/runs/postrun-v15-ms0.0/`。

**训练健康度**：每 epoch 3025 s（v2 ≈4100 s），全程 8.4 h（v2 11.5 h）。train SIGReg 0.92→0.78（无坍缩）；val 1 步 loss 0.0136→0.0048 单调下降，末两 epoch 持平；train≈val，无过拟合。训练内记录的 val SIGReg（42→49）因 §0.5-16 的 loader Bug 无效。

**统一验证指标**（`scripts/val_metrics.py`，112 文件按 episode 划分的验证集，打乱，100 批 × 128）：

| 模型 | 1 步 | 2 步 | 2步/1步 | SIGReg |
|---|---|---|---|---|
| 训练 #1（无链式损失，终版） | 0.00506 | 0.01307 | **2.58** | 1.376 |
| v2 第 5 epoch 快照 | 0.00399 | 0.00832 | 2.08 | 1.444 |
| v2 终版 | 0.00183 | 0.00290 | **1.59** | 1.400 |

v2 两个模型用旧管线按样本划分训练，见过这些验证 episode → 绝对值偏乐观；比值受泄漏影响小，可比。

**探针**：专家排名 1.0/64（100% 优于随机）；离线 CEM 计划代价 0.69 vs 专家 2.67（80% 对优于专家）；真实执行 **12/20 = 60%**（v2 85%，低于 70% 门控——作为消融仍做了完整评测）。

**完整评测**（`scripts/run_eval.py`，每 seed 50 局）：seed 42/0/1/2 = 88/84/80/78% → **82.5±4.4%**。同 seed 42：v2 终版 94%、v2 第 5 epoch 快照 88%。

**解读**：
1. **链式损失有正贡献，但不是 v1→v2 的主因。** 不训 2 步损失仍有 82.5%（v1 只有 12.0%），说明 v1 失败主要来自冻结 encoder / 5 epoch / LR 调度，而非缺少多步训练；§5.5"CEM 利用多步 rollout 噪声"的诊断方向成立（2步/1步误差比 2.58 vs 1.59、执行探针 60% vs 85%），但它解释的是最后约 12.5 个百分点（多 seed 后，§8.9）。
2. 该差值尚不是严格估计：(a) ~~v2 只有 seed 42 一个数~~ 已补：v2 4 seed 95.0±2.0% → 差值 **12.5 pp**（§8.9）；(b) 管线不同（v1.5 按 episode 划分 vs 旧管线按样本划分）→ `v15-ms0.5-ep10` 才是同管线严格对照；(c) 每 seed 50 局，二项标准误 ≈5 pp。
3. 探针门控 70% 偏保守：执行探针 60% 对应完整评测 82.5%。门控可作"软"参考，不宜作为是否评测的硬阈值。
4. 附带修复：`scripts/val_metrics.py` 未设默认 `STABLEWM_HOME`，按策略名加载时误走 HuggingFace（401）；已补 `os.environ.setdefault("STABLEWM_HOME", "data")`，与探针脚本一致。

## 8.9 多 seed 重评（2026-12-16，RUNBOOK 第 6 步）

协议同前（eval_budget 50、goal_offset 25、CEM 300×30，每 seed 50 局）。用 `scripts/run_eval.py` 在 seed 0/1/2（v2 终版另含 42）上重测；**v2 终版 seed 42 重跑得 94%，与历史结果一致 → 给定 seed 评测可复现**，因此历史 seed-42 数字（原生 `eval.py`，同协议）并入下表。std 为样本标准差，仅反映评测 seed 方差（单个训练 seed）。

| 模型 | 评测分辨率 | seed 42 / 0 / 1 / 2 | 均值±std |
|---|---|---|---|
| **v2 终版** | 112 | 94 / 94 / 94 / 98 | **95.0±2.0%** |
| v2 第 5 epoch 快照 | 112 | 88 / 88 / 92 / 84 | 88.0±3.3% |
| 训练 #1 `v15-ms0.0-ep10`（无链式损失） | 112 | 88 / 84 / 80 / 78 | 82.5±4.4% |
| v1（冻结 encoder，5ep） | 112 | 4 / 14 / 8 / 22 | 12.0±7.8% |
| 原配方 1 epoch | 224 | 10 / 10 / 8 / 12 | 10.0±1.6% |
| random | 112 | 8 / 4 / 6 / 2 | 5.0±2.6% |
| 论文 LeWM | 224 | 3 训练 seed × 50 | 96.0±2.83% |

结论：
1. **v2 与论文持平得到加强**：95.0±2.0% vs 96.0±2.83%（注意我们的 std 只含评测 seed，论文含训练 seed）。
2. **链式损失贡献 ≈ 12.5 pp**（95.0 vs 82.5，Welch t≈5.2）；仍混有管线差异，训练 B 给出同管线数字。
3. **更正**：v1 不是"与随机无异"——12.0±7.8% 明显高于 random 5.0±2.6%，只是远不可用；seed 42 的 4% 是低值。
4. random 不可复现（上游未设 seed），4 次均值 5.0%；原配方 1 epoch 10.0% 略高于随机。

结果目录：`data/evals/<policy>-img<size>-seed<k>/`，汇总 `data/evals/summary.jsonl`，日志 `data/runs/step6-reeval/`。

## 8.10 训练 B 结果：v2 配方 + 新管线 `v15-ms0.5-ep10`（2026-12-16）

wandb `pusht-v15-ms0.5-ep10-bs128-1216-105626`，10:56 → 19:15，全程同一 id；每 epoch ≈2990 s（训练 #1 3025 s、v2 ≈4100 s；去掉 LossHistory 每步同步仅快 ~1%，同步不是瓶颈）。val SIGReg 1.72→1.42（loader 修复后正常）。日志 `data/runs/postrun-v15-ms0.5/`。

| 模型（均为 112 评测） | 4 seed 成功率 | 1 步 val | 2 步 val | 2步/1步 | 执行探针 |
|---|---|---|---|---|---|
| v2 终版（旧管线，val 有泄漏） | 95.0±2.0%（94/94/94/98） | 0.00183 | 0.00290 | 1.59 | 17/20 |
| **B：v2 配方 + 新管线** | **92.0±3.7%**（94/96/90/88） | 0.00339 | 0.00782 | 2.31 | 15/20 |
| 训练 #1：B 去掉链式损失 | 82.5±4.4%（88/84/80/78） | 0.00506 | 0.01307 | 2.58 | 12/20 |

其它探针（B）：专家排名 1.1/64；离线 CEM 0.47 vs 专家 1.38（80% 优于专家）。

**逐 epoch 成功率**（`epochs/epNN` 快照，seed 0，各 50 局；ep10 = 终版 seed 0 = 96%，快照与终版一致）：

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 成功率 % | 82 | 68 | 86 | 84 | 86 | 92 | 94 | 94 | 96 | 96 |

结论：
1. **链式损失的同管线贡献 = 9.5 pp**（92.0 vs 82.5，Welch t≈3.3）——取代 §8.8/§8.9 的跨管线估计。
2. **新管线不损害性能**：B 92.0±3.7 vs v2 95.0±2.0，差 3 pp，t≈1.4，不显著；新管线快 ~28% 且无 train/val 泄漏 → 作为后续基准。
3. v2 的 2步/1步比 1.59 明显低于 B 的 2.31，部分可能来自 v2 验证 episode 在训练中出现过（泄漏）。
4. **1 个 epoch 即 82%**（= 训练 #1 十个 epoch 的终点），ep2 的 68% 落在 LR 峰值附近（单点 ±6 pp 噪声）；ep6 起稳定在 92–96%，cosine 后半段仍有收益。

## 8.11 训练 A 结果：v0 从零对照 `v15-ms0.5-ep10-scratch`（2026-12-17）

配置 = 训练 B，唯一改动 encoder 随机初始化（`PRETRAINED_ENCODER=False`；encoder LR 仍为 5e-5）。wandb `pusht-v15-ms0.5-ep10-scratch-bs128-1216-195434`，2026-12-16 19:54 → 12-17 04:09，全程同一 id；每 epoch ≈2960 s。日志 `data/runs/postrun-v15-ms0.5-ep10-scratch/`。

| 模型（112 评测） | 4 seed 成功率 | 1 步 val | 2 步 val | 2步/1步 | 执行探针 |
|---|---|---|---|---|---|
| B：in21k 预训练 | 92.0±3.7%（94/96/90/88） | 0.00339 | 0.00782 | 2.31 | 15/20 |
| **A：从零** | **89.5±3.8%**（92/84/90/92） | 0.00519 | 0.01085 | 2.09 | 16/20 |
| 论文 LeWM（224px，从零） | 96.0±2.83%（3 训练 seed） | — | — | — | — |

A 其它探针：专家排名 1.0/64；离线 CEM 0.60 vs 专家 1.27。

**逐 epoch 成功率**（seed 0，各 50 局；A 的 ep1–3 另给 precise-BN 重校准后的数字，见 §0.5-22）：

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| B（预训练） | 82 | 68 | 86 | 84 | 86 | 92 | 94 | 94 | 96 | 96 |
| A（从零，原样） | 8 | 46 | 56 | 70 | 74 | 90 | 84 | 88 | 90 | 84 |
| A（从零，BN 重校准） | 28 | 58 | 72 | | | | | | | |

结论：
1. **预训练 encoder 对 10 epoch 终点不是必需的**：A 89.5±3.8 vs B 92.0±3.7，差 2.5 pp，Welch t≈0.9，不显著。
2. **预训练的价值在前期**：第 1 epoch 82% vs 28%（重校准后），B 在 ep1 已达 A 在 ep4–5 的水平；短预算（≤5 epoch）下预训练很关键。
3. **复现结论升级**：A 是最接近论文配方的 PushT 模型（从零、10 epoch、bs128），偏差为 112px、2 步链式损失、step 级 warmup+cosine、heads LR 5e-4（上游 5e-5）、v1.5 管线 → **89.5±3.8%，比论文 96.0±2.83 低 ~6.5 pp**。候选原因：112px（论文 224）、单个训练 seed、评测 std 只含评测 seed。注：上游 `config/train/lewm.yaml` 全部参数 LR=5e-5，A 的 encoder LR 与之相同；偏离论文的是 heads LR 5e-4（10×）与 step 级调度。
4. **BN 滞后只影响中途快照**：随 LR 衰减自愈——第 1/2/3 epoch 的 projector 均值偏差 0.82/0.20/0.15 std，终版 eval 模式 val SIGReg 1.41 正常，终版无需重校准。评测中途快照（尤其从零模型）应先重校准。重校准快照：`data/checkpoints/pusht/lewm-v15-ms0.5-ep10-scratch/epochs-bnrecal/ep0{1,2,3}`。
