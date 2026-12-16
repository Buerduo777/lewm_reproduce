# 手动运行手册（2026-12-15 起）

> 所有命令都在仓库根目录执行。**同一时间只跑一个 GPU 任务**（训练、评测、探针、val_metrics 都用 GPU）。
> 背景与结论见 `接手文件-2026-12-15.md`；详细记录见 `OPTIMIZATION_PLAN.md`。

```bash
cd /home/bob/Workspace/lewm_reproduce
source .venv/bin/activate
export STABLEWM_HOME=$PWD/data
```

---

## 第 1 步：确认训练 #1 已结束

训练 #1 = `v15-ms0.0-ep10`（链式损失消融），2026-12-15 21:50 启动，预计 2026-12-16 ~06:00 结束。

```bash
pgrep -af run_notebook_headless || echo "训练进程已退出"
grep -E "ALL CELLS DONE|FAILED" data/runs/v15-ms0.0-ep10.log          # 应看到 ALL CELLS DONE
grep -E "\[Epoch [0-9]+/10\] done" data/runs/v15-ms0.0-ep10.log | cut -c1-120   # 应有 10 行
ls data/checkpoints/pusht/lewm-v15-ms0.0-ep10/                          # weights.pt config.json last.ckpt wandb_run_id.txt training_dashboard.png
nvidia-smi --query-compute-apps=pid,used_memory --format=csv            # 应为空
```

若看到 `FAILED`：用同一条启动命令重跑即可断点续训（见第 7 步"续训"），run id 会自动复用。

## 第 2 步：还原带输出的 notebook 副本（训练 #1 专用）

训练 #1 启动时还没有"按单元捕获输出"的功能，用日志还原：

```bash
python scripts/run_notebook_headless.py --from-log data/runs/v15-ms0.0-ep10.log \
    --notebook data/runs/v15-ms0.0-ep10.source.ipynb \
    --image data/checkpoints/pusht/lewm-v15-ms0.0-ep10/training_dashboard.png \
    --out data/runs/v15-ms0.0-ep10.ipynb
```

用 VS Code 打开 `data/runs/v15-ms0.0-ep10.ipynb` 即可查看各单元输出与 dashboard 图。
⚠️ 训练 #1 的 `val/sigreg_loss`、`val/loss` 曲线无效（验证集 loader Bug，已修复）；`val/pred_loss` 有效。

## 第 3 步：在统一验证集上重算验证指标（约 2–3 分钟）

```bash
python scripts/val_metrics.py --n-batches 100 --json-out data/evals/val_metrics.jsonl \
    --policy pusht/lewm-v15-ms0.0-ep10 pusht/lewm-v2-final pusht/lewm-ep4-probe
```

预期：`sigreg` 在 1.4 左右（若训练 #1 的 sigreg 也 ≈1.4，说明它的训练是正常的，只是验证曲线显示错了）。
v2 终版的 val 数值偏乐观（旧管线 train/val 有 episode 泄漏），只作参考。

## 第 4 步：探针（约 5–10 分钟）

```bash
python scripts/probe_cost_ranking.py --img-size 112 --policy pusht/lewm-v15-ms0.0-ep10 --n-pairs 20
python scripts/probe_cem_offline.py  --img-size 112 --policy pusht/lewm-v15-ms0.0-ep10 --n-pairs 10
python scripts/probe_execution.py    --img-size 112 --policy pusht/lewm-v15-ms0.0-ep10 --n-pairs 20
```

对照 v2（`OPTIMIZATION_PLAN.md` §5.5 表）：专家排名 1.0/64、离线 CEM 0.52 vs 1.57、真实执行 17/20。
这是消融实验——**无论探针结果如何都继续做第 5 步完整评测**（我们需要它的成功率数字）。

## 第 5 步：完整评测（每个 seed 约 2.5 分钟）

```bash
python scripts/run_eval.py --policy pusht/lewm-v15-ms0.0-ep10 --img-size 112 --seeds 42 0 1 2
python scripts/run_eval.py --summary
```

结果目录：`data/evals/pusht__lewm-v15-ms0.0-ep10-img112-seed<k>/`（视频 + 结果 + hydra 日志）。目录已存在会拒绝运行（不覆盖）。

## 第 6 步：多 seed 重评已有模型（一次性，约 40–50 分钟；可放在两轮训练之间）

```bash
python scripts/run_eval.py --policy pusht/lewm-v2-final        --img-size 112 --seeds 42 0 1 2   # 42 用于核对历史 94%
python scripts/run_eval.py --policy pusht/lewm-ep4-probe       --img-size 112 --seeds 0 1 2
python scripts/run_eval.py --policy pusht/lewm-v1-frozen5ep    --img-size 112 --seeds 0 1 2
python scripts/run_eval.py --policy pusht/lewm-ep1-bs64-224-backup --img-size 224 --seeds 0 1 2  # 原配方 1ep（patch14，224 评测）
python scripts/run_eval.py --policy random --seeds 0 1 2                                          # 随机策略不可复现，只看均值
python scripts/run_eval.py --summary
```

`v2-final seed 42` 若与历史 94.0% 不同，说明 CEM 规划本身有不可复现的随机性——请把两次数字都记下来告诉我。

## 第 7 步：启动下一轮训练（先 B 后 A，2026-12-16 定）

**B. v2 配方 + 新管线（下一轮）**：`v15-ms0.5-ep10`，与 v2 设置完全相同、只换 v1.5 管线 →
(1) 与训练 #1 构成同管线对照（只差链式损失），给出链式损失的干净贡献；
(2) 检验新管线能否复现 94%——它是之后所有实验（含 A）的对比基准；
(3) 附带 v2 配方的逐 epoch 成功率曲线。

```bash
test ! -e data/checkpoints/pusht/lewm-v15-ms0.5-ep10 && echo "OK：目录不存在，将新建 run id"
nohup setsid python scripts/run_notebook_headless.py \
    > data/runs/v15-ms0.5-ep10.log 2>&1 < /dev/null &
```

**A. v0 从零对照（B 之后）**：`v15-ms0.5-ep10-scratch`，encoder 随机初始化，其它同 B → 回答"ImageNet-21k 预训练是否必要"（论文为从零训练）

```bash
test ! -e data/checkpoints/pusht/lewm-v15-ms0.5-ep10-scratch && echo "OK：目录不存在，将新建 run id"
nohup setsid python scripts/run_notebook_headless.py --set PRETRAINED_ENCODER=False \
    > data/runs/v15-ms0.5-ep10-scratch.log 2>&1 < /dev/null &
```

### 启动后 5 分钟内的检查清单（每次训练都做）

```bash
EXP=v15-ms0.5-ep10                               # 方案 A 改成 v15-ms0.5-ep10-scratch
LOG=data/runs/$EXP.log
grep -E "^\[wandb\]|实验名|encoder 初始化|FAILED|Traceback|RuntimeError" $LOG
cat data/checkpoints/pusht/lewm-$EXP/wandb_run_id.txt
tr '\r' '\n' < $LOG | grep -E "^Epoch 0:" | tail -1 | cut -c1-110
```

逐项核对：
1. `[wandb] 新实验：新建 run id = pusht-<实验名>-bs128-<时间>`，且 id 里的实验名与 `实验名：` 一行一致；
2. `[wandb] project=lewm id=... CKPT_DIR=...` 中的目录是本实验目录（不是 `lewm-v2-final`）；
3. `encoder 初始化：` 一行——方案 B 应为 `ImageNet-21k 预训练`，方案 A 应为 `随机初始化（v0 从零对照）`；
4. 吞吐：训练 #1 为 4.42 it/s；本轮 `LossHistory` 不再每步同步，预期持平或更快（请记下数字）；
5. 第 1 个 epoch 结束后（约 50 分钟）：`val/sigreg_loss` 应在 1–2 左右（训练 #1 是 42，已修复），
   并出现 `<CKPT_DIR>/epochs/ep01/`。

带输出的 notebook 副本会自动生成在 `data/runs/<实验名>.ipynb`（每个单元结束后更新）。

### 续训（掉电/中断后）

用**完全相同的命令**重跑（同样的 `--set`）。训练单元会检测到 `last.ckpt` + `wandb_run_id.txt`，日志出现
`[wandb] 断线续训：复用 run id = ...` 即正确。

### 训练单元拒绝启动时

| 报错 | 含义 | 处理 |
|---|---|---|
| `有 run id ... 但无 last.ckpt` | 上次在第一个断点（半个 epoch）前就中断 | 确认后删除该目录下 `wandb_run_id.txt`，wandb 网页上那条半截 run 可删，再重跑 |
| `有 last.ckpt 但无 run id` | 断点来源不明 | 不要自动处理，先告诉我 |
| `run id ... 不属于实验 ...` | 目录被拷贝/改名 | 检查是否用错了目录或 `--set` 参数 |

## 第 8 步：新一轮训练结束后

重复第 3–5 步（把 policy 换成新实验名），另外做**逐 epoch 成功率曲线**（本轮起才有逐 epoch 快照）：

```bash
EXP=pusht/lewm-v15-ms0.5-ep10-scratch     # 或 pusht/lewm-v15-ms0.5-ep10
for e in 01 02 03 04 05 06 07 08 09 10; do
  python scripts/run_eval.py --policy $EXP/epochs/ep$e --img-size 112 --seeds 0
done
python scripts/run_eval.py --summary
```

## 第 9 步：把结果给我

把以下输出贴给我（或告诉我"跑完了"，我直接读文件），我来更新文档、对比表并决定下一步：

```bash
python scripts/run_eval.py --summary
cat data/evals/val_metrics.jsonl
grep -E "\[Epoch [0-9]+/10\] done" data/runs/*.log | cut -c1-140
```

---

## 附：常用查看命令

```bash
tr '\r' '\n' < data/runs/<实验名>.log | grep -E "^Epoch" | tail -1   # 当前进度
grep -E "\[Epoch [0-9]+/10\] done" data/runs/<实验名>.log            # 每个 epoch 汇总
nvidia-smi                                                           # GPU 占用
pgrep -af run_notebook_headless                                      # 训练进程
```

- 训练期间不要在 VS Code 的 Jupyter kernel 里运行单元（抢 GPU）；需要停止训练时：`pkill -f run_notebook_headless`（之后可按"续训"恢复）。
- wandb 无网络时：启动前 `export WANDB_MODE=offline`，之后 `wandb sync wandb/run-*` 补传。
