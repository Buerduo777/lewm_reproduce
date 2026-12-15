"""数据管线吞吐测量脚本（D2，见 OPTIMIZATION_PLAN.md §8.5）。v1 原版存档于 archive/scripts/bench_dataloader.v1.py。

测量两个上限，判断训练瓶颈在数据侧还是计算侧：
  Phase 1 (data): 纯迭代 DataLoader（不跑模型）→ 数据供给 it/s 上限
  Phase 2 (gpu) : 固定一个 batch 循环 v2 训练步（encoder 解冻 + 1 步 + 2 步链式损失 + SIGReg，bf16 autocast）
                  → GPU 计算上限

与 v1 版的差异（审计后对齐 v2）：
  · 窗口 NUM_STEPS=5（3 历史 + 2 目标），与 v2 训练一致
  · 计时排除 worker 启动与前 --warmup 批（v1 版把 worker spawn 计入了耗时）
  · 新增 --split {sample,episode} 与 --run-len/--run-stride（mods/episode_data.py 的局部化采样器）
  · 112px 预处理文件自动识别：图像已是 112 时 Resize(112) 为恒等（D4 验证）

⚠️ 不要与训练同时运行（争抢磁盘 I/O 与 GPU）。页缓存会影响结果：小文件（112px ~5.5GB）可被内存完全缓存，
   大文件（224px 46GB）不能——这正是预处理的真实收益之一，报告时注明"热缓存/冷缓存"。

用法：
  .venv/bin/python scripts/bench_dataloader.py --phase data --dataset data/pusht_expert_train.h5     --img-size 112
  .venv/bin/python scripts/bench_dataloader.py --phase data --dataset data/pusht_expert_train_112.h5 --run-len 8
  .venv/bin/python scripts/bench_dataloader.py --phase gpu  --dataset data/pusht_expert_train_112.h5
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hdf5plugin  # noqa: F401
import torch
import stable_pretraining as spt
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

from jepa import JEPA
from mods.episode_data import build_loaders
from mods.timm_encoder import TimmViTEncoder
from module import ARPredictor, Embedder, MLP, SIGReg
from utils import get_column_normalizer, get_img_preprocessor

# 与 v2 notebook 一致（pusht）
HISTORY, NUM_PREDS, FRAMESKIP, EMBED_DIM = 3, 2, 5, 192
NUM_STEPS = HISTORY + NUM_PREDS
KEYS_LOAD = ["pixels", "action", "proprio", "state"]
KEYS_CACHE = ["action", "proprio", "state"]
ACTION_INPUT_DIM = FRAMESKIP * 2  # pusht action_dim=2


def build_dataset(dataset_path, img_size):
    dataset = HDF5Dataset(
        path=dataset_path, num_steps=NUM_STEPS, frameskip=FRAMESKIP,
        keys_to_load=KEYS_LOAD, keys_to_cache=KEYS_CACHE,
    )
    transforms = [get_img_preprocessor("pixels", "pixels", img_size=img_size)]
    for col in KEYS_CACHE:
        transforms.append(get_column_normalizer(dataset, col, col))
    dataset.transform = spt.data.transforms.Compose(*transforms)
    return dataset


def build_model():
    torch.manual_seed(3072)
    encoder = TimmViTEncoder("vit_tiny_patch16_224.augreg_in21k", img_size=224, pretrained=False)
    return JEPA(
        encoder=encoder,
        projector=MLP(EMBED_DIM, 2048, EMBED_DIM, norm_fn=torch.nn.BatchNorm1d),
        predictor=ARPredictor(num_frames=HISTORY, input_dim=EMBED_DIM, hidden_dim=EMBED_DIM,
                              output_dim=EMBED_DIM, depth=6, heads=16, mlp_dim=2048,
                              dim_head=64, dropout=0.1),
        action_encoder=Embedder(input_dim=ACTION_INPUT_DIM, emb_dim=EMBED_DIM),
        pred_proj=MLP(EMBED_DIM, 2048, EMBED_DIM, norm_fn=torch.nn.BatchNorm1d),
    )


def phase_data(loader, n_batches, warmup):
    it = iter(loader)
    for _ in range(warmup):  # worker 启动 + 预取填充，不计时
        next(it)
    t0 = time.time()
    for _ in range(n_batches):
        next(it)
    dt = time.time() - t0
    it_s = n_batches / dt
    print(f"[data] {n_batches} 批 / {dt:.1f}s → {it_s:6.2f} it/s（{it_s * loader.batch_sampler.batch_size:,.0f} 样本/s）")
    return it_s


def phase_gpu(model, loader, n_steps):
    dev = "cuda"
    model = model.to(dev).train()
    batch = next(iter(loader))
    batch = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    sigreg = SIGReg().to(dev)
    enc = [p for p in model.encoder.parameters()]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 5e-5}, {"params": head, "lr": 5e-4}], weight_decay=1e-3)
    HS = HISTORY

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.encode(dict(batch))
            emb, act = out["emb"], out["act_emb"]
            p1 = model.predict(emb[:, :HS], act[:, :HS])
            l1 = (p1 - emb[:, 1:HS + 1]).pow(2).mean()
            chain = torch.cat([emb[:, 1:HS], p1[:, -1:]], dim=1)
            p2 = model.predict(chain, act[:, 1:HS + 1])
            l2 = (p2[:, -1:] - emb[:, HS + 1:HS + 2]).pow(2).mean()
            loss = l1 + 0.5 * l2 + 0.09 * sigreg(emb.transpose(0, 1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_steps):
        step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    it_s = n_steps / dt
    print(f"[gpu ] {n_steps} 步 / {dt:.2f}s = {dt / n_steps * 1000:6.1f} ms/步 → 计算上限 {it_s:6.2f} it/s（未 compile）")
    return it_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["data", "gpu", "both"], default="both")
    ap.add_argument("--dataset", default="data/pusht_expert_train.h5")
    ap.add_argument("--img-size", type=int, default=112)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--split", choices=["sample", "episode"], default="sample")
    ap.add_argument("--run-len", type=int, default=1)
    ap.add_argument("--run-stride", type=int, default=5)
    ap.add_argument("--n-batches", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=30)
    ap.add_argument("--json-out", default="", help="append a JSON line with the result to this file")
    args = ap.parse_args()

    print(f"配置：dataset={args.dataset} img={args.img_size} bs={args.batch_size} workers={args.num_workers} "
          f"split={args.split} run_len={args.run_len} run_stride={args.run_stride}")
    dataset = build_dataset(args.dataset, args.img_size)
    train_loader, _, info = build_loaders(
        dataset, args.batch_size, args.num_workers, split=args.split,
        run_len=args.run_len, run_stride=args.run_stride,
    )
    print(f"  窗口 {len(dataset):,}；train {info['n_train']:,} / val {info['n_val']:,}；{len(train_loader):,} 批/epoch")

    res = dict(vars(args))
    if args.phase in ("data", "both"):
        res["data_it_s"] = phase_data(train_loader, args.n_batches, args.warmup)
    if args.phase in ("gpu", "both"):
        res["gpu_it_s"] = phase_gpu(build_model(), train_loader, args.n_steps)
    if args.json_out:
        with open(args.json_out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
