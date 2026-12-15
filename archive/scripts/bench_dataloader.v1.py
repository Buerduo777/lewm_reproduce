"""数据管线吞吐测量脚本（v1.5 前置工具，见 OPTIMIZATION_PLAN.md §8.5）。

测量两个上限，判断训练瓶颈在数据侧还是计算侧：
  Phase 1 (data): 纯迭代 DataLoader（不跑模型）→ 数据供给 it/s 上限
  Phase 2 (gpu) : 固定一个 batch 循环前向+反向 → GPU 计算每步耗时

⚠️ 在训练结束后运行，避免与训练争抢磁盘 I/O。

用法：
  .venv/bin/python scripts/bench_dataloader.py --phase data --dataset data/pusht_expert_train.h5
  .venv/bin/python scripts/bench_dataloader.py --phase gpu   --dataset data/pusht_expert_train.h5
  .venv/bin/python scripts/bench_dataloader.py --phase both  --dataset data/pusht_expert_train.h5
  # 预处理完成后可对比新文件：
  .venv/bin/python scripts/bench_dataloader.py --phase data --dataset data/pusht_expert_train_112.h5

解读：
  数据上限 ≈ 当前训练 it/s → I/O-bound，做 112px 预处理 + episode 级采样
  计算上限 ≈ 数据上限 → 已平衡
  计算上限 ≪ 数据上限 → GPU-bound，可把计算量加回（解冻 encoder / 升分辨率 / v2）
"""

import argparse
import sys
import time
from pathlib import Path

# 把仓库根目录加入 sys.path，保证无论从哪里运行都能 import 根目录模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hdf5plugin  # noqa: F401  (HDF5 压缩插件，读取必须)
import torch
import stable_pretraining as spt
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

from jepa import JEPA
from mods.timm_encoder import TimmViTEncoder
from module import ARPredictor, Embedder, MLP, SIGReg
from utils import get_column_normalizer, get_img_preprocessor

# 与 notebook 保持一致（pusht）
NUM_STEPS, FRAMESKIP, EMBED_DIM = 4, 5, 192
KEYS_LOAD = ['pixels', 'action', 'proprio', 'state']
KEYS_CACHE = ['action', 'proprio', 'state']
ACTION_INPUT_DIM = FRAMESKIP * 2  # pusht action_dim=2


def build_loader(dataset_path, img_size, batch_size, num_workers):
    dataset = HDF5Dataset(
        path=dataset_path, num_steps=NUM_STEPS, frameskip=FRAMESKIP,
        keys_to_load=KEYS_LOAD, keys_to_cache=KEYS_CACHE,
    )
    transforms = [get_img_preprocessor('pixels', 'pixels', img_size=img_size)]
    for col in KEYS_CACHE:
        transforms.append(get_column_normalizer(dataset, col, col))
    dataset.transform = spt.data.transforms.Compose(*transforms)

    g = torch.Generator().manual_seed(3072)
    train_size = int(0.9 * len(dataset))
    train_set, _ = torch.utils.data.random_split(
        dataset, [train_size, len(dataset) - train_size], generator=g)

    return torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, num_workers=num_workers,
        persistent_workers=(num_workers > 0), pin_memory=True,
        prefetch_factor=4, shuffle=True, drop_last=True, generator=g)


def build_model():
    torch.manual_seed(3072)
    encoder = TimmViTEncoder(
        'vit_tiny_patch16_224.augreg_in21k', img_size=224, pretrained=True)
    for p in encoder.parameters():
        p.requires_grad = False  # 与 v1 一致：冻结 encoder
    return JEPA(
        encoder=encoder,
        projector=MLP(EMBED_DIM, 2048, EMBED_DIM, norm_fn=torch.nn.BatchNorm1d),
        predictor=ARPredictor(num_frames=3, input_dim=EMBED_DIM,
                              hidden_dim=EMBED_DIM, output_dim=EMBED_DIM,
                              depth=6, heads=16, mlp_dim=2048, dim_head=64,
                              dropout=0.1),
        action_encoder=Embedder(input_dim=ACTION_INPUT_DIM, emb_dim=EMBED_DIM),
        pred_proj=MLP(EMBED_DIM, 2048, EMBED_DIM, norm_fn=torch.nn.BatchNorm1d),
    )


def phase_data(loader, n_batches):
    print(f'[Phase 1] 纯数据供给：迭代 {n_batches} 批（不跑模型）...')
    t0 = time.time()
    for i, _ in enumerate(loader):
        if i + 1 >= n_batches:
            break
    dt = time.time() - t0
    it_s = n_batches / dt
    print(f'  数据上限：{it_s:6.2f} it/s  （bs={loader.batch_size}，'
          f'{it_s * loader.batch_size:,.0f} 样本/s）')


def phase_gpu(model, loader, n_steps):
    dev = 'cuda'
    model = model.to(dev).train()
    batch = next(iter(loader))
    batch = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    sigreg = SIGReg().to(dev)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=5e-4)

    def step():
        opt.zero_grad(set_to_none=True)
        out = model.encode(batch)
        emb, act = out['emb'], out['act_emb']
        pred = model.predict(emb[:, :3], act[:, :3])
        loss = (pred - emb[:, 1:]).pow(2).mean() + 0.09 * sigreg(emb.transpose(0, 1))
        loss.backward()
        opt.step()

    for _ in range(5):  # warmup（compile/cudnn 预热不计入）
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_steps):
        step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f'[Phase 2] 纯 GPU 计算：{n_steps} 步 / {dt:.2f}s'
          f' = {dt / n_steps * 1000:6.1f} ms/步  → 计算上限 {n_steps / dt:6.2f} it/s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['data', 'gpu', 'both'], default='both')
    ap.add_argument('--dataset', default='data/pusht_expert_train.h5')
    ap.add_argument('--img-size', type=int, default=112)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--n-batches', type=int, default=200)
    ap.add_argument('--n-steps', type=int, default=30)
    args = ap.parse_args()

    print(f'配置：dataset={args.dataset}  img={args.img_size}  '
          f'bs={args.batch_size}  workers={args.num_workers}')
    loader = build_loader(args.dataset, args.img_size, args.batch_size, args.num_workers)

    if args.phase in ('data', 'both'):
        phase_data(loader, args.n_batches)
    if args.phase in ('gpu', 'both'):
        model = build_model()
        phase_gpu(model, loader, args.n_steps)

    print('\n解读：数据上限 ≈ 训练 it/s → I/O-bound（做预处理/采样）；'
          '计算上限 ≈ 数据上限 → 已平衡；计算上限远低于数据上限 → GPU-bound')


if __name__ == '__main__':
    main()
