"""v1.5 数据管线：按 episode 划分 train/val + 局部化 batch 采样（见 OPTIMIZATION_PLAN.md §8.4）。

背景（D3）：
  · `stable_worldmodel` 的 Dataset 以 `clip_indices=[(ep, start), ...]` 枚举窗口，按 (ep, start) 有序；
    每个窗口读连续 `num_steps*frameskip` 帧原始像素再 `[::frameskip]` 抽帧。
  · 旧做法 `torch.utils.data.random_split` 按窗口划分 → 同一 episode 的相邻窗口（只差 1 个原始步）
    同时进入 train/val，val loss 偏乐观（不影响闭环成功率）。
  · 全随机读：每个窗口都要解压 1-2 个 HDF5 chunk（100 帧/块），batch 间几乎无 chunk 复用 → I/O-bound。

本模块：
  · `episode_split`：按 episode 划分，保证同一 episode 的全部窗口只在 train 或 val 一侧。
  · `LocalityBatchSampler`：把窗口组织成"短 run"（同一 episode 内、间隔 run_stride 个原始步的 run_len 个窗口），
    run 全局打乱后拼成 batch。run_len=1 时等价于全随机打乱（基线）。
    ⚠️ run_len>1 会让 batch 内样本相关（同一 episode 的近邻）。SIGReg 与 BatchNorm 都按 batch 估计分布，
       因此 run_len 不能随意加大——D4 用同一模型比较不同 run_len 下的 SIGReg/BN 统计偏移后再定默认值。
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Sampler


def _clip_episodes(dataset) -> tuple[np.ndarray, np.ndarray]:
    """返回每个窗口的 (episode id, 起始步)，顺序与 dataset 索引一致。"""
    ci = np.asarray(dataset.clip_indices, dtype=np.int64)
    return ci[:, 0], ci[:, 1]


def episode_split(dataset, val_frac: float = 0.1, seed: int = 3072) -> tuple[np.ndarray, np.ndarray]:
    """按 episode 划分窗口索引。返回 (train_idx, val_idx)，各自升序。

    划分单位是 episode（而非窗口），val 中的 episode 不会有任何窗口出现在 train 中。
    """
    ep, _ = _clip_episodes(dataset)
    episodes = np.unique(ep)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_frac * len(episodes))))
    val_eps = rng.choice(episodes, size=n_val, replace=False)
    is_val = np.isin(ep, val_eps)
    idx = np.arange(len(ep))
    return idx[~is_val], idx[is_val]


class LocalityBatchSampler(Sampler[list[int]]):
    """局部化 batch 采样器。

    每个 epoch：
      1. 对每个 episode 内的窗口（按起始步排序），按 `start mod run_stride` 分成若干条链，
         每条链步长为 run_stride，切成长度 ≤ run_len 的 run；链的切分相位每个 epoch 随机，
         保证每个窗口每个 epoch 恰好出现一次。
      2. 全部 run 随机打乱，依次拼接成索引流，按 batch_size 切 batch。

    run_len=1 → 完全随机打乱（与 DataLoader(shuffle=True) 同分布）。
    run_len=r, run_stride=s → 一个 run 覆盖 (r-1)*s + span 个原始帧，通常落在 1-2 个 HDF5 chunk 内，
    batch 内有 batch_size/r 个独立 run。
    """

    def __init__(
        self,
        dataset,
        indices: np.ndarray,
        batch_size: int,
        run_len: int = 1,
        run_stride: int = 5,
        drop_last: bool = True,
        seed: int = 3072,
    ) -> None:
        if run_len < 1 or run_stride < 1:
            raise ValueError("run_len and run_stride must be >= 1")
        self.batch_size = batch_size
        self.run_len = run_len
        self.run_stride = run_stride
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        indices = np.sort(np.asarray(indices, dtype=np.int64))
        ep_all, start_all = _clip_episodes(dataset)
        ep, start = ep_all[indices], start_all[indices]
        # 预先分组：(episode, start mod stride) → 该链上按 start 升序的窗口索引
        key = ep * run_stride + (start % run_stride)
        order = np.lexsort((start, key))
        key_sorted = key[order]
        bounds = np.flatnonzero(np.diff(key_sorted)) + 1
        self._chains = np.split(indices[order], bounds)
        self._n = len(indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _runs(self, rng: np.random.Generator) -> list[np.ndarray]:
        if self.run_len == 1:
            return [np.concatenate(self._chains)]  # 单元素 run，交给后面整体打乱
        runs = []
        r = self.run_len
        for chain in self._chains:
            phase = int(rng.integers(0, r)) if len(chain) > r else 0
            cuts = list(range(phase, len(chain), r)) if phase else list(range(r, len(chain), r))
            runs.extend(np.split(chain, cuts) if cuts else [chain])
        return [x for x in runs if len(x)]

    def _stream(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.run_len == 1:
            stream = np.concatenate(self._chains)
            rng.shuffle(stream)
            return stream
        runs = self._runs(rng)
        perm = rng.permutation(len(runs))
        return np.concatenate([runs[i] for i in perm])

    def __iter__(self):
        stream = self._stream()
        self.epoch += 1  # 未显式 set_epoch 时，每次迭代自动换顺序
        bs = self.batch_size
        n_full = len(stream) // bs
        for b in range(n_full):
            yield stream[b * bs:(b + 1) * bs].tolist()
        if not self.drop_last and len(stream) % bs:
            yield stream[n_full * bs:].tolist()

    def __len__(self) -> int:
        return self._n // self.batch_size if self.drop_last else -(-self._n // self.batch_size)


def build_loaders(
    dataset,
    batch_size: int,
    num_workers: int,
    split: str = "episode",
    val_frac: float = 0.1,
    run_len: int = 1,
    run_stride: int = 5,
    seed: int = 3072,
    prefetch_factor: int = 4,
    pin_memory: bool = True,
):
    """构建 (train_loader, val_loader, info)。

    split='episode'：按 episode 划分（推荐）；split='sample'：复现旧的 random_split 按窗口划分（对照用）。
    """
    if split == "episode":
        train_idx, val_idx = episode_split(dataset, val_frac=val_frac, seed=seed)
    elif split == "sample":
        g = torch.Generator().manual_seed(seed)
        n_train = int((1 - val_frac) * len(dataset))
        perm = torch.randperm(len(dataset), generator=g).numpy()
        train_idx, val_idx = np.sort(perm[:n_train]), np.sort(perm[n_train:])
    else:
        raise ValueError(f"unknown split {split!r}")

    kw = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor

    train_sampler = LocalityBatchSampler(
        dataset, train_idx, batch_size, run_len=run_len, run_stride=run_stride, drop_last=True, seed=seed
    )
    train_loader = torch.utils.data.DataLoader(dataset, batch_sampler=train_sampler, **kw)
    # 验证集：用固定 seed 打乱一次（可复现）。不能按 val_idx 的升序直接切 batch——升序即按 episode 连续，
    # 一个 batch 全是同一条 episode 的相邻窗口，SIGReg/BN 这类 batch 统计量会严重失真
    # （2026-12-15 训练 #1 实测：升序时 val/sigreg_loss≈42，而 train≈0.9）。
    # limit_val_batches<1 时取的也是随机子集，而不是前若干条 episode。
    val_order = np.random.default_rng(seed + 1).permutation(val_idx)
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, val_order.tolist()), batch_size=batch_size, shuffle=False, drop_last=False, **kw
    )
    info = dict(split=split, n_train=len(train_idx), n_val=len(val_idx), run_len=run_len, run_stride=run_stride,
                train_idx=train_idx, val_idx=val_idx)
    return train_loader, val_loader, info
