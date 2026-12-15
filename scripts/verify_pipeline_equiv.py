"""D4：验证 v1.5 数据管线与 v2 原管线"只改供给、不改训练语义"（见 OPTIMIZATION_PLAN.md §8）。

检查项：
  [1] 像素：同一批窗口，A=原 224px 文件 + Resize(112)，B=112px 预处理文件 + Resize(112)
      → 归一化后像素差的 max / mean / p99.9；理论上界 = uint8 取整误差 0.5/255/min(std) ≈ 0.0088
      另测 B 上 Resize(112→112) 是否为恒等。
  [2] 非像素列（action/proprio/state）逐元素相等；z-score 统计量相等。
  [3] 模型层：v2 终版权重（eval 模式）在 A/B 同批数据上的 emb 相对差异、1 步/2 步预测损失。
  [4] 采样器对 batch 统计的影响：同一模型，run_len ∈ {1,4,8} 下 batch 级 SIGReg 统计量与
      projector BN 的 batch 均值/方差偏离，用来决定 run_len 默认值（batch 相关性会改变 SIGReg/BN 的估计）。

用法：.venv/bin/python scripts/verify_pipeline_equiv.py --json-out <path>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hdf5plugin  # noqa: F401
import numpy as np
import torch
import stable_pretraining as spt
import stable_worldmodel as swm
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

from mods.episode_data import LocalityBatchSampler, episode_split
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor

KEYS_LOAD = ["pixels", "action", "proprio", "state"]
KEYS_CACHE = ["action", "proprio", "state"]
HS = 3


def make_ds(path, img_size, with_resize=True):
    ds = HDF5Dataset(path=path, num_steps=5, frameskip=5, keys_to_load=KEYS_LOAD, keys_to_cache=KEYS_CACHE)
    if with_resize:
        tf = [get_img_preprocessor("pixels", "pixels", img_size=img_size)]
    else:
        tf = [spt.data.transforms.ToImage(**spt.data.dataset_stats.ImageNet, source="pixels", target="pixels")]
    norms = [get_column_normalizer(ds, c, c) for c in KEYS_CACHE]
    ds.transform = spt.data.transforms.Compose(*tf, *norms)
    return ds, norms


def collate(ds, idx):
    items = [ds[i] for i in idx]
    return {k: torch.stack([it[k] for it in items]) for k in items[0] if torch.is_tensor(items[0][k])}


@torch.no_grad()
def losses(model, batch, dev):
    b = {k: v.to(dev) for k, v in batch.items()}
    b["action"] = torch.nan_to_num(b["action"], 0.0)
    out = model.encode(b)
    emb, act = out["emb"], out["act_emb"]
    p1 = model.predict(emb[:, :HS], act[:, :HS])
    l1 = (p1 - emb[:, 1:HS + 1]).pow(2).mean()
    chain = torch.cat([emb[:, 1:HS], p1[:, -1:]], dim=1)
    p2 = model.predict(chain, act[:, 1:HS + 1])
    l2 = (p2[:, -1:] - emb[:, HS + 1:HS + 2]).pow(2).mean()
    return emb, float(l1), float(l2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src224", default="data/pusht_expert_train.h5")
    ap.add_argument("--src112", default="data/pusht_expert_train_112.h5")
    ap.add_argument("--policy", default="pusht/lewm-v2-final")
    ap.add_argument("--n", type=int, default=512, help="windows for checks [1]-[3]")
    ap.add_argument("--n-batches", type=int, default=12, help="batches per run_len for check [4]")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    res = {}

    A, normsA = make_ds(args.src224, 112)
    B, normsB = make_ds(args.src112, 112)
    B_nr, _ = make_ds(args.src112, 112, with_resize=False)
    assert len(A) == len(B) and A.clip_indices == B.clip_indices, "window enumeration differs"
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(A), size=args.n, replace=False))

    # [1] pixels
    xa, xb, xbn = collate(A, idx), collate(B, idx), collate(B_nr, idx)
    d = (xa["pixels"] - xb["pixels"]).abs()
    bound = 0.5 / 255 / min(spt.data.dataset_stats.ImageNet["std"])
    res["pixels"] = dict(
        shape=list(xa["pixels"].shape), max=float(d.max()), mean=float(d.mean()),
        p999=float(torch.quantile(d.flatten()[:: max(1, d.numel() // 2_000_000)], 0.999)),
        theoretical_bound=bound, within_bound=bool(d.max() <= bound + 1e-5),
        resize112_is_identity=bool(torch.equal(xb["pixels"], xbn["pixels"])),
    )
    print("[1] pixels", json.dumps(res["pixels"]))

    # [2] non-pixel columns + normalizer stats
    col_eq = {k: bool(torch.equal(xa[k], xb[k])) for k in KEYS_CACHE}
    stat_eq = all(  # WrapTorchTransform 继承 v2.Lambda，ZScoreNormalizer 存在 .lambd
        torch.equal(na.lambd.mean, nb.lambd.mean) and torch.equal(na.lambd.std, nb.lambd.std)
        for na, nb in zip(normsA, normsB)
    )
    res["columns_identical"], res["normalizer_stats_identical"] = col_eq, stat_eq
    print("[2] columns identical", col_eq, "| normalizer stats identical", stat_eq)

    # [3] model level
    model = swm.wm.utils.load_pretrained(args.policy).to(dev).eval().requires_grad_(False)
    ea, l1a, l2a = losses(model, xa, dev)
    eb, l1b, l2b = losses(model, xb, dev)
    rel = float((ea - eb).norm() / ea.norm())
    res["model"] = dict(emb_rel_diff=rel, pred1_A=l1a, pred1_B=l1b, pred2_A=l2a, pred2_B=l2b)
    print("[3] model", json.dumps(res["model"]))

    # [4] sampler effect on batch statistics (train windows, episode split, 112 file)
    tr, _ = episode_split(B, 0.1, 3072)
    sig = SIGReg().to(dev)
    proj_bn = model.projector.net[1]  # BatchNorm1d inside projector MLP
    res["sampler"] = {}
    for rl in (1, 4, 8):
        sampler = LocalityBatchSampler(B, tr, 128, run_len=rl, run_stride=5, seed=7)
        it = iter(sampler)
        sig_vals, mean_dev, var_ratio, n_eps = [], [], [], []
        feats = {}
        h = proj_bn.register_forward_hook(lambda m, i, o: feats.__setitem__("x", i[0].detach()))
        for _ in range(args.n_batches):
            bidx = next(it)
            batch = collate(B, bidx)
            torch.manual_seed(0)  # same random projections for every batch / run_len
            emb, _, _ = losses(model, batch, dev)
            sig_vals.append(float(sig(emb.transpose(0, 1))))
            x = feats["x"]  # (B*T, 2048) pre-BN activations
            mean_dev.append(float(((x.mean(0) - proj_bn.running_mean) / proj_bn.running_var.sqrt()).abs().mean()))
            var_ratio.append(float((x.var(0) / proj_bn.running_var).mean()))
            n_eps.append(len(np.unique(np.asarray(B.clip_indices)[bidx][:, 0])))
        h.remove()
        res["sampler"][rl] = dict(
            sigreg_mean=float(np.mean(sig_vals)), sigreg_std=float(np.std(sig_vals)),
            bn_mean_dev=float(np.mean(mean_dev)), bn_var_ratio=float(np.mean(var_ratio)),
            episodes_per_batch=float(np.mean(n_eps)),
        )
        print(f"[4] run_len={rl}", json.dumps(res["sampler"][rl]))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
