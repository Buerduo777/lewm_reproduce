"""在同一个、正确打乱的验证集上计算任意 checkpoint 的验证指标，便于跨实验横向比较。

为什么需要：训练 #1（v15-ms0.0-ep10）的 val/sigreg_loss、val/loss 曲线因验证集 loader 按升序切 batch 而失真
（OPTIMIZATION_PLAN.md §0.5 第 16 条）；旧管线（v2）的验证集又与 train 有 episode 泄漏。
本脚本统一用 v1.5 的按 episode 划分（seed 3072，val 10%）+ 固定 seed 打乱，给出：
  pred_loss（1 步）、pred_loss2（2 步链式）、sigreg_loss、以及 loss = pred1 + w·pred2 + 0.09·sigreg（w 可设）。
注意：v2 终版用旧管线训练，它的训练集包含本验证集的 episode（按窗口划分泄漏），其数值会偏乐观，仅供参考。

用法（训练结束后、GPU 空闲时运行；--device cpu 也可，但慢）：
  .venv/bin/python scripts/val_metrics.py --policy pusht/lewm-v15-ms0.0-ep10 --n-batches 100
  .venv/bin/python scripts/val_metrics.py --policy pusht/lewm-v15-ms0.0-ep10 pusht/lewm-v2-final --n-batches 100
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("STABLEWM_HOME", "data")  # policy names resolve under data/checkpoints/ (same as probes)
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import stable_pretraining as spt
import stable_worldmodel as swm
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

from mods.episode_data import build_loaders
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor

HS = 3


@torch.no_grad()
def evaluate(model, loader, n_batches, device, ms_weight):
    sig = SIGReg().to(device)
    acc = {"pred_loss": [], "pred_loss2": [], "sigreg_loss": []}
    for k, batch in enumerate(loader):
        if k >= n_batches:
            break
        b = {key: v.to(device) for key, v in batch.items() if torch.is_tensor(v)}
        b["action"] = torch.nan_to_num(b["action"], 0.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            out = model.encode(b)
            emb, act = out["emb"].float(), out["act_emb"].float()
            p1 = model.predict(emb[:, :HS], act[:, :HS]).float()
            chain = torch.cat([emb[:, 1:HS], p1[:, -1:]], dim=1)
            p2 = model.predict(chain, act[:, 1:HS + 1]).float()
        acc["pred_loss"].append(float((p1 - emb[:, 1:HS + 1]).pow(2).mean()))
        acc["pred_loss2"].append(float((p2[:, -1:] - emb[:, HS + 1:HS + 2]).pow(2).mean()))
        torch.manual_seed(k)  # 同一 batch 序号用同一组随机投影 → 跨模型可比
        acc["sigreg_loss"].append(float(sig(emb.transpose(0, 1))))
    res = {k: float(np.mean(v)) for k, v in acc.items()}
    res["loss"] = res["pred_loss"] + ms_weight * res["pred_loss2"] + 0.09 * res["sigreg_loss"]
    res["n_batches"] = len(acc["pred_loss"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--dataset", default="data/pusht_expert_train_112.h5")
    ap.add_argument("--n-batches", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--ms-weight", type=float, default=0.5, help="weight of pred_loss2 in the reported total loss")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    ds = HDF5Dataset(path=args.dataset, num_steps=5, frameskip=5,
                     keys_to_load=["pixels", "action", "proprio", "state"],
                     keys_to_cache=["action", "proprio", "state"])
    ds.transform = spt.data.transforms.Compose(
        get_img_preprocessor("pixels", "pixels", 112),
        *[get_column_normalizer(ds, c, c) for c in ["action", "proprio", "state"]])
    _, val_loader, info = build_loaders(ds, args.batch_size, args.num_workers, split="episode", seed=3072)
    print(f"val set: {info['n_val']:,} windows (episode split, shuffled); using {args.n_batches} batches")

    rows = []
    for pol in args.policy:
        model = swm.wm.utils.load_pretrained(pol).to(args.device).eval()
        r = dict(policy=pol, **evaluate(model, val_loader, args.n_batches, args.device, args.ms_weight))
        rows.append(r)
        print(f"{pol:<40} pred1={r['pred_loss']:.5f}  pred2={r['pred_loss2']:.5f}  "
              f"sigreg={r['sigreg_loss']:.3f}  loss={r['loss']:.4f}")
    if args.json_out:
        with open(args.json_out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
