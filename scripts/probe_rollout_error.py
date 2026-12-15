"""Rollout error probe: how does k-step latent prediction error grow?

Along expert trajectories: start from state row i, rollout k blocks of expert
actions (each block = 5 steps), compare final predicted latent vs the true
latent at row i+5k. Reports normalized error per k.

Usage: .venv/bin/python scripts/probe_rollout_error.py --img-size 112 --n-pairs 30
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("STABLEWM_HOME", os.path.join(os.getcwd(), "data"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hdf5plugin  # noqa
import numpy as np
import torch
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm


def img_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=112)
    ap.add_argument("--n-pairs", type=int, default=30)
    ap.add_argument("--policy", type=str, default="pusht/lewm-v2-final")
    ap.add_argument("--max-k", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fs = 5

    ds = swm.data.HDF5Dataset(
        "pusht_expert_train", keys_to_cache=["action", "state"], cache_dir="data"
    )
    act_col = ds.get_col_data("action")
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    act_mean, act_std = act_col.mean(0), act_col.std(0) + 1e-8
    ep_col = "episode_idx" if "episode_idx" in ds.column_names else "ep_idx"
    ep_ids = ds.get_col_data(ep_col)

    model = swm.wm.utils.load_pretrained(args.policy)
    model = model.to(device).eval().requires_grad_(False)
    model.interpolate_pos_encoding = True

    tfm = img_transform(args.img_size)
    rng = np.random.default_rng(0)

    max_k = args.max_k
    errs = {k: [] for k in range(1, max_k + 1)}
    base_dists = []

    n = args.n_pairs
    got = 0
    tries = 0
    while got < n and tries < n * 200:
        tries += 1
        i = int(rng.integers(0, len(ep_ids) - fs * max_k))
        if ep_ids[i] != ep_ids[i + fs * max_k - 1]:
            continue
        got += 1

        rows0 = ds.get_row_data([i])
        px0 = rows0["pixels"][0]
        # true latents at rows i+5k
        goal_rows = ds.get_row_data([i + fs * k for k in range(1, max_k + 1)])

        pixels = torch.stack([tfm(px0)]).unsqueeze(0).unsqueeze(0)  # (1,1,1,3,H,W) for get_cost-style
        pixels4 = pixels[:, :, 0]  # (1,1,3,H,W) for encode
        goal_imgs = torch.stack([tfm(f) for f in goal_rows["pixels"]])  # (k,3,H,W)

        # encode start
        with torch.no_grad():
            info = {"pixels": pixels4.to(device)}
            model.encode(info)
            e0 = info["emb"]  # (1,1,192)

            # encode true future states
            tinfo = {"pixels": goal_imgs.unsqueeze(0).to(device)}  # (1,k,3,H,W)
            model.encode(tinfo)
            etrue = tinfo["emb"]  # (1,k,192)

            # expert action blocks k=1..max_k: rows i..i+5k-1 -> k blocks of 5
            for k in range(1, max_k + 1):
                acts = ds.get_row_data(list(range(i, i + fs * k)))["action"]
                blocks = ((acts.reshape(k, fs, 2) - act_mean) / act_std).reshape(1, k, fs * 2)
                blocks = torch.from_numpy(blocks).float().to(device)

                # rollout: H=1 frame, T=k blocks -> predicts k steps
                rinfo = {"pixels": pixels.to(device), "action": torch.zeros(1, 1, 1, 2).to(device)}
                rinfo["goal"] = pixels.to(device)  # placeholder, unused in criterion
                model.rollout(rinfo, blocks.unsqueeze(0))
                pred = rinfo["predicted_emb"][0, 0]  # (k+1,192)
                err = float(torch.norm(pred[-1] - etrue[0, k - 1]).item())
                true_d = float(torch.norm(etrue[0, k - 1] - e0[0, 0]).item())
                errs[k].append(err / max(true_d, 1e-6))
        base_dists.append(float(torch.norm(etrue[0, -1] - e0[0, 0]).item()))

    print(f"[probe] {got} pairs, avg true distance over {max_k} blocks: {np.mean(base_dists):.2f}")
    for k in range(1, max_k + 1):
        print(f"k={k} blocks ({k*fs} env steps): normalized rollout error = "
              f"{np.mean(errs[k]):.3f}  (median {np.median(errs[k]):.3f})")


if __name__ == "__main__":
    main()
