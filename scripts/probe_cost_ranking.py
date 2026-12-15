"""Decisive probe: can the trained model rank expert actions below random ones?

For a given (state, goal) pair sampled from the expert dataset:
  - candidate 0 = the expert's actual action sequence (z-scored as in training)
  - candidates 1..N = random N(0,1) sequences (same space CEM samples in)
If cost(expert) is not significantly lower than cost(random), the latent cost
is uninformative -> MPC can only behave randomly -> explains 0-4% success.

Usage:  .venv/bin/python scripts/probe_cost_ranking.py [--img-size 112] [--n-pairs 20] [--n-random 63]
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hdf5plugin  # noqa: F401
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
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--n-random", type=int, default=63)
    ap.add_argument("--policy", type=str, default="pusht/lewm-v2-final")
    ap.add_argument("--ckpt-dir", type=str, default="data/checkpoints/pusht/lewm-v2-final")
    ap.add_argument("--goal-offset", type=int, default=25)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--frameskip", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[probe] device={device}, img_size={args.img_size}")

    # ---- dataset + action stats (same as training) ----
    ds = swm.data.HDF5Dataset(
        "pusht_expert_train",
        keys_to_cache=["action", "proprio", "state"],
        cache_dir="data",
    )
    act_col = ds.get_col_data("action")
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    act_mean = act_col.mean(0)
    act_std = act_col.std(0) + 1e-8
    print(f"[probe] action mean={act_mean}, std={act_std}")

    ep_col = "episode_idx" if "episode_idx" in ds.column_names else "ep_idx"
    ep_ids = ds.get_col_data(ep_col)
    step_ids = ds.get_col_data("step_idx")

    # ---- load model (exact same path as eval.py) ----
    os.environ.setdefault("STABLEWM_HOME", "data")
    try:
        model = swm.wm.utils.load_pretrained(args.policy)
    except Exception as e:
        print(f"[probe] swm load failed ({e}); falling back to raw files")
        import json
        from pathlib import Path

        import jepa as J
        import module as M

        cfg = json.load(open(Path(args.ckpt_dir) / "config.json"))
        model = J.JEPA(
            encoder=M.build_encoder(cfg["model"]),
            predictor=M.build_predictor(cfg["model"]),
            action_encoder=M.build_action_encoder(cfg["model"]),
            projector=M.build_projector(cfg["model"]),
            pred_proj=M.build_pred_proj(cfg["model"]),
        )
        sd = torch.load(Path(args.ckpt_dir) / "weights.pt", map_location="cpu")
        model.load_state_dict(sd)
    model = model.to(device).eval().requires_grad_(False)

    tfm = img_transform(args.img_size)

    # ---- pick evaluation pairs ----
    rng = np.random.default_rng(0)
    fs = args.frameskip
    go = args.goal_offset
    horizon = args.horizon
    n = args.n_random

    ranks = []          # rank of expert cost among all candidates (0 = best)
    expert_costs, random_costs = [], []

    # candidate rows needed: steps [s, s+fs*horizon) = 25 rows, grouped in 5 blocks of 5
    needed = fs * horizon
    valid = []
    # sample candidate start rows from dataset
    all_steps = np.arange(len(ep_ids))
    for _ in range(args.n_pairs * 50):
        i = rng.integers(0, len(ep_ids) - needed - go)
        if ep_ids[i] != ep_ids[i + needed - 1]:
            continue
        if ep_ids[i] != ep_ids[i + needed - 1 + go]:
            continue
        valid.append(i)
        if len(valid) >= args.n_pairs:
            break
    print(f"[probe] {len(valid)} valid pairs collected")

    for i in valid:
        rows = ds.get_row_data([i, i + go])
        # frame at start / goal: (H,W,C) uint8
        px0 = rows["pixels"][0]
        pxg = rows["pixels"][1]
        # get_cost expects solver-expanded layout (B, S, T, C, H, W)
        pixels = torch.stack([tfm(px0)]).reshape(1, 1, 1, 3, args.img_size, args.img_size)
        goal = torch.stack([tfm(pxg)]).reshape(1, 1, 1, 3, args.img_size, args.img_size)

        # expert actions: raw rows i..i+needed-1 -> (5,5,2) -> z-score per 2-dim -> (5,10)
        raw_acts = ds.get_row_data(list(range(i, i + needed)))["action"]  # (25,2)
        raw_blocks = raw_acts.reshape(horizon, fs, 2)
        exp = ((raw_blocks - act_mean) / act_std).reshape(1, horizon, fs * 2)
        exp = torch.from_numpy(exp).float()

        rnd = torch.randn(n, horizon, fs * 2)
        cands = torch.cat([exp, rnd], dim=0).unsqueeze(0)  # (1, S, horizon, 10)

        info = {
            "pixels": pixels,
            "goal": goal,
            "action": torch.zeros(1, 1, 1, 2),  # z-scored space, popped anyway
        }
        with torch.no_grad():
            cost = model.get_cost(
                {k: v.to(device) for k, v in info.items()},
                cands.to(device),
            ).cpu().flatten()
        rank = int((cost[0] > cost).sum().item())  # 0 -> expert is best
        ranks.append(rank)
        expert_costs.append(float(cost[0]))
        random_costs.append(float(cost[1:].mean()))

    ranks = np.array(ranks)
    print(f"\n[probe] expert cost mean={np.mean(expert_costs):.4f}  "
          f"random cost mean={np.mean(random_costs):.4f}")
    print(f"[probe] expert mean rank among {n+1} candidates: {np.mean(ranks)+1:.1f} "
          f"(chance={n/2:.0f})")
    print(f"[probe] expert in top-10: {np.mean(ranks < 10)*100:.0f}% of pairs")
    print(f"[probe] expert strictly better than all random: {np.mean(ranks == 0)*100:.0f}%")
    pct = np.mean(ranks) / n
    print(f"[probe] expert percentile among random: {pct*100:.1f}% "
          f"(<5% = strongly meaningful, ~50% = noise)")


if __name__ == "__main__":
    main()
