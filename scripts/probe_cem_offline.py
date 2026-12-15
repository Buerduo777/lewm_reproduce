"""Offline CEM probe: does the real CEMSolver find actions near expert cost?

Uses the exact eval pipeline pieces (solver config from config/eval/pusht.yaml)
but drives the solver offline on dataset (state, goal) pairs.

Usage: .venv/bin/python scripts/probe_cem_offline.py --img-size 112 --n-pairs 10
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
    ap.add_argument("--n-pairs", type=int, default=10)
    ap.add_argument("--policy", type=str, default="pusht/lewm-v2-final")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--goal-offset", type=int, default=25)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- dataset & action stats (same as training) ----
    ds = swm.data.HDF5Dataset(
        "pusht_expert_train",
        keys_to_cache=["action", "proprio", "state"],
        cache_dir="data",
    )
    act_col = ds.get_col_data("action")
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    act_mean, act_std = act_col.mean(0), act_col.std(0) + 1e-8

    ep_col = "episode_idx" if "episode_idx" in ds.column_names else "ep_idx"
    ep_ids = ds.get_col_data(ep_col)

    # ---- model + real CEM solver (mirror eval.py) ----
    model = swm.wm.utils.load_pretrained(args.policy)
    model = model.to(device).eval().requires_grad_(False)
    model.interpolate_pos_encoding = True

    config = swm.PlanConfig(
        horizon=args.horizon,
        receding_horizon=args.horizon,
        action_block=args.frameskip,
    )
    solver = swm.solver.CEMSolver(
        model=model,
        num_samples=300,
        var_scale=1.0,
        n_steps=30,
        topk=30,
        device=device,
        seed=1234,
    )
    # replicate solver.configure without a gym env: CEM only needs action_space.shape
    from types import SimpleNamespace

    action_space = SimpleNamespace(shape=(1, 2))
    solver.configure(action_space=action_space, n_envs=1, config=config)

    tfm = img_transform(args.img_size)
    fs, go = args.frameskip, args.goal_offset
    needed = fs * args.horizon
    rng = np.random.default_rng(0)

    valid = []
    for _ in range(args.n_pairs * 100):
        i = int(rng.integers(0, len(ep_ids) - needed - go))
        if ep_ids[i] == ep_ids[i + needed - 1] and ep_ids[i] == ep_ids[i + needed - 1 + go]:
            valid.append(i)
        if len(valid) >= args.n_pairs:
            break

    def expand(info, s):
        # policy layout (B,T,...) -> solver/get_cost layout (B,S,T,...)
        return {k: v.unsqueeze(1).expand(1, s, *v.shape[1:]) for k, v in info.items()}

    expert_costs, cem_costs, cem_first_costs = [], [], []
    for i in valid:
        rows = ds.get_row_data([i, i + go])
        px0 = rows["pixels"][0]
        pxg = rows["pixels"][1]
        pixels = torch.stack([tfm(px0)]).unsqueeze(0)  # (1,1,3,H,W)
        goal = torch.stack([tfm(pxg)]).unsqueeze(0)

        raw_acts = ds.get_row_data(list(range(i, i + needed)))["action"]
        raw_blocks = raw_acts.reshape(args.horizon, fs, 2)
        exp = torch.from_numpy(((raw_blocks - act_mean) / act_std).reshape(1, args.horizon, fs * 2)).float()

        info = {"pixels": pixels, "goal": goal, "action": torch.zeros(1, 1, 2)}
        info = {k: v.to(device) for k, v in info.items()}

        with torch.no_grad():
            cands = torch.cat(
                [exp, torch.randn(63, args.horizon, fs * 2)], dim=0
            ).unsqueeze(0).to(device)
            costs = model.get_cost(expand(info, 64), cands).flatten()
            expert_cost = float(costs[0])

            # --- run the real CEM solver (solver adds S dim itself) ---
            out = solver(info)
            plan = out["actions"].unsqueeze(0).to(device)  # (B=1,S=1,horizon,10)
            plan_cost = model.get_cost(expand(info, 1), plan).item()

            zero_cost = model.get_cost(
                expand(info, 1),
                torch.zeros(1, 1, args.horizon, fs * 2).to(device),
            ).item()

        expert_costs.append(expert_cost)
        cem_costs.append(plan_cost)
        cem_first_costs.append(zero_cost)
        print(f"pair {i:>8}: expert={expert_cost:8.2f}  cem_plan={plan_cost:8.2f}  zero_plan={zero_cost:8.2f}")

    print("\n==== SUMMARY ====")
    print(f"expert cost  mean={np.mean(expert_costs):.2f}")
    print(f"CEM plan cost mean={np.mean(cem_costs):.2f}  (worst={max(cem_costs):.2f})")
    print(f"zero plan cost mean={np.mean(cem_first_costs):.2f}")
    print(f"CEM beats expert: {np.mean(np.array(cem_costs) < np.array(expert_costs))*100:.0f}% of pairs")


if __name__ == "__main__":
    main()
