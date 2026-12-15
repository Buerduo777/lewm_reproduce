"""Execution probe: do CEM plans actually work in the REAL PushT physics?

For each (init_state, goal_state) pair from the dataset:
  1. execute the EXPERT action sequence (25 raw steps) -> should succeed
  2. re-set state, execute the CEM plan (inverse z-scored) -> does it succeed?

If expert succeeds but CEM plans fail despite lower MODEL cost, CEM is
exploiting model errors (adversarial plans) -> model too weak.
If both succeed, the failure lives in the eval integration.

Usage: .venv/bin/python scripts/probe_execution.py --img-size 112 --n-pairs 10
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("STABLEWM_HOME", os.path.join(os.getcwd(), "data"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import hdf5plugin  # noqa
import numpy as np
import torch
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm
import stable_worldmodel.envs  # noqa: register swm/PushT-v1


def img_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def make_env():
    env = gym.make("swm/PushT-v1")
    return env


def run_plan(env, state, goal_state, actions):
    """Set state, run `actions` (N,2) raw actions, return success / final distance."""
    env.reset()
    env.unwrapped._set_state(np.asarray(state))
    env.unwrapped._set_goal_state(np.asarray(goal_state))
    success, dist = False, float("inf")
    for a in actions:
        obs, _, terminated, _, info = env.step(a)
        success = bool(terminated)
        if terminated:
            break
    cur = obs["state"] if isinstance(obs, dict) else obs
    g = np.asarray(goal_state)
    dist = float(np.linalg.norm(g[:4] - cur[:4]))
    return success, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=112)
    ap.add_argument("--n-pairs", type=int, default=10)
    ap.add_argument("--policy", type=str, default="pusht/lewm-v2-final")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--goal-offset", type=int, default=25)
    ap.add_argument("--var-scale", type=float, default=1.0)
    ap.add_argument("--n-steps", type=int, default=30)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--clip", type=float, default=0.0, help="clip |z-scored actions| to this value (0=off)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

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
        var_scale=args.var_scale,
        n_steps=args.n_steps,
        topk=args.topk,
        device=device,
        seed=1234,
    )
    from types import SimpleNamespace
    solver.configure(action_space=SimpleNamespace(shape=(1, 2)), n_envs=1, config=config)

    tfm = img_transform(args.img_size)
    fs, go = args.frameskip, args.goal_offset
    needed = fs * args.horizon
    rng = np.random.default_rng(0)

    env = make_env()

    valid = []
    for _ in range(args.n_pairs * 100):
        i = int(rng.integers(0, len(ep_ids) - needed - go))
        if ep_ids[i] == ep_ids[i + needed - 1] and ep_ids[i] == ep_ids[i + needed - 1 + go]:
            valid.append(i)
        if len(valid) >= args.n_pairs:
            break

    expert_ok = cem_ok = 0
    rows = []
    for i in valid:
        init_row = ds.get_row_data([i])
        goal_row = ds.get_row_data([i + go])
        state0 = init_row["state"][0]
        goal_state = goal_row["state"][0]

        # expert plan: raw actions rows i..i+24
        raw_acts = ds.get_row_data(list(range(i, i + needed)))["action"]

        # CEM plan in z-scored space -> raw
        px0 = init_row["pixels"][0]
        pxg = goal_row["pixels"][0]
        pixels = torch.stack([tfm(px0)]).unsqueeze(0)
        goal = torch.stack([tfm(pxg)]).unsqueeze(0)
        info = {
            "pixels": pixels.to(device),
            "goal": goal.to(device),
            "action": torch.zeros(1, 1, 2).to(device),
        }
        with torch.no_grad():
            out = solver(info)
        plan_z = out["actions"][0].cpu().numpy()          # (5,10) z-scored
        if args.clip > 0:
            plan_z = np.clip(plan_z, -args.clip, args.clip)
        plan_raw = (plan_z.reshape(go // fs, fs, 2) * act_std + act_mean).reshape(-1, 2)

        e_ok, e_dist = run_plan(env, state0, goal_state, raw_acts)
        c_ok, c_dist = run_plan(env, state0, goal_state, plan_raw)
        expert_ok += e_ok
        cem_ok += c_ok
        rows.append((i, e_ok, e_dist, c_ok, c_dist))
        print(f"pair {i:>8}: expert ok={e_ok} (d={e_dist:6.1f}) | cem ok={c_ok} (d={c_dist:6.1f})")

    print("\n==== SUMMARY ====")
    print(f"expert success: {expert_ok}/{len(valid)} = {expert_ok/len(valid)*100:.0f}%")
    print(f"CEM success:    {cem_ok}/{len(valid)} = {cem_ok/len(valid)*100:.0f}%")


if __name__ == "__main__":
    main()
