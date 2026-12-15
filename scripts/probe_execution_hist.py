"""History-length probe: does feeding 3 history frames (training distribution)
fix real-world CEM plan success?

Same as probe_execution.py but info['pixels'] contains 3 frames (rows
i-2fs, i-fs, i) so rollout's H=3 and every predictor call sees a full
3-frame history (in-distribution).

Usage: .venv/bin/python scripts/probe_execution_hist.py --img-size 112 --n-pairs 10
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
import stable_worldmodel.envs  # noqa


def img_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def run_plan(env, state, goal_state, actions):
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

    env = gym.make("swm/PushT-v1")

    valid = []
    for _ in range(args.n_pairs * 100):
        i = int(rng.integers(0, len(ep_ids) - needed - go))
        if ep_ids[i] == ep_ids[i + needed - 1] and ep_ids[i] == ep_ids[i + needed - 1 + go]:
            valid.append(i)
        if len(valid) >= args.n_pairs:
            break

    expert_ok = cem_ok = 0
    for i in valid:
        init_row = ds.get_row_data([i])
        goal_row = ds.get_row_data([i + go])
        state0 = init_row["state"][0]
        goal_state = goal_row["state"][0]

        raw_acts = ds.get_row_data(list(range(i, i + needed)))["action"]

        # 3 history frames: rows i-2fs, i-fs, i
        hist_rows = ds.get_row_data([i - 2 * fs, i - fs, i])
        pixels = torch.stack([tfm(f) for f in hist_rows["pixels"]]).unsqueeze(0)  # (1,3,3,H,W)
        pxg = goal_row["pixels"][0]
        goal = torch.stack([tfm(pxg)]).unsqueeze(0)  # (1,1,3,H,W)

        # prefix: 2 history action blocks (z-scored) from rows i-2fs..i-1
        hist_acts = ds.get_row_data(list(range(i - 2 * fs, i)))["action"]
        prefix = ((hist_acts.reshape(2, fs, 2) - act_mean) / act_std).reshape(1, 1, 2, fs * 2)
        prefix = torch.from_numpy(prefix).float().to(device)

        # wrap model so get_cost prepends the fixed history blocks to candidates
        class PrefixModel:
            def __init__(self, model, prefix):
                self.model = model
                self.prefix = prefix

            def parameters(self):
                return self.model.parameters()

            def get_cost(self, info, cands):
                pref = self.prefix.expand(cands.shape[0], cands.shape[1], -1, -1)
                full = torch.cat([pref, cands], dim=2)  # (B,S,7,10): [h0,h1,b0..b4]
                return self.model.get_cost(info, full)

        pmodel = PrefixModel(model, prefix)

        # solver on PrefixModel: candidates are the 5 free blocks
        psolver = swm.solver.CEMSolver(
            model=pmodel,
            num_samples=300,
            var_scale=args.var_scale,
            n_steps=args.n_steps,
            topk=args.topk,
            device=device,
            seed=1234,
        )
        from types import SimpleNamespace
        psolver.configure(action_space=SimpleNamespace(shape=(1, 2)), n_envs=1, config=config)

        info = {
            "pixels": pixels.to(device),
            "goal": goal.to(device),
            "action": torch.zeros(1, 3, 2).to(device),
        }
        with torch.no_grad():
            out = psolver(info)
        plan_z = out["actions"][0].cpu().numpy()
        plan_raw = (plan_z.reshape(go // fs, fs, 2) * act_std + act_mean).reshape(-1, 2)

        e_ok, e_dist = run_plan(env, state0, goal_state, raw_acts)
        c_ok, c_dist = run_plan(env, state0, goal_state, plan_raw)
        expert_ok += e_ok
        cem_ok += c_ok
        print(f"pair {i:>8}: expert ok={e_ok} (d={e_dist:6.1f}) | cem ok={c_ok} (d={c_dist:6.1f})")

    print("\n==== SUMMARY ====")
    print(f"expert success: {expert_ok}/{len(valid)} = {expert_ok/len(valid)*100:.0f}%")
    print(f"CEM success:    {cem_ok}/{len(valid)} = {cem_ok/len(valid)*100:.0f}%")


if __name__ == "__main__":
    main()
