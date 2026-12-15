"""统一评测入口：每次评测独立目录、不覆盖、可多 seed，并汇总成表（审计 P3-12）。

上游 eval.py 的问题：结果写到 $STABLEWM_HOME/<policy 的父目录>/（同任务的视频互相覆盖、结果文件追加），
random 策略更是写到 eval.py 所在的仓库根目录。本脚本不改 eval.py，而是为每次评测搭一个临时"沙箱"：
  <tmp>/home/datasets    -> data/datasets      （软链接）
  <tmp>/home/checkpoints -> data/checkpoints   （软链接）
  <tmp>/eval.py -> 仓库 eval.py，<tmp>/config -> 仓库 config（软链接；random 策略的输出因此落在沙箱）
以 STABLEWM_HOME=<tmp>/home、cwd=<tmp> 运行；结束后把视频、结果文件、hydra 日志整体移到
  data/evals/<policy 去斜杠>-img<size>-seed<seed>/
目标目录已存在则拒绝运行（不覆盖），并把成功率追加到 data/evals/summary.jsonl。

⚠️ 模型评测要用 GPU（CEM 规划），不要与训练同时跑。

用法：
  .venv/bin/python scripts/run_eval.py --policy pusht/lewm-v2-final --img-size 112 --seeds 0 1 2
  .venv/bin/python scripts/run_eval.py --policy random --seeds 42
  .venv/bin/python scripts/run_eval.py --summary            # 只打印汇总表
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EVALS = DATA / "evals"
SUMMARY = EVALS / "summary.jsonl"


def parse_results(path: Path) -> dict:
    text = path.read_text()
    blocks = text.split("==== RESULTS ====")
    if len(blocks) < 2:
        raise RuntimeError(f"no RESULTS block in {path}")
    last = blocks[-1]
    rate = float(re.search(r"'success_rate': ([0-9.]+)", last).group(1))
    arr = re.search(r"'episode_successes': array\(\[(.*?)\]", last, re.S).group(1)
    succ = [s.strip() == "True" for s in arr.replace("\n", " ").split(",") if s.strip()]
    t = re.search(r"evaluation_time: ([0-9.]+)", last)
    return dict(success_rate=rate, n=len(succ), n_success=sum(succ),
                failed_idx=[i for i, s in enumerate(succ) if not s],
                eval_time_s=float(t.group(1)) if t else None)


def run_one(policy: str, config: str, img_size: int, seed: int, extra: list[str]) -> dict:
    tag = policy.replace("/", "__")
    out_dir = EVALS / f"{tag}-img{img_size}-seed{seed}" if policy != "random" else EVALS / f"random-{config}-seed{seed}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists — refusing to overwrite (move it away to re-run)")

    with tempfile.TemporaryDirectory(prefix="lewm_eval_") as tmp:
        tmp = Path(tmp)
        home = tmp / "home"
        home.mkdir()
        (home / "datasets").symlink_to(DATA / "datasets")
        (home / "checkpoints").symlink_to(DATA / "checkpoints")
        (tmp / "eval.py").symlink_to(ROOT / "eval.py")
        (tmp / "config").symlink_to(ROOT / "config")

        cmd = [sys.executable, str(tmp / "eval.py"), f"--config-name={config}.yaml",
               f"policy={policy}", f"seed={seed}", f"eval.img_size={img_size}", *extra]
        env = dict(os.environ, STABLEWM_HOME=str(home), PYTHONPATH=str(ROOT))
        print(f"[run_eval] {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
        log = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            print(log[-4000:])
            raise SystemExit(f"eval.py failed (exit {proc.returncode})")

        produced = tmp if policy == "random" else (home / policy).parent
        results = produced / f"{config}_results.txt"
        if not results.exists():
            print(log[-4000:])
            raise SystemExit(f"results file not found: {results}")

        out_dir.mkdir(parents=True)
        for f in produced.glob("env_*.mp4"):
            shutil.move(str(f), out_dir / f.name)
        shutil.move(str(results), out_dir / results.name)
        if (tmp / "outputs").exists():
            shutil.move(str(tmp / "outputs"), out_dir / "hydra_outputs")
        (out_dir / "eval_stdout.log").write_text(log)

    res = dict(policy=policy, config=config, img_size=img_size, seed=seed, extra=extra,
               out_dir=str(out_dir.relative_to(ROOT)), wall_s=round(time.time() - t0, 1),
               finished=time.strftime("%F %T"), **parse_results(out_dir / f"{config}_results.txt"))
    with SUMMARY.open("a") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"[run_eval] {policy} seed={seed}: {res['success_rate']:.1f}% ({res['n_success']}/{res['n']}) → {out_dir}")
    return res


def print_summary() -> None:
    if not SUMMARY.exists():
        print("no summary yet")
        return
    rows = [json.loads(l) for l in SUMMARY.read_text().splitlines() if l.strip()]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["policy"], r["config"], r["img_size"], tuple(r.get("extra", []))), []).append(r)
    print(f"{'policy':<34}{'img':>5}  {'seeds':<14}{'per-seed %':<24}{'mean±std %':>12}")
    for (pol, cfg, img, extra), rs in groups.items():
        rates = [r["success_rate"] for r in rs]
        m = sum(rates) / len(rates)
        sd = (sum((x - m) ** 2 for x in rates) / (len(rates) - 1)) ** 0.5 if len(rates) > 1 else 0.0
        name = pol + (" " + " ".join(extra) if extra else "")
        print(f"{name:<34}{img:>5}  {','.join(str(r['seed']) for r in rs):<14}"
              f"{', '.join(f'{x:.0f}' for x in rates):<24}{m:>6.1f}±{sd:<5.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", help="checkpoint name relative to checkpoints/ (e.g. pusht/lewm-v2-final) or 'random'")
    ap.add_argument("--config", default="pusht", help="config/eval/<config>.yaml")
    ap.add_argument("--img-size", type=int, default=112)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--extra", nargs="*", default=[], help="extra hydra overrides, e.g. eval.eval_budget=150")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        print_summary()
        return
    if not args.policy:
        ap.error("--policy is required")
    EVALS.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        run_one(args.policy, args.config, args.img_size, s, args.extra)
    print_summary()


if __name__ == "__main__":
    main()
