"""无头执行训练 notebook（不改 notebook 文件本身），用于长时间后台训练。

· 在同一命名空间按顺序执行全部代码单元；跳过 IPython 魔法行（`!`/`%` 开头）；matplotlib 用 Agg。
· 超参覆盖：--set KEY=VALUE（作用于超参单元里以 `KEY =` 开头的唯一一行，找不到或不唯一即报错）。
  EXP_NAME 在超参单元内由这些超参自动生成，因此覆盖会自动换 CKPT_DIR / wandb run id。
· 安全替换：dashboard 图改存到 <CKPT_DIR>/training_dashboard.png（原代码写仓库根目录，会覆盖 v2 的图）。
· wandb run id 由 notebook 训练单元在 trainer.fit 前强制校验（见 OPTIMIZATION_PLAN.md §8.7）。
· 实际执行的超参单元源码与覆盖项会写进日志，便于事后核对。

用法：
  .venv/bin/python scripts/run_notebook_headless.py --set MULTISTEP_WEIGHT=0.0
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HYPER_MARK = "MULTISTEP_WEIGHT"  # 用于定位超参单元


def load_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def apply_overrides(cells: list[str], sets: list[str]) -> int:
    hi = [i for i, c in enumerate(cells) if re.search(rf"^{HYPER_MARK}\s*=", c, re.M)]
    if len(hi) != 1:
        raise SystemExit(f"cannot locate unique hyperparameter cell (found {hi})")
    hi = hi[0]
    for kv in sets:
        key, val = kv.split("=", 1)
        pat = re.compile(rf"^({re.escape(key)}\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
        hits = pat.findall(cells[hi])
        if len(hits) != 1:
            raise SystemExit(f"--set {key}: expected exactly one assignment line, found {len(hits)}")
        cells[hi] = pat.sub(lambda m: f"{m.group(1)}{val}{m.group(3)}  # [headless override]", cells[hi], count=1)
    return hi


def strip_magics(code: str) -> str:
    return "\n".join(l for l in code.split("\n") if not l.lstrip().startswith(("!", "%")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default=str(ROOT / "reproduce-local-pusht.ipynb"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--stop-after-cell", type=int, default=-1, help="debug: stop after this code-cell index")
    args = ap.parse_args()

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MPLBACKEND", "Agg")

    cells = load_cells(Path(args.notebook))
    hi = apply_overrides(cells, args.set)
    for i, c in enumerate(cells):
        if "plt.savefig('training_dashboard.png'" in c:
            cells[i] = c.replace("plt.savefig('training_dashboard.png'",
                                 "plt.savefig(str(CKPT_DIR / 'training_dashboard.png')")

    print(f"[headless] notebook={args.notebook}  overrides={args.set}  start={time.strftime('%F %T')}", flush=True)
    print("[headless] effective hyperparameter cell:\n" + cells[hi], flush=True)

    ns: dict = {"__name__": "__main__"}
    for i, code in enumerate(cells):
        t0 = time.time()
        print(f"\n[headless] ===== code cell {i} =====", flush=True)
        try:
            exec(compile(strip_magics(code), f"<cell {i}>", "exec"), ns)
        except Exception:
            traceback.print_exc()
            print(f"[headless] FAILED at code cell {i}", flush=True)
            raise SystemExit(1)
        print(f"[headless] cell {i} done in {time.time() - t0:.1f}s", flush=True)
        if i == args.stop_after_cell:
            print("[headless] stopped early (--stop-after-cell)", flush=True)
            return
    print(f"[headless] ALL CELLS DONE  end={time.strftime('%F %T')}", flush=True)


if __name__ == "__main__":
    main()
