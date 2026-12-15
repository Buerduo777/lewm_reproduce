"""无头执行训练 notebook（不改 notebook 文件本身），并另存一份"带输出的 notebook 副本"。

执行模式（默认）：
  · 在同一命名空间按顺序执行全部代码单元；跳过 IPython 魔法行（`!`/`%` 开头）；matplotlib 用 Agg。
  · 超参覆盖：--set KEY=VALUE（作用于超参单元里以 `KEY =` 开头的唯一一行，找不到或不唯一即报错）。
    EXP_NAME 在超参单元内由这些超参自动生成，因此覆盖会自动换 CKPT_DIR / wandb run id。
  · 安全替换：若 dashboard 仍写仓库根目录的 training_dashboard.png，改存到 <CKPT_DIR>/。
  · wandb run id 由 notebook 训练单元在 trainer.fit 前强制校验（见 OPTIMIZATION_PLAN.md §8.7）。
  · 输出：完整原始日志写 stdout（建议重定向到 data/runs/<EXP_NAME>.log）；
    同时按单元捕获输出（打印、报错、matplotlib 图），每个单元结束后增量写
    data/runs/<EXP_NAME>.ipynb —— 用 Jupyter/VS Code 打开即与手动运行后的样子一致
    （超参单元显示的是实际执行的源码，含覆盖项；进度条的 \\r 刷新只保留最终状态）。
    另存 data/runs/<EXP_NAME>.source.ipynb（启动时的 notebook 原样快照）。

还原模式（--from-log）：从旧格式日志（按 "===== code cell N =====" 分段）+ 启动时的 notebook 快照
  还原出带输出的副本；dashboard 图从 --image 指定的 PNG 嵌入。

用法：
  .venv/bin/python scripts/run_notebook_headless.py --set MULTISTEP_WEIGHT=0.0
  .venv/bin/python scripts/run_notebook_headless.py --from-log data/runs/X.log \\
      --notebook data/runs/X.source.ipynb --image <CKPT_DIR>/training_dashboard.png --out data/runs/X.ipynb
"""

import argparse
import base64
import copy
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HYPER_MARK = "MULTISTEP_WEIGHT"  # 用于定位超参单元
CELL_MARK = "[headless] ===== code cell {} ====="


# ───────────────────────── notebook helpers ─────────────────────────
def load_nb(nb_path: Path) -> dict:
    return json.loads(Path(nb_path).read_text(encoding="utf-8"))


def code_cell_ids(nb: dict) -> list[int]:
    return [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]


def to_lines(s: str) -> list[str]:
    parts = s.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


_BAR = re.compile(r"^(Epoch \d+|Validation|Sanity Checking)\b[^|]*\|")


def collapse_cr(text: str) -> str:
    """终端语义：每行只保留最后一个 \\r 之后的内容；同一进度条（如 "Epoch 3:"）的连续多行只留最后一行。"""
    lines = [line.rsplit("\r", 1)[-1] for line in text.split("\n")]
    keep = []
    for i, line in enumerate(lines):
        m = _BAR.match(line)
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            nxt = _BAR.match(lines[j]) if j < len(lines) else None
            if nxt and nxt.group(1) == m.group(1):
                continue  # 同一进度条后面还有更新 → 丢弃本行
        elif not line.strip() and keep and _BAR.match(keep[-1]):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and _BAR.match(lines[j]):
                continue  # 进度条之间的空行
        keep.append(line)
    return "\n".join(keep)


def stream_output(name: str, text: str) -> dict:
    return {"name": name, "output_type": "stream", "text": to_lines(collapse_cr(text))}


def image_output(png: bytes) -> dict:
    return {"data": {"image/png": base64.b64encode(png).decode(), "text/plain": ["<Figure>"]},
            "metadata": {}, "output_type": "display_data"}


def write_nb(nb: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def apply_overrides(cells: list[str], sets: list[str]) -> int:
    hi = [i for i, c in enumerate(cells) if re.search(rf"^{HYPER_MARK}\s*=", c, re.M)]
    if len(hi) != 1:
        raise SystemExit(f"cannot locate unique hyperparameter cell (found {hi})")
    hi = hi[0]
    for kv in sets:
        key, val = kv.split("=", 1)
        pat = re.compile(rf"^({re.escape(key)}\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
        if len(pat.findall(cells[hi])) != 1:
            raise SystemExit(f"--set {key}: expected exactly one assignment line")
        cells[hi] = pat.sub(lambda m: f"{m.group(1)}{val}{m.group(3)}  # [headless override]", cells[hi], count=1)
    return hi


def strip_magics(code: str) -> str:
    return "\n".join(l for l in code.split("\n") if not l.lstrip().startswith(("!", "%")))


class Tee(io.TextIOBase):
    """写穿到原始流（日志），同时累积到当前单元的缓冲区。"""

    def __init__(self, orig):
        self.orig, self.buf = orig, io.StringIO()

    def write(self, s):
        self.orig.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.orig.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.orig.fileno()

    def take(self) -> str:
        v = self.buf.getvalue()
        self.buf = io.StringIO()
        return v


def grab_figures() -> list[dict]:
    import matplotlib.pyplot as plt
    outs = []
    for num in plt.get_fignums():
        b = io.BytesIO()
        plt.figure(num).savefig(b, format="png", dpi=100, bbox_inches="tight")
        outs.append(image_output(b.getvalue()))
    plt.close("all")
    return outs


# ───────────────────────── execute mode ─────────────────────────
def execute(args) -> None:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MPLBACKEND", "Agg")

    src_nb = load_nb(Path(args.notebook))
    ids = code_cell_ids(src_nb)
    cells = ["".join(src_nb["cells"][i]["source"]) for i in ids]
    hi = apply_overrides(cells, args.set)
    for i, c in enumerate(cells):
        if "plt.savefig('training_dashboard.png'" in c:
            cells[i] = c.replace("plt.savefig('training_dashboard.png'",
                                 "plt.savefig(str(CKPT_DIR / 'training_dashboard.png')")

    out_nb = copy.deepcopy(src_nb)
    for i in ids:
        out_nb["cells"][i]["outputs"], out_nb["cells"][i]["execution_count"] = [], None
    out_nb["cells"][ids[hi]]["source"] = to_lines(cells[hi])  # 显示实际执行的超参
    out_path = Path(args.out) if args.out else None

    print(f"[headless] notebook={args.notebook}  overrides={args.set}  start={time.strftime('%F %T')}", flush=True)
    print("[headless] effective hyperparameter cell:\n" + cells[hi], flush=True)

    out_t, err_t = Tee(sys.stdout), Tee(sys.stderr)
    sys.stdout, sys.stderr = out_t, err_t
    ns: dict = {"__name__": "__main__"}
    failed = False
    for k, code in enumerate(cells):
        t0 = time.time()
        print("\n" + CELL_MARK.format(k), flush=True)
        out_t.take(); err_t.take()
        outputs: list[dict] = []
        try:
            exec(compile(strip_magics(code), f"<cell {k}>", "exec"), ns)
        except Exception as e:
            tb = traceback.format_exc()
            sys.stderr.write(tb)
            outputs_err = {"output_type": "error", "ename": type(e).__name__, "evalue": str(e),
                           "traceback": tb.split("\n")}
            failed = True
        o, e_ = out_t.take(), err_t.take()
        if o:
            outputs.append(stream_output("stdout", o))
        if e_:
            outputs.append(stream_output("stderr", e_))
        if "matplotlib.pyplot" in sys.modules:
            outputs.extend(grab_figures())
        if failed:
            outputs.append(outputs_err)
        cell = out_nb["cells"][ids[k]]
        cell["outputs"], cell["execution_count"] = outputs, k + 1

        if out_path is None and "EXP_NAME" in ns:  # 超参单元执行后才知道实验名
            out_path = ROOT / "data" / "runs" / f"{ns['EXP_NAME']}.ipynb"
            write_nb(src_nb, out_path.with_suffix(".source.ipynb"))
            print(f"[headless] output notebook → {out_path}", flush=True)
        if out_path is not None:
            write_nb(out_nb, out_path)
        print(f"[headless] cell {k} done in {time.time() - t0:.1f}s", flush=True)
        if failed:
            print(f"[headless] FAILED at code cell {k}", flush=True)
            sys.stdout, sys.stderr = out_t.orig, err_t.orig
            raise SystemExit(1)
        if k == args.stop_after_cell:
            print("[headless] stopped early (--stop-after-cell)", flush=True)
            break
    else:
        print(f"[headless] ALL CELLS DONE  end={time.strftime('%F %T')}", flush=True)
    sys.stdout, sys.stderr = out_t.orig, err_t.orig


# ───────────────────────── from-log mode ─────────────────────────
def from_log(args) -> None:
    src_nb = load_nb(Path(args.notebook))
    ids = code_cell_ids(src_nb)
    log = Path(args.from_log).read_text(encoding="utf-8", errors="replace")

    eff = re.search(r"\[headless\] effective hyperparameter cell:\n(.*?)\n\[headless\] ===== code cell 0 =====", log, re.S)
    parts = re.split(r"\n?\[headless\] ===== code cell (\d+) =====\n", log)
    out_nb = copy.deepcopy(src_nb)
    for i in ids:
        out_nb["cells"][i]["outputs"], out_nb["cells"][i]["execution_count"] = [], None
    if eff:
        hi = [k for k, i in enumerate(ids) if re.search(rf"^{HYPER_MARK}\s*=", "".join(src_nb["cells"][i]["source"]), re.M)]
        if len(hi) == 1:
            out_nb["cells"][ids[hi[0]]]["source"] = to_lines(eff.group(1).rstrip("\n") + "\n")
    for j in range(1, len(parts) - 1, 2):
        k, text = int(parts[j]), parts[j + 1]
        text = re.sub(r"\[headless\] cell \d+ done in [0-9.]+s\n?", "", text)
        text = re.sub(r"\[headless\] (ALL CELLS DONE|FAILED).*\n?", "", text)
        if k >= len(ids):
            continue
        cell = out_nb["cells"][ids[k]]
        cell["outputs"] = [stream_output("stdout", text)] if text.strip() else []
        cell["execution_count"] = k + 1
        if args.image and "training_dashboard" in "".join(cell["source"]) and Path(args.image).exists():
            cell["outputs"].append(image_output(Path(args.image).read_bytes()))
    write_nb(out_nb, Path(args.out))
    print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default=str(ROOT / "reproduce-local-pusht.ipynb"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="", help="output notebook path (default data/runs/<EXP_NAME>.ipynb)")
    ap.add_argument("--stop-after-cell", type=int, default=-1, help="debug: stop after this code-cell index")
    ap.add_argument("--from-log", default="", help="reconstruct an output notebook from an existing log")
    ap.add_argument("--image", default="", help="(from-log) PNG to embed in the dashboard cell")
    args = ap.parse_args()
    if args.from_log:
        if not args.out:
            ap.error("--from-log requires --out")
        from_log(args)
    else:
        execute(args)


if __name__ == "__main__":
    main()
