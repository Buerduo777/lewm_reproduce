"""Precise-BN recalibration of a LeWM checkpoint.

Why: the projector / pred_proj MLPs contain BatchNorm1d. Training normalizes with per-batch
statistics, planning (eval mode) with running statistics (EMA, momentum 0.1). If the encoder's
pre-BN features drift quickly (seen with a from-scratch encoder at high LR), the running mean
lags behind and eval-mode embeddings are off by ~0.8 std even though the model itself is fine
(2026-12-16: v15-ms0.5-ep10-scratch ep01, val pred1 0.31 eval-mode vs 0.021 after recalibration).

What: freeze all weights, reset BN running stats, forward N training batches (BN in train mode,
cumulative average, momentum=None; everything else in eval mode, no grad), then save a copy as a
new checkpoint folder (weights.pt + config.json) that eval.py / run_eval.py can load.

    python scripts/recalibrate_bn.py --policy pusht/lewm-v15-ms0.5-ep10-scratch \
        --out pusht/lewm-v15-ms0.5-ep10-scratch-bnrecal --n-batches 200

Uses training windows of the episode split (never the val episodes). Apply to every model in a
comparison, not just the one that looks broken.
"""
import argparse
import itertools
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("STABLEWM_HOME", "data")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import stable_worldmodel as swm  # noqa: E402

from val_metrics import (HS, HDF5Dataset, build_loaders, evaluate, get_column_normalizer,  # noqa: E402
                         get_img_preprocessor, spt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="source checkpoint, relative to $STABLEWM_HOME/checkpoints")
    ap.add_argument("--out", required=True, help="output checkpoint name (new folder, must not exist)")
    ap.add_argument("--dataset", default="data/pusht_expert_train_112.h5")
    ap.add_argument("--n-batches", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--val-batches", type=int, default=50, help="val batches for the before/after report (0 = skip)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = Path(os.environ["STABLEWM_HOME"]) / "checkpoints"
    src, dst = root / args.policy, root / args.out
    if dst.exists():
        sys.exit(f"refusing to overwrite existing {dst}")

    ds = HDF5Dataset(path=args.dataset, num_steps=5, frameskip=5,
                     keys_to_load=["pixels", "action", "proprio", "state"],
                     keys_to_cache=["action", "proprio", "state"])
    ds.transform = spt.data.transforms.Compose(
        get_img_preprocessor("pixels", "pixels", 112),
        *[get_column_normalizer(ds, c, c) for c in ["action", "proprio", "state"]])
    train_loader, val_loader, _ = build_loaders(ds, args.batch_size, args.num_workers, split="episode", seed=3072)

    model = swm.wm.utils.load_pretrained(args.policy).to(args.device).eval()
    if args.val_batches:
        r0 = evaluate(model, val_loader, args.val_batches, args.device, 0.5)
        print(f"before: pred1={r0['pred_loss']:.5f} pred2={r0['pred_loss2']:.5f} sigreg={r0['sigreg_loss']:.3f}", flush=True)

    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    old = {id(m): (m.running_mean.clone(), m.running_var.clone()) for m in bns}
    for m in bns:
        m.reset_running_stats()
        m.momentum = None          # cumulative moving average over all recalibration batches
        m.train()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.device == "cuda")):
        for batch in itertools.islice(train_loader, args.n_batches):
            b = {k: v.to(args.device) for k, v in batch.items() if torch.is_tensor(v)}
            b["action"] = torch.nan_to_num(b["action"], 0.0)
            out = model.encode(b)
            emb, act = out["emb"], out["act_emb"]
            p1 = model.predict(emb[:, :HS], act[:, :HS])
            model.predict(torch.cat([emb[:, 1:HS], p1[:, -1:]], dim=1), act[:, 1:HS + 1])
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
            m.momentum = 0.1
            om, ov = old[id(m)]
            print(f"{name:<22} |mean shift|/std median={((m.running_mean - om).abs() / m.running_var.sqrt()).median():.3f}  "
                  f"var ratio new/old median={(m.running_var / ov).median():.3f}")

    if args.val_batches:
        r1 = evaluate(model, val_loader, args.val_batches, args.device, 0.5)
        print(f"after:  pred1={r1['pred_loss']:.5f} pred2={r1['pred_loss2']:.5f} sigreg={r1['sigreg_loss']:.3f}", flush=True)

    dst.mkdir(parents=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, dst / "weights.pt")
    shutil.copy(src / "config.json", dst / "config.json")
    with open(dst / "bn_recalibration.json", "w") as f:
        json.dump(dict(source=args.policy, n_batches=args.n_batches, batch_size=args.batch_size,
                       split="episode/train", seed=3072), f, indent=2)
    swm.wm.utils.load_pretrained(args.out)  # round-trip check
    print(f"saved {dst}")


if __name__ == "__main__":
    main()
