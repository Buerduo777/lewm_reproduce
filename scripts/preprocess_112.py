"""D1：把 pusht 数据集的 pixels 一次性降采样到 112px，存成新的 HDF5（v1.5 数据管线，见 OPTIMIZATION_PLAN.md §8.3）。

设计要点（与训练端数值对齐）：
  · 训练端变换链：ToImage → ToDtype(float32, scale=True) → Normalize(ImageNet) → Resize(112, bilinear, antialias=True)。
  · Resize 是线性运算，和逐通道仿射的 Normalize 可交换 ⇒ "先在 [0,1] float 上 resize，再 round 存 uint8"
    与训练端只差 uint8 取整误差（≤0.5/255；归一化后 ≤ 0.5/255/0.224 ≈ 0.0088）。D4 会实测这个上界。
  · 存的是**归一化之前**的 uint8 像素：日后修复 encoder 归一化错配（§0.5 第 5 条）无需重新预处理。
  · resize 用与训练端完全相同的 torchvision v2 函数（bilinear + antialias），在 GPU 上批量计算。
  · 其余列（action/ep_len/ep_offset/episode_idx/proprio/state/step_idx）原样拷贝，保留原 chunk 形状。
  · pixels 沿用原文件的 Blosc 过滤器（lz4, clevel 5, byte shuffle）；chunk 行数默认同原文件（100 帧）。
  · 先写 <dst>.partial，全部完成并抽样校验通过后才原子改名为 <dst>；原 224px 文件只读、不改动（eval 仍依赖它）。

用法：
  .venv/bin/python scripts/preprocess_112.py \
      --src data/pusht_expert_train.h5 --dst data/pusht_expert_train_112.h5
"""

import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

PIXEL_KEY = "pixels"


def resize_uint8(batch_u8: np.ndarray, size: int, device: str) -> np.ndarray:
    """(B,H,W,3) uint8 → (B,size,size,3) uint8，数值路径与训练端 Resize 一致（在 [0,1] float 上计算）。"""
    x = torch.from_numpy(batch_u8).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)  # (B,3,H,W) in [0,1]
    y = TF.resize(x, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True)
    y = y.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
    return y.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def copy_small_columns(src: h5py.File, dst: h5py.File) -> None:
    for key, d in src.items():
        if key == PIXEL_KEY:
            continue
        dst.create_dataset(key, data=d[:], chunks=d.chunks, dtype=d.dtype)
        print(f"  copied {key:<12} {d.shape} {d.dtype}")


def spot_check(src: h5py.File, dst: h5py.File, size: int, device: str, n: int = 64, seed: int = 0) -> None:
    """随机抽 n 帧，用同一函数重算，确认写入无错位（逐字节相等）。"""
    rng = np.random.default_rng(seed)
    N = src[PIXEL_KEY].shape[0]
    idx = np.sort(rng.choice(N, size=n, replace=False))
    ref = resize_uint8(src[PIXEL_KEY][idx], size, device)
    got = dst[PIXEL_KEY][idx]
    if not np.array_equal(ref, got):
        raise RuntimeError(f"spot check failed: max diff {np.abs(ref.astype(int) - got.astype(int)).max()}")
    for key in src.keys():
        if key != PIXEL_KEY and not np.array_equal(src[key][:], dst[key][:]):
            raise RuntimeError(f"column {key} differs after copy")
    print(f"  spot check ok: {n} random frames byte-identical; all other columns identical")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/pusht_expert_train.h5")
    ap.add_argument("--dst", default="data/pusht_expert_train_112.h5")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--batch", type=int, default=2000, help="frames per read/resize/write step (multiple of chunk rows)")
    ap.add_argument("--chunk-rows", type=int, default=100, help="HDF5 chunk rows for output pixels")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N frames (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    src_path, dst_path = Path(args.src), Path(args.dst)
    tmp_path = dst_path.with_name(dst_path.name + ".partial")
    if dst_path.exists():
        sys.exit(f"{dst_path} already exists; refusing to overwrite")
    if tmp_path.exists():
        tmp_path.unlink()

    t0 = time.time()
    with h5py.File(src_path, "r", rdcc_nbytes=512 * 1024 * 1024) as src, h5py.File(tmp_path, "w") as dst:
        sp = src[PIXEL_KEY]
        N_full, H, W, C = sp.shape
        N = min(N_full, args.limit) if args.limit else N_full
        if args.limit and N != N_full:
            print(f"SMOKE: processing only {N}/{N_full} frames (other columns copied in full)")
        print(f"src {src_path}  pixels {sp.shape} {sp.dtype} chunks={sp.chunks}")

        copy_small_columns(src, dst)

        dp = dst.create_dataset(
            PIXEL_KEY,
            shape=(N_full, args.size, args.size, C),
            dtype=np.uint8,
            chunks=(args.chunk_rows, args.size, args.size, C),
            **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE),
        )
        dst.attrs["source_file"] = str(src_path.name)
        dst.attrs["resize"] = f"torchvision.v2 resize bilinear antialias=True on [0,1] float, round to uint8; {H}x{W} -> {args.size}x{args.size}"
        dst.attrs["stored_before_normalization"] = True

        step = max(args.chunk_rows, args.batch - args.batch % args.chunk_rows)
        last_print = t0
        for s in range(0, N, step):
            e = min(s + step, N)
            dp[s:e] = resize_uint8(sp[s:e], args.size, args.device)
            now = time.time()
            if now - last_print > 15 or e == N:
                rate = e / (now - t0)
                eta = (N - e) / rate if rate > 0 else 0
                print(f"  {e:>9,}/{N:,} frames  {rate:,.0f} fr/s  eta {eta/60:5.1f} min", flush=True)
                last_print = now

        if not args.limit:
            spot_check(src, dst, args.size, args.device)

    if args.limit:
        print(f"SMOKE done in {time.time()-t0:.1f}s; partial file left at {tmp_path} (delete it)")
        return
    os.replace(tmp_path, dst_path)
    gb_in, gb_out = src_path.stat().st_size / 1e9, dst_path.stat().st_size / 1e9
    print(f"done in {(time.time()-t0)/60:.1f} min: {dst_path} {gb_out:.2f} GB (src {gb_in:.2f} GB)")


if __name__ == "__main__":
    main()
