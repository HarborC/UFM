"""
Example: Multi-view BA with UFM flows and DROID-SLAM BA.

Usage:
  python examples/multi_view_ba_example.py \
    --images examples/image_pairs/01.png examples/image_pairs/02.png examples/image_pairs/03.png \
    --model refine --pair-radius 1 --iters 3 --save-ply output/ufm_ba.ply
"""

import argparse
import os
from pathlib import Path

import numpy as np
import cv2

from uniflowmatch.pipelines.ufm_ba import run_ufm_ba


def load_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im


def save_ply(filename: str, xyz: np.ndarray, rgb: np.ndarray):
    xyz = xyz.reshape(-1, 3)
    rgb = (np.clip(rgb.reshape(-1, 3), 0, 1) * 255).astype(np.uint8)
    with open(filename, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="List of image paths (ordered)")
    ap.add_argument("--model", choices=["refine", "base"], default="refine")
    ap.add_argument("--pair-radius", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-ply", default="")
    args = ap.parse_args()

    images = [load_rgb(p) for p in args.images]
    res = run_ufm_ba(
        images=images,
        K=None,
        model=None,
        model_name=args.model,
        device=args.device,
        pair_radius=args.pair_radius,
        ba_iterations=args.iters,
        visualize_3d=True,
    )

    print("BA finished.")
    print(f"Optimized {res.disps.shape[1]} frames at low-res {res.disps.shape[2:]}.")

    if args.save_ply and res.pointcloud_world is not None:
        Path(os.path.dirname(args.save_ply) or ".").mkdir(parents=True, exist_ok=True)
        save_ply(args.save_ply, res.pointcloud_world, res.pointcloud_color)
        print(f"Saved point cloud to {args.save_ply}")


if __name__ == "__main__":
    main()
