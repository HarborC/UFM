"""
Multi-view BA pipeline using UFM for dense correspondences and DROID-SLAM's BA for pose/depth refinement.

This module provides a single entry point:

- run_ufm_ba(images, K, ...):
    - computes pairwise optical flow and confidence with UFM
    - builds a dense BA system similar to DROID-SLAM
    - optimizes inverse-depth maps and SE3 poses
    - returns optimized poses/depths and optional simple 3D visualization

Notes:
- Requires torch, numpy, lietorch, torch_scatter.
- References DROID-SLAM BA implementation and projective ops.
  We import its BA function directly; make sure DROID-SLAM is on sys.path.

Author: Copilot
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# Try to import DROID-SLAM BA utilities; allow path override via env
_DROID_ROOT = os.environ.get(
    "DROID_SLAM_ROOT",
    "/home/gpcv/Data4/projects/SLAM/DSLAM/DROID/DROID-SLAM",
)
if _DROID_ROOT and _DROID_ROOT not in sys.path:
    sys.path.append(_DROID_ROOT)

try:
    from droid_slam.geom.ba import BA as droid_ba
    from droid_slam.geom import projective_ops as pops
    import lietorch
except Exception as e:  # pragma: no cover - environment dependent
    raise ImportError(
        f"Failed to import DROID-SLAM modules from '{_DROID_ROOT}'. "
        f"Set env DROID_SLAM_ROOT to your DROID-SLAM path. Error: {e}"
    )


# UFM model types
try:
    from uniflowmatch.models.ufm import (
        UniFlowMatchConfidence,
        UniFlowMatchClassificationRefinement,
    )
except Exception as e:  # pragma: no cover
    raise ImportError(f"Failed to import UFM models: {e}")


@dataclass
class BAResult:
    poses_se3: "lietorch.SE3"  # shape [1,P]
    disps: torch.Tensor  # [1,P,ht,wd], inverse depth
    intrinsics_lowres: torch.Tensor  # [1,P,4] (fx,fy,cx,cy) at 1/8 scale
    # Optional visualization artifacts
    pointcloud_world: Optional[np.ndarray] = None  # [N,3]
    pointcloud_color: Optional[np.ndarray] = None  # [N,3] in [0,1]


def _prepare_model(
    model: Optional[torch.nn.Module],
    model_name: str = "refine",
    device: str = "cuda",
) -> torch.nn.Module:
    if model is not None:
        model.eval()
        return model

    if model_name == "refine":
        model = UniFlowMatchClassificationRefinement.from_pretrained("infinity1096/UFM-Refine-336")
    elif model_name == "base":
        model = UniFlowMatchConfidence.from_pretrained("infinity1096/UFM-Base")
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    model.eval()
    if device.startswith("cuda") and torch.cuda.is_available():
        model = model.to(device)
    return model


def _to_numpy_rgb(img: np.ndarray) -> np.ndarray:
    assert img.ndim == 3 and img.shape[2] in (3, 4), "Expect HxWx3/4"
    if img.shape[2] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        # assume float in [0,1] -> uint8
        img = np.clip(img, 0, 1)
        img = (img * 255.0).astype(np.uint8)
    return img


def _default_K_from_image(H: int, W: int) -> np.ndarray:
    # Reasonable default pinhole intrinsics
    f = max(H, W) * 1.2
    cx = (W - 1) * 0.5
    cy = (H - 1) * 0.5
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float32)
    return K


def _scale_intrinsics_to_lowres(K: np.ndarray, scale: float) -> Tuple[float, float, float, float]:
    fx = K[0, 0] / scale
    fy = K[1, 1] / scale
    cx = K[0, 2] / scale
    cy = K[1, 2] / scale
    return fx, fy, cx, cy


def _compute_pairs(n: int, radius: int = 1) -> List[Tuple[int, int]]:
    pairs = []
    for i in range(n):
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            if i == j:
                continue
            pairs.append((i, j))
    # de-duplicate
    seen = set()
    uniq = []
    for p in pairs:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


@torch.no_grad()
def _ufm_flow(
    model: torch.nn.Module,
    img_i: np.ndarray,
    img_j: np.ndarray,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (flow_ij HW2 in pixels, confidence mask HW in [0,1]) at full resolution.
    """
    si = torch.from_numpy(_to_numpy_rgb(img_i)).to(device)
    sj = torch.from_numpy(_to_numpy_rgb(img_j)).to(device)
    result = model.predict_correspondences_batched(source_image=si, target_image=sj)

    flow = result.flow.flow_output[0].detach().float().cpu().numpy()  # 2xHxW -> convert to HxWx2
    flow = np.transpose(flow, (1, 2, 0))

    if hasattr(result, "covisibility") and result.covisibility is not None and result.covisibility.mask is not None:
        conf = result.covisibility.mask[0].detach().float().cpu().numpy()  # HxW
    else:
        conf = np.ones(flow.shape[:2], dtype=np.float32)
    return flow, conf


def _downsample_flow_and_conf(
    flow: np.ndarray,
    conf: np.ndarray,
    out_hw: Tuple[int, int],
    scale_xy: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Downsample flow/conf to out_hw using bilinear and scale vectors by scale_xy."""
    Ht, Wt = out_hw
    flow_t = torch.from_numpy(flow).permute(2, 0, 1)[None]  # 1x2xHxW
    conf_t = torch.from_numpy(conf)[None, None]  # 1x1xHxW
    flow_ds = F.interpolate(flow_t.float(), size=(Ht, Wt), mode="bilinear", align_corners=False) / scale_xy
    conf_ds = F.interpolate(conf_t.float(), size=(Ht, Wt), mode="bilinear", align_corners=False).clamp(0, 1)
    # return as [Ht,Wt,2], [Ht,Wt]
    return flow_ds[0].permute(1, 2, 0).contiguous(), conf_ds[0, 0].contiguous()


def run_ufm_ba(
    images: Sequence[np.ndarray],
    K: Optional[np.ndarray] = None,
    model: Optional[torch.nn.Module] = None,
    model_name: str = "refine",
    device: str = "cuda",
    pair_radius: int = 1,
    ba_iterations: int = 3,
    visualize_3d: bool = False,
    subsample_pcl: int = 4,
) -> BAResult:
    """
    End-to-end pipeline:
    - compute pairwise UFM flow/conf between multiple images
    - assemble DROID-style BA targets/weights
    - optimize inverse-depth & poses with BA

    Args:
        images: list of HxWx3 (RGB, uint8 or float in [0,1])
        K: 3x3 camera intrinsics (opencv convention). If None, a default guess is used.
        model: optional preloaded UFM model; if None, model_name is used to load.
        model_name: "refine" or "base"
        device: torch device
        pair_radius: connect frame i to frames in [i-radius, i+radius] excluding i
        ba_iterations: number of BA refinement calls
        visualize_3d: if True, return a simple fused pointcloud
        subsample_pcl: stride for subsampling pixels when building pointcloud

    Returns:
        BAResult with poses (lietorch.SE3), inverse-depths, low-res intrinsics, and optional pointcloud.
    """

    assert len(images) >= 2, "Need at least 2 images"
    H, W = images[0].shape[:2]
    for im in images:
        assert im.shape[:2] == (H, W), "All images must share resolution"

    if K is None:
        K = _default_K_from_image(H, W)
    assert K.shape == (3, 3)

    model = _prepare_model(model, model_name=model_name, device=device)

    # Low-res geometry grid
    scale = 8  # DROID BA operates at 1/8
    ht, wd = H // scale, W // scale
    fx8, fy8, cx8, cy8 = _scale_intrinsics_to_lowres(K, scale)

    # compute flows for selected pairs
    pairs = _compute_pairs(len(images), radius=pair_radius)

    flows_lr: List[torch.Tensor] = []  # [Ht,Wt,2]
    confs_lr: List[torch.Tensor] = []  # [Ht,Wt]
    ii_list: List[int] = []
    jj_list: List[int] = []

    for (i, j) in pairs:
        flow_ij, conf_ij = _ufm_flow(model, images[i], images[j], device=device)
        flow_lr, conf_lr = _downsample_flow_and_conf(flow_ij, conf_ij, (ht, wd), scale_xy=scale)

        flows_lr.append(flow_lr)
        confs_lr.append(conf_lr)
        ii_list.append(i)
        jj_list.append(j)

    N = len(flows_lr)
    # target coords: coords0 + flow
    with torch.no_grad():
        grid = pops.coords_grid(ht, wd, device=device)  # Ht x Wt x 2, in low-res pixel units
        target = torch.stack([grid + f.to(device) for f in flows_lr], dim=0)  # N x Ht x Wt x 2
        weight = torch.stack([c.to(device) for c in confs_lr], dim=0)  # N x Ht x Wt
        # expand to 2 channels (x,y)
        weight = weight.unsqueeze(-1).repeat(1, 1, 1, 2)

        # reshape to BA expected [B,N,ht,wd,2]
        target = target.unsqueeze(0).permute(0, 1, 2, 3, 4).contiguous()
        weight = weight.unsqueeze(0).permute(0, 1, 2, 3, 4).contiguous()

        # frame indices
        ii = torch.as_tensor(ii_list, device=device, dtype=torch.long)
        jj = torch.as_tensor(jj_list, device=device, dtype=torch.long)

        P = len(images)
        # intrinsics [B,P,4]
        intrinsics = torch.tensor([[fx8, fy8, cx8, cy8]], device=device).repeat(P, 1)
        intrinsics = intrinsics.view(1, P, 4)

        # initial poses [1,P,7] (tx,ty,tz,qx,qy,qz,qw)
        poses_vec = torch.zeros(1, P, 7, device=device, dtype=torch.float32)
        poses_vec[..., -1] = 1.0  # unit quaternion
        poses = lietorch.SE3(poses_vec)

        # initial inverse depth maps [1,P,ht,wd]
        disps = torch.full((1, P, ht, wd), 1.0, device=device, dtype=torch.float32)

        # small damping prior per keyframe set; broadcastable
        eta = torch.tensor([[[1e-7]]], device=device, dtype=torch.float32)

        for _ in range(max(1, ba_iterations)):
            poses, disps = droid_ba(
                target=target,
                weight=weight,
                eta=eta,
                poses=poses,
                disps=disps,
                intrinsics=intrinsics,
                ii=ii,
                jj=jj,
                fixedp=1,
                rig=1,
            )

    # Optional 3D fusion for visualization
    pcl_xyz = None
    pcl_rgb = None
    if visualize_3d:
        with torch.no_grad():
            depth_lr = torch.where(disps > 1e-6, 1.0 / disps, torch.zeros_like(disps))  # [1,P,ht,wd]
            fx, fy, cx, cy = fx8, fy8, cx8, cy8

            pts_list = []
            clr_list = []
            # SE3 matrices cam->world: assuming poses are camera-to-world transforms
            Twc = poses.inv().matrix()[0]  # [P,4,4]

            for p in range(P):
                D = depth_lr[0, p]
                # subsample to limit points
                Ds = D[::subsample_pcl, ::subsample_pcl]
                ys, xs = torch.meshgrid(
                    torch.arange(0, ht, subsample_pcl, device=device).float(),
                    torch.arange(0, wd, subsample_pcl, device=device).float(),
                    indexing="ij",
                )
                Z = Ds
                X = (xs - cx) * Z / fx
                Y = (ys - cy) * Z / fy
                Pw = torch.stack([X, Y, Z, torch.ones_like(Z)], dim=-1).view(-1, 4)  # [M,4]
                Pw = (Twc[p] @ Pw.t()).t()[:, :3]

                img = _to_numpy_rgb(images[p]).astype(np.float32) / 255.0
                # sample colors at corresponding low-res pixels (nearest)
                u = (xs * scale).long().clamp(0, W - 1)
                v = (ys * scale).long().clamp(0, H - 1)
                C = torch.from_numpy(img).to(device)[v.long(), u.long()]  # [Ht',Wt',3]
                pts_list.append(Pw.cpu().numpy())
                clr_list.append(C.view(-1, 3).cpu().numpy())

            if pts_list:
                pcl_xyz = np.concatenate(pts_list, axis=0)
                pcl_rgb = np.concatenate(clr_list, axis=0)

    return BAResult(
        poses_se3=poses,
        disps=disps,
        intrinsics_lowres=intrinsics,
        pointcloud_world=pcl_xyz,
        pointcloud_color=pcl_rgb,
    )


__all__ = ["run_ufm_ba", "BAResult"]
