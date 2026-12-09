"""3D geometry utilities: multi-view unprojection, box lifting, and cross-view reprojection.

`unproject_depth_map` adapts the multi-view camera lifting logic from
Ego3D-Bench (`utils/common.py`) and pairs it with robust median-core box
depth lifting, physical scale plausibility checks, and world-to-camera
reprojection for cross-view consistency verification.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .schemas import CameraCalibration, Detection2D, Detection3D

# Reasonable real-world physical size bounds (min_w, max_w, min_h, max_h) in meters
CLASS_PHYSICAL_PRIORS: Dict[str, Tuple[float, float, float, float]] = {
    "car": (0.8, 4.8, 0.7, 2.8),
    "truck": (1.2, 6.8, 1.3, 4.6),
    "bus": (1.4, 4.8, 1.8, 4.6),
    "person": (0.2, 1.6, 0.6, 2.4),
    "pedestrian": (0.2, 1.6, 0.6, 2.4),
    "bicycle": (0.25, 2.2, 0.5, 2.0),
    "motorcycle": (0.3, 2.4, 0.6, 2.2),
    "traffic_cone": (0.15, 1.2, 0.25, 1.5),
    "cone": (0.15, 1.2, 0.25, 1.5),
    "barrier": (0.3, 5.0, 0.3, 2.5),
}


def calibration_to_pose_matrix(calib: CameraCalibration) -> np.ndarray:
    """Build 4x4 camera-to-ego homogeneous transform matrix."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(calib.rotation, dtype=np.float64)
    pose[:3, 3] = np.asarray(calib.translation, dtype=np.float64)
    return pose


def unproject_depth_map(
    intrinsics: torch.Tensor,
    poses: torch.Tensor,
    depths: torch.Tensor,
) -> torch.Tensor:
    """Lift multi-view metric depth maps into 3D ego-frame coordinates.

    Args:
        intrinsics: `(V, 3, 3)` or `(V, 4, 4)` camera intrinsic matrices.
        poses: `(V, 4, 4)` camera-to-ego transformation matrices.
        depths: `(V, H, W)` metric depth maps in meters.

    Returns:
        `(V, H, W, 3)` tensor of `(X, Y, Z)` ego-frame coordinates.
    """
    if depths.ndim != 3:
        raise ValueError(f"Expected depths with shape (V, H, W), got {tuple(depths.shape)}")

    v, h, w = depths.shape
    device = depths.device
    dtype = depths.dtype

    ys = torch.arange(0, h, device=device, dtype=dtype)
    xs = torch.arange(0, w, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    x_flat = grid_x.reshape(1, h * w).expand(v, h * w)
    y_flat = grid_y.reshape(1, h * w).expand(v, h * w)

    fx = intrinsics[:, 0, 0].unsqueeze(-1)
    fy = intrinsics[:, 1, 1].unsqueeze(-1)
    cx = intrinsics[:, 0, 2].unsqueeze(-1)
    cy = intrinsics[:, 1, 2].unsqueeze(-1)

    z = depths.reshape(v, h * w)
    x_cam = (x_flat - cx) * z / fx
    y_cam = (y_flat - cy) * z / fy

    cam_coords = torch.stack([x_cam, y_cam, z, torch.ones_like(z)], dim=-1)  # (V, HW, 4)
    world_coords = torch.bmm(cam_coords, poses.transpose(1, 2))
    world_xyz = world_coords[..., :3] / world_coords[..., 3:4].clamp(min=1e-6)
    return world_xyz.reshape(v, h, w, 3)


def unproject_pixel(
    u: float,
    v: float,
    depth_m: float,
    calib: CameraCalibration,
) -> Tuple[float, float, float]:
    """Unproject a single pixel `(u, v)` with depth `depth_m` into 3D ego coordinates."""
    k = calib.intrinsic
    fx, fy = k[0][0], k[1][1]
    cx, cy = k[0][2], k[1][2]
    x_cam = (u - cx) * depth_m / fx
    y_cam = (v - cy) * depth_m / fy
    cam_pt = np.array([x_cam, y_cam, depth_m, 1.0], dtype=np.float64)
    pose = calibration_to_pose_matrix(calib)
    world = pose @ cam_pt
    return (float(world[0]), float(world[1]), float(world[2]))


def project_world_to_view(
    point_3d: Tuple[float, float, float],
    calib: CameraCalibration,
    min_depth_m: float = 0.2,
) -> Optional[Tuple[float, float, float]]:
    """Project a 3D ego-frame point into `calib`'s image plane.

    Returns `(u, v, z_cam)` if the point is in front of the camera and inside
    `[0, image_width) x [0, image_height)`, else `None`.
    """
    pose = calibration_to_pose_matrix(calib)
    ego_to_cam = np.linalg.inv(pose)
    pt_h = np.array([point_3d[0], point_3d[1], point_3d[2], 1.0], dtype=np.float64)
    cam_pt = ego_to_cam @ pt_h
    z_cam = float(cam_pt[2])
    if z_cam < min_depth_m:
        return None

    k = calib.intrinsic
    fx, fy = k[0][0], k[1][1]
    cx, cy = k[0][2], k[1][2]
    u = (float(cam_pt[0]) * fx / z_cam) + cx
    v = (float(cam_pt[1]) * fy / z_cam) + cy
    if 0.0 <= u < float(calib.image_width) and 0.0 <= v < float(calib.image_height):
        return (u, v, z_cam)
    return None


def clamp_box(
    box: Tuple[float, float, float, float],
    width: int,
    height: int,
) -> Tuple[float, float, float, float]:
    """Clamp `[x1, y1, x2, y2]` coordinates safely inside `[0, width] x [0, height]`."""
    x1 = max(0.0, min(float(width - 1), float(box[0])))
    y1 = max(0.0, min(float(height - 1), float(box[1])))
    x2 = max(x1 + 1.0, min(float(width), float(box[2])))
    y2 = max(y1 + 1.0, min(float(height), float(box[3])))
    return (x1, y1, x2, y2)


def is_truncated_box(
    box: Tuple[float, float, float, float],
    width: int,
    height: int,
    border_px: float = 4.0,
) -> bool:
    """Return True if bounding box touches any image border (object likely clipped)."""
    x1, y1, x2, y2 = box
    return (
        x1 <= border_px
        or y1 <= border_px
        or x2 >= float(width) - border_px
        or y2 >= float(height) - border_px
    )


def compute_ray_to_point_distance(
    det: Detection2D,
    point_3d: Tuple[float, float, float],
    calib: CameraCalibration,
) -> float:
    """Compute perpendicular distance (meters) from camera optical ray through box center to `point_3d`."""
    pose = calibration_to_pose_matrix(calib)
    cam_origin = pose[:3, 3]

    u = (det.x1 + det.x2) / 2.0
    v = (det.y1 + det.y2) / 2.0
    k = calib.intrinsic
    ray_cam = np.array(
        [(u - k[0][2]) / k[0][0], (v - k[1][2]) / k[1][1], 1.0],
        dtype=np.float64,
    )
    ray_world = pose[:3, :3] @ ray_cam
    norm = float(np.linalg.norm(ray_world))
    if norm < 1e-9:
        return 0.0
    ray_dir = ray_world / norm

    vec = np.asarray(point_3d, dtype=np.float64) - cam_origin
    proj_len = float(np.dot(vec, ray_dir))
    if proj_len <= 0.0:
        return float(np.linalg.norm(vec))
    closest = cam_origin + proj_len * ray_dir
    return float(np.linalg.norm(np.asarray(point_3d, dtype=np.float64) - closest))


def lift_detection_to_3d(
    det: Detection2D,
    depth_map: np.ndarray,
    calib: CameraCalibration,
) -> Detection3D:
    """Lift a 2D detection into 3D ego coordinates using inner-core median depth.

    Using the inner 50% core of the bounding box avoids background bleed at box
    corners (a common failure mode when using single center-pixel lookup).
    """
    h, w = depth_map.shape[:2]
    cx1_f, cy1_f, cx2_f, cy2_f = clamp_box(det.box, w, h)
    truncated = is_truncated_box((cx1_f, cy1_f, cx2_f, cy2_f), w, h)

    x1 = max(0, min(w - 1, int(round(cx1_f))))
    y1 = max(0, min(h - 1, int(round(cy1_f))))
    x2 = max(x1 + 1, min(w, int(round(cx2_f))))
    y2 = max(y1 + 1, min(h, int(round(cy2_f))))

    bw = x2 - x1
    bh = y2 - y1
    cx1 = x1 + max(0, bw // 4)
    cx2 = max(cx1 + 1, x2 - bw // 4)
    cy1 = y1 + max(0, bh // 4)
    cy2 = max(cy1 + 1, y2 - bh // 4)

    patch = depth_map[cy1:cy2, cx1:cx2]
    valid = patch[np.isfinite(patch) & (patch > 0.1)]
    if valid.size == 0:
        uc = max(0, min(w - 1, int(round((cx1_f + cx2_f) / 2.0))))
        vc = max(0, min(h - 1, int(round((cy1_f + cy2_f) / 2.0))))
        raw_center = float(depth_map[vc, uc])
        depth_m = max(0.2, raw_center) if math.isfinite(raw_center) else 10.0
        depth_std = 0.0
    else:
        depth_m = float(np.median(valid))
        depth_std = float(np.std(valid))

    u_center = (cx1_f + cx2_f) / 2.0
    v_center = (cy1_f + cy2_f) / 2.0
    center_3d = unproject_pixel(u_center, v_center, depth_m, calib)

    fx = calib.intrinsic[0][0]
    fy = calib.intrinsic[1][1]
    width_m = ((cx2_f - cx1_f) * depth_m) / max(1e-6, fx)
    height_m = ((cy2_f - cy1_f) * depth_m) / max(1e-6, fy)

    return Detection3D(
        detection=det,
        center_3d=(round(center_3d[0], 3), round(center_3d[1], 3), round(center_3d[2], 3)),
        depth_m=round(depth_m, 3),
        width_m=round(width_m, 3),
        height_m=round(height_m, 3),
        depth_std_m=round(depth_std, 3),
        truncated=truncated,
    )


def euclidean_distance_3d(
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
) -> float:
    """Compute 3D Euclidean distance in meters."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)


def is_physically_plausible(det3d: Detection3D, max_depth_m: float = 120.0) -> Tuple[bool, Optional[str]]:
    """Validate depth range, depth stability, and physical box dimensions."""
    if not math.isfinite(det3d.depth_m) or det3d.depth_m <= 0.2 or det3d.depth_m > max_depth_m:
        return False, f"depth_out_of_range:{det3d.depth_m:.2f}m"
    # High variance inside core patch suggests foreground/background bleed
    if det3d.depth_std_m > max(2.5, 0.35 * det3d.depth_m):
        return False, f"high_depth_variance:{det3d.depth_std_m:.2f}m"

    label = det3d.detection.label.lower().strip()
    if label in CLASS_PHYSICAL_PRIORS:
        min_w, max_w, min_h, max_h = CLASS_PHYSICAL_PRIORS[label]
        # Clipped/truncated objects on image boundaries naturally show reduced extent
        eff_min_w = min_w * 0.35 if det3d.truncated else min_w
        eff_min_h = min_h * 0.45 if det3d.truncated else min_h
        if not (eff_min_w <= det3d.width_m <= max_w and eff_min_h <= det3d.height_m <= max_h):
            return False, f"implausible_size:{det3d.width_m:.2f}x{det3d.height_m:.2f}m"
    return True, None
