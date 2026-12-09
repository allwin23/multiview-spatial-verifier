"""Multi-view camera rig calibration presets and loader.

Adapted from Ego3D-Bench (`utils/cam_info.py`) by Mohsen Gholami et al.,
with normalized 3x3 intrinsics, bug fixes on upstream Waymo literals, and
image-resize intrinsic scaling.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .schemas import CameraCalibration


def estimate_rt(view_angle_deg: float) -> List[List[float]]:
    """Compute a 3x3 yaw rotation matrix around the vertical Y-axis.

    Convention (matching Ego3D-Bench):
    - X: right (+), left (-)
    - Y: up (+), down (-)  [camera image y points down in pixel space]
    - Z: forward (+), backward (-)
    - Positive yaw rotates towards left (`left_45` = +45 deg), negative towards right.
    """
    theta = math.radians(view_angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return [
        [c, 0.0, -s],
        [0.0, 1.0, 0.0],
        [s, 0.0, c],
    ]


def _normalize_intrinsic(raw_k: List[List[float]]) -> List[List[float]]:
    """Normalize 3x4 or 3x3 intrinsic matrix into a clean 3x3 list."""
    arr = np.asarray(raw_k, dtype=np.float64)
    if arr.shape == (3, 4):
        arr = arr[:, :3]
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 or 3x4 intrinsic matrix, got {arr.shape}")
    return arr.tolist()


def scale_intrinsics(
    intrinsic: List[List[float]],
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> List[List[float]]:
    """Scale pinhole intrinsics when resizing an image from (W0, H0) to (W1, H1)."""
    w0, h0 = source_size
    w1, h1 = target_size
    if w0 <= 0 or h0 <= 0:
        raise ValueError(f"Invalid source_size {source_size}")
    sx = float(w1) / float(w0)
    sy = float(h1) / float(h0)
    k = [list(row) for row in intrinsic]
    k[0][0] *= sx
    k[0][2] *= sx
    k[1][1] *= sy
    k[1][2] *= sy
    return k


def get_rig_preset(
    rig_name: str = "synthetic_rig",
    est_rt: bool = False,
    image_size: Optional[Tuple[int, int]] = None,
) -> Dict[str, CameraCalibration]:
    """Return calibrated camera views for supported multi-view rigs.

    Supported rigs: `synthetic_rig`, `nuscenes`, `waymo`, `argoverse`.
    """
    name = rig_name.lower()
    if name == "synthetic_rig":
        w, h = image_size or (640, 384)
        fx = fy = 420.0 * (w / 640.0)
        cx, cy = w / 2.0, h / 2.0
        k = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
        specs = [
            ("Front_Left", 35.0, [-0.45, 0.0, -0.10]),
            ("Front", 0.0, [0.0, 0.0, 0.0]),
            ("Front_Right", -35.0, [0.45, 0.0, -0.10]),
        ]
        return {
            vid: CameraCalibration(
                view_id=vid,
                intrinsic=[list(r) for r in k],
                rotation=estimate_rt(angle),
                translation=trans,
                image_width=w,
                image_height=h,
            )
            for vid, angle, trans in specs
        }

    if name == "nuscenes":
        base_w, base_h = 1600, 900
        theta1 = math.radians(55.0)
        theta2 = math.radians(110.0)
        raw_cams = {
            "Front_Left": (
                [-0.5, 0.0, -0.15] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(45.0)
                if est_rt
                else [
                    [math.cos(theta1), 0.0, -math.sin(theta1)],
                    [0.0, 1.0, 0.0],
                    [math.sin(theta1), 0.0, math.cos(theta1)],
                ],
                [[1272.5979, 0.0, 826.6155], [0.0, 1272.5979, 479.7517], [0.0, 0.0, 1.0]],
            ),
            "Front": (
                [0.0, 0.0, 0.0],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[1266.4172, 0.0, 816.2670], [0.0, 1266.4172, 491.5071], [0.0, 0.0, 1.0]],
            ),
            "Front_Right": (
                [0.5, 0.0, -0.15] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-45.0)
                if est_rt
                else [
                    [math.cos(theta1), 0.0, math.sin(theta1)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(theta1), 0.0, math.cos(theta1)],
                ],
                [[1260.8474, 0.0, 807.9682], [0.0, 1260.8474, 495.3344], [0.0, 0.0, 1.0]],
            ),
            "Back_Right": (
                [0.5, 0.0, -0.7] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-135.0)
                if est_rt
                else [
                    [math.cos(theta2), 0.0, math.sin(theta2)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(theta2), 0.0, math.cos(theta2)],
                ],
                [[1259.5137, 0.0, 807.2529], [0.0, 1259.5137, 501.1958], [0.0, 0.0, 1.0]],
            ),
            "Back": (
                [0.0, 0.0, -1.7] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-180.0) if est_rt else [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
                [[809.2210, 0.0, 829.2196], [0.0, 809.2210, 481.7784], [0.0, 0.0, 1.0]],
            ),
            "Back_Left": (
                [-0.5, 0.0, -0.7] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(135.0)
                if est_rt
                else [
                    [math.cos(theta2), 0.0, -math.sin(theta2)],
                    [0.0, 1.0, 0.0],
                    [math.sin(theta2), 0.0, math.cos(theta2)],
                ],
                [[1256.7415, 0.0, 792.1126], [0.0, 1256.7415, 492.7757], [0.0, 0.0, 1.0]],
            ),
        }
    elif name == "waymo":
        base_w, base_h = 1920, 1280
        raw_cams = {
            "Front": (
                [0.0, 0.0, 0.0],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[1266.4172, 0.0, 816.2670], [0.0, 1266.4172, 491.5071], [0.0, 0.0, 1.0]],
            ),
            "Front_Left": (
                # Fixed missing-comma upstream literal in Ego3D-Bench utils/cam_info.py
                [-0.11896732, -0.00040229, -0.04630205] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(45.0)
                if est_rt
                else [
                    [0.71697030, -0.00694458, -0.69706913],
                    [0.00467291, 0.99997579, -0.00515598],
                    [0.69708806, 0.00043935, 0.71698539],
                ],
                [[2088.01186, 0.0, 991.347793], [0.0, 2088.01186, 633.073151], [0.0, 0.0, 1.0]],
            ),
            "Front_Right": (
                [0.07287421, -0.00038297, -0.05043296] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-45.0)
                if est_rt
                else [
                    [0.71038679, 0.00572885, 0.70378817],
                    [-0.01006372, 0.99994732, 0.00201848],
                    [-0.70373953, -0.00851663, 0.71040702],
                ],
                [[2071.87719, 0.0, 930.682008], [0.0, 2071.87719, 658.357039], [0.0, 0.0, 1.0]],
            ),
            "Side_Right": (
                [0.09132805, -0.00089907, -0.11567328] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-90.0)
                if est_rt
                else [
                    [-0.01205774, 0.00393158, 0.99991957],
                    [-0.00826293, 0.99995774, -0.00403137],
                    [-0.99989316, -0.00831087, -0.01202474],
                ],
                [[2083.41268, 0.0, 984.348884], [0.0, 2083.41268, 243.580460], [0.0, 0.0, 1.0]],
            ),
            "Side_Left": (
                [-0.14021228, -0.00092238, -0.11068754] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(90.0)
                if est_rt
                else [
                    [0.00648425, 0.00181362, -0.99997733],
                    [0.00880722, 0.99995947, 0.00187070],
                    [0.99994019, -0.00881915, 0.00646802],
                ],
                [[2068.70225, 0.0, 971.749447], [0.0, 2068.70225, 244.661654], [0.0, 0.0, 1.0]],
            ),
        }
    elif name == "argoverse":
        base_w, base_h = 1920, 1200
        raw_cams = {
            "Front": (
                [0.0, 0.0, 0.0],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[1396.4780, 0.0, 973.7884], [0.0, 1396.4780, 596.6618], [0.0, 0.0, 1.0]],
            ),
            "Front_Right": (
                [0.8881, 0.0066, -0.4092] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-45.0),
                [[1389.4821, 0.0, 960.0522], [0.0, 1389.4821, 611.7776], [0.0, 0.0, 1.0]],
            ),
            "Front_Left": (
                [-0.8903, 0.0084, -0.4084] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(45.0),
                [[1394.0385, 0.0, 947.2067], [0.0, 1394.0385, 612.9345], [0.0, 0.0, 1.0]],
            ),
            "Side_Right": (
                [1.3212, 0.0092, -1.6126] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-90.0),
                [[1395.3217, 0.0, 974.9235], [0.0, 1395.3217, 626.7214], [0.0, 0.0, 1.0]],
            ),
            "Side_Left": (
                [-1.3307, 0.0041, -1.6168] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(90.0),
                [[1392.7535, 0.0, 972.5424], [0.0, 1392.7535, 614.8945], [0.0, 0.0, 1.0]],
            ),
            "Back_Right": (
                [0.7490, 0.0153, -2.4916] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(-135.0),
                [[1392.0734, 0.0, 974.1785], [0.0, 1392.0734, 614.8399], [0.0, 0.0, 1.0]],
            ),
            "Back_Left": (
                [-0.7433, 0.0186, -2.4974] if not est_rt else [0.0, 0.0, 0.0],
                estimate_rt(135.0),
                [[1396.9418, 0.0, 962.1201], [0.0, 1396.9418, 614.2944], [0.0, 0.0, 1.0]],
            ),
        }
    else:
        raise ValueError(f"Unsupported rig preset: {rig_name}")

    target_w, target_h = image_size or (base_w, base_h)
    result: Dict[str, CameraCalibration] = {}
    for vid, (trans, rot, intr) in raw_cams.items():
        k_norm = _normalize_intrinsic(intr)
        if (target_w, target_h) != (base_w, base_h):
            k_norm = scale_intrinsics(k_norm, (base_w, base_h), (target_w, target_h))
        result[vid] = CameraCalibration(
            view_id=vid,
            intrinsic=k_norm,
            rotation=[list(r) for r in rot],
            translation=list(trans),
            image_width=target_w,
            image_height=target_h,
        )
    return result


def load_calibrations_from_json(path: str | Path, validate: bool = True) -> Dict[str, CameraCalibration]:
    """Load per-view CameraCalibration dictionary from a JSON file."""
    from .calib_validator import validate_calibration

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cams = raw.get("cameras", raw)
    result: Dict[str, CameraCalibration] = {}
    for view_id, cfg in cams.items():
        calib = CameraCalibration(
            view_id=view_id,
            intrinsic=_normalize_intrinsic(cfg["intrinsic"]),
            rotation=cfg["rotation"],
            translation=cfg["translation"],
            image_width=int(cfg.get("image_width", 640)),
            image_height=int(cfg.get("image_height", 384)),
        )
        if validate:
            ok, errs = validate_calibration(calib)
            if not ok:
                raise ValueError(f"Invalid calibration for view '{view_id}': {', '.join(errs)}")
        result[view_id] = calib
    return result
