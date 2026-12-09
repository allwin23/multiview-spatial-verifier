"""Calibrated 3D-to-2D multi-view synthetic scene generator for local verification and benchmarking."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from mv_verifier.calibration import get_rig_preset
from mv_verifier.geometry import calibration_to_pose_matrix
from mv_verifier.schemas import CameraCalibration

# Physical object specs: (width_m, height_m, length_m, BGR color)
OBJECT_SPECS: Dict[str, Tuple[float, float, float, Tuple[int, int, int]]] = {
    "car": (1.85, 1.45, 4.2, (40, 70, 220)),      # vibrant red-orange car
    "truck": (2.45, 2.75, 6.2, (30, 155, 235)),   # amber/orange truck
    "person": (0.65, 1.72, 0.55, (215, 180, 35)), # cyan/teal pedestrian
}


def _project_3d_box_to_2d(
    center_xyz: Tuple[float, float, float],
    dims_whl: Tuple[float, float, float],
    calib: CameraCalibration,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Project a 3D axis-aligned box into camera view; return `(x1, y1, x2, y2, z_cam)` or None."""
    cx, cy, cz = center_xyz
    w, h, l = dims_whl
    hw, hh, hl = w / 2.0, h / 2.0, l / 2.0

    corners = np.array(
        [
            [cx + dx, cy + dy, cz + dz, 1.0]
            for dx in (-hw, hw)
            for dy in (-hh, hh)
            for dz in (-hl, hl)
        ],
        dtype=np.float64,
    )

    ego_to_cam = np.linalg.inv(calibration_to_pose_matrix(calib))
    cam_pts = (ego_to_cam @ corners.T).T  # (8, 4)
    z_vals = cam_pts[:, 2]
    if np.min(z_vals) <= 1.2:
        return None

    k = np.asarray(calib.intrinsic, dtype=np.float64)
    fx, fy, px, py = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    us = (cam_pts[:, 0] * fx / z_vals) + px
    vs = (cam_pts[:, 1] * fy / z_vals) + py

    x1 = max(0.0, float(np.min(us)))
    y1 = max(0.0, float(np.min(vs)))
    x2 = min(float(calib.image_width - 1), float(np.max(us)))
    y2 = min(float(calib.image_height - 1), float(np.max(vs)))

    if (x2 - x1) < 16.0 or (y2 - y1) < 16.0:
        return None
    # Require center projection reasonably inside image
    center_cam = ego_to_cam @ np.array([cx, cy, cz, 1.0], dtype=np.float64)
    cu = (center_cam[0] * fx / center_cam[2]) + px
    cv = (center_cam[1] * fy / center_cam[2]) + py
    if not (10.0 <= cu <= calib.image_width - 10.0 and 10.0 <= cv <= calib.image_height - 10.0):
        return None

    return (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), float(center_cam[2]))


def _draw_background(w: int, h: int, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Render muted neutral sky/road background and base depth map."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.45)
    # Neutral low-saturation sky & asphalt so foreground objects stand out cleanly
    sky_val = rng.randint(195, 220)
    road_val = rng.randint(70, 95)
    img[:horizon, :] = (sky_val, sky_val - 4, sky_val - 8)
    img[horizon:, :] = (road_val, road_val, road_val)
    # Lane divider dashes (neutral white/gray)
    for y in range(horizon + 12, h, 36):
        cv2.line(img, (w // 2, y), (w // 2, min(h - 1, y + 16)), (185, 185, 185), 2)

    depth = np.full((h, w), 65.0, dtype=np.float32)
    for y in range(horizon, h):
        frac = max(0.02, (y - horizon) / float(max(1, h - horizon)))
        depth[y, :] = np.clip(3.2 / frac, 2.0, 60.0)
    return img, depth


def _draw_object(
    img: np.ndarray,
    depth: np.ndarray,
    label: str,
    box: Tuple[float, float, float, float],
    z_cam: float,
    color: Tuple[int, int, int],
) -> None:
    """Draw a visually structured object (body + cabin/head + wheels) and stamp depth."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    bw = max(4, x2 - x1)
    bh = max(4, y2 - y1)

    if label in ("car", "truck"):
        # Lower chassis
        body_y1 = y1 + int(0.32 * bh)
        cv2.rectangle(img, (x1, body_y1), (x2, y2 - max(2, bh // 10)), color, -1)
        # Upper cabin
        cab_x1 = x1 + int(0.15 * bw)
        cab_x2 = x2 - int(0.15 * bw)
        cab_color = (min(255, color[0] + 30), min(255, color[1] + 30), min(255, color[2] + 20))
        cv2.rectangle(img, (cab_x1, y1), (cab_x2, body_y1 + 2), cab_color, -1)
        # Windshield highlight (low contrast dark tint)
        cv2.rectangle(img, (cab_x1 + 3, y1 + 3), (cab_x2 - 3, body_y1 - 2), (45, 55, 65), -1)
        # Wheels
        wr = max(2, bh // 9)
        cv2.circle(img, (x1 + bw // 5, y2 - wr), wr, (25, 25, 25), -1)
        cv2.circle(img, (x2 - bw // 5, y2 - wr), wr, (25, 25, 25), -1)
    else:
        # Pedestrian torso + head
        head_r = max(3, min(bw // 3, bh // 7))
        cx = (x1 + x2) // 2
        cv2.circle(img, (cx, y1 + head_r + 1), head_r, color, -1)
        cv2.rectangle(img, (x1 + bw // 6, y1 + 2 * head_r), (x2 - bw // 6, y2), color, -1)

    depth[max(0, y1) : min(depth.shape[0], y2), max(0, x1) : min(depth.shape[1], x2)] = float(z_cam)


def generate_dataset(
    output_dir: str | Path,
    num_scenes: int = 18,
    image_size: Tuple[int, int] = (640, 384),
    seed: int = 42,
) -> Path:
    """Generate `num_scenes` calibrated 3-view synthetic scenes with GT boxes & depth maps."""
    rng = random.Random(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    calibs = get_rig_preset("synthetic_rig", image_size=image_size)
    manifest_scenes: List[Dict] = []

    classes = list(OBJECT_SPECS.keys())
    for s_idx in range(num_scenes):
        scene_id = f"scene_{s_idx:03d}"
        scene_dir = out / scene_id
        depth_dir = scene_dir / "depth"
        scene_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)

        # Sample 3 to 5 non-overlapping 3D objects in ego space
        num_objs = rng.randint(3, 5)
        objects_3d: List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], Tuple[int, int, int]]] = []
        for _ in range(num_objs * 4):
            if len(objects_3d) >= num_objs:
                break
            cls_name = rng.choice(classes)
            w_m, h_m, l_m, base_col = OBJECT_SPECS[cls_name]
            cz = rng.uniform(7.5, 19.5)
            # Spread objects across front & overlapping side fields
            cx = rng.uniform(-7.0, 7.0)
            # Ground plane sits around Y = +1.2m (camera height ~1.5m looking forward)
            cy = 1.35 - (h_m / 2.0)
            # Enforce minimum 3D spacing so boxes don't overlap heavily in 2D
            if any(math.hypot(cx - ox, cz - oz) < 4.2 for _, (ox, _, oz), _, _ in objects_3d):
                continue
            jitter_col = tuple(
                int(max(10, min(250, c + rng.randint(-15, 15)))) for c in base_col
            )
            objects_3d.append((cls_name, (cx, cy, cz), (w_m, h_m, l_m), jitter_col))

        views_manifest: List[Dict] = []
        for view_id, calib in calibs.items():
            img, depth = _draw_background(image_size[0], image_size[1], rng)
            projected_items = []
            for cls_name, center_xyz, dims_whl, col in objects_3d:
                proj = _project_3d_box_to_2d(center_xyz, dims_whl, calib)
                if proj is not None:
                    x1, y1, x2, y2, z_cam = proj
                    projected_items.append((z_cam, cls_name, (x1, y1, x2, y2), center_xyz, col))

            # Painter's algorithm (far to near)
            projected_items.sort(key=lambda item: item[0], reverse=True)
            gt_list: List[Dict] = []
            for z_cam, cls_name, box, center_xyz, col in projected_items:
                _draw_object(img, depth, cls_name, box, z_cam, col)
                gt_list.append(
                    {
                        "label": cls_name,
                        "x1": box[0],
                        "y1": box[1],
                        "x2": box[2],
                        "y2": box[3],
                        "center_3d": [round(v, 3) for v in center_xyz],
                    }
                )

            img_rel = f"{scene_id}/{view_id}.png"
            depth_rel = f"{scene_id}/depth/{view_id}.npy"
            cv2.imwrite(str(out / img_rel), img)
            np.save(str(out / depth_rel), depth)

            views_manifest.append(
                {
                    "view_id": view_id,
                    "image_path": img_rel,
                    "depth_path": depth_rel,
                    "ground_truth": gt_list,
                }
            )

        manifest_scenes.append(
            {
                "scene_id": scene_id,
                "rig_preset": "synthetic_rig",
                "calibration": {vid: cal.to_dict() for vid, cal in calibs.items()},
                "views": views_manifest,
            }
        )

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps({"scenes": manifest_scenes}, indent=2), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate calibrated multi-view synthetic scenes.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-scenes", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = generate_dataset(args.output_dir, num_scenes=args.num_scenes, seed=args.seed)
    print(f"Generated calibrated multi-view dataset at {manifest}")


if __name__ == "__main__":
    main()
