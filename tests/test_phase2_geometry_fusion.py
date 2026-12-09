"""Phase 2 tests: 3D cross-view fusion, BEV NMS, ray error, depth scale calibration, COCO/YOLO export, Ego3D adapter."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from mv_verifier.calibration import get_rig_preset
from mv_verifier.depth_calibration import estimate_ground_plane_depth_scale
from mv_verifier.ego3d_adapter import load_ego3d_bench_samples
from mv_verifier.exporters import export_to_coco, export_to_yolo
from mv_verifier.fusion import bev_nms, fuse_multiview_objects
from mv_verifier.geometry import compute_ray_to_point_distance, project_world_to_view
from mv_verifier.schemas import Detection2D, FusedObject3D, VerifiedAnnotation


def test_ray_error_and_multiview_fusion():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    world_pt = (0.8, 0.5, 11.0)
    pf = project_world_to_view(world_pt, calibs["Front"])
    pr = project_world_to_view(world_pt, calibs["Front_Right"])
    assert pf is not None and pr is not None

    ann_f = VerifiedAnnotation(
        "s1", "Front", "car", pf[0] - 25, pf[1] - 18, pf[0] + 25, pf[1] + 18,
        0.9, 0.85, 0.92, world_pt, pf[2], 1.8, 1.4, 1.0, 1, 0.88, "auto_approved"
    )
    ann_r = VerifiedAnnotation(
        "s1", "Front_Right", "car", pr[0] - 25, pr[1] - 18, pr[0] + 25, pr[1] + 18,
        0.86, 0.82, 0.90, (0.9, 0.5, 11.1), pr[2], 1.8, 1.4, 1.0, 1, 0.85, "auto_approved"
    )

    # Ray error from Front camera to exact world_pt must be tiny
    det = Detection2D("s1", "Front", "car", ann_f.x1, ann_f.y1, ann_f.x2, ann_f.y2, 0.9)
    assert compute_ray_to_point_distance(det, world_pt, calibs["Front"]) < 0.05

    fused = fuse_multiview_objects("s1", [ann_f, ann_r], calibs, max_cluster_dist_m=2.0)
    assert len(fused) == 1
    assert fused[0].supporting_views == ["Front", "Front_Right"]
    assert fused[0].mean_ray_error_m < 0.2


def test_bev_nms_suppresses_nearby_duplicate():
    o1 = FusedObject3D("a", "s1", "car", (1.0, 0.5, 10.0), 1.8, 1.4, 0.9, ["Front"])
    o2 = FusedObject3D("b", "s1", "car", (1.4, 0.5, 10.3), 1.8, 1.4, 0.7, ["Front_Right"])
    o3 = FusedObject3D("c", "s1", "car", (6.0, 0.5, 15.0), 1.8, 1.4, 0.8, ["Front_Right"])
    kept = bev_nms([o1, o2, o3], min_center_dist_m=1.8)
    assert [k.object_id for k in kept] == ["a", "c"]


def test_ground_plane_depth_scale_recovers_alpha():
    calibs = get_rig_preset("synthetic_rig", image_size=(320, 192))
    calib = calibs["Front"]
    h, w = calib.image_height, calib.image_width
    cy = calib.intrinsic[1][2]
    fy = calib.intrinsic[1][1]

    # Construct true metric depth for ground plane y_cam = 1.35m, then scale by 1/0.8
    true_depth = np.full((h, w), 30.0, dtype=np.float32)
    for y in range(int(h * 0.65), h):
        true_depth[y, :] = max(1.6, (1.35 * fy) / max(1.0, y - cy))
    unscaled_pred = true_depth / 0.80

    scale, n_used = estimate_ground_plane_depth_scale(unscaled_pred, calib, expected_cam_height_m=1.35)
    assert n_used > 100
    assert abs(scale - 0.80) < 0.03


def test_coco_and_yolo_exporters(tmp_path: Path):
    jsonl = tmp_path / "auto_approved.jsonl"
    jsonl.write_text(
        json.dumps({
            "scene_id": "scene_000", "view_id": "Front", "label": "car",
            "x1": 100.0, "y1": 120.0, "x2": 220.0, "y2": 200.0,
            "consensus_score": 0.91, "center_3d": [0.0, 0.5, 10.0],
            "image_path": "scene_000/Front.png", "image_width": 640, "image_height": 384,
        }) + "\n",
        encoding="utf-8",
    )
    coco_out = tmp_path / "coco.json"
    res = export_to_coco(jsonl, coco_out)
    assert res["annotations"] == 1
    coco = json.loads(coco_out.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 1 and len(coco["annotations"]) == 1

    yolo_dir = tmp_path / "yolo"
    y_res = export_to_yolo(jsonl, yolo_dir)
    assert y_res["files_written"] == 1
    assert (yolo_dir / "classes.txt").exists()
    assert (yolo_dir / "labels" / "scene_000__Front.txt").exists()


def test_ego3d_bench_adapter(tmp_path: Path):
    img_root = tmp_path / "Ego3D-Bench" / "images"
    img_root.mkdir(parents=True)
    for name in ("fl.jpg", "f.jpg", "fr.jpg"):
        Image.new("RGB", (640, 360), color=(80, 90, 100)).save(img_root / name)

    sample = {
        "id": "ego_001",
        "source": "nuscenes",
        "images": {"Front_Left": "fl.jpg", "Front": "f.jpg", "Front_Right": "fr.jpg"},
    }
    scenes = load_ego3d_bench_samples([sample], image_root=img_root)
    assert "ego_001" in scenes
    assert [f.view_id for f in scenes["ego_001"]] == ["Front_Left", "Front", "Front_Right"]
