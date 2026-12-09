"""Tests for camera calibration presets, 3D unprojection, and world-to-view reprojection."""

import numpy as np
import torch

from mv_verifier.calibration import get_rig_preset
from mv_verifier.geometry import (
    calibration_to_pose_matrix,
    is_physically_plausible,
    lift_detection_to_3d,
    project_world_to_view,
    unproject_depth_map,
    unproject_pixel,
)
from mv_verifier.schemas import Detection2D, Detection3D


def test_rig_presets_valid_shapes():
    for preset_name in ("synthetic_rig", "nuscenes", "waymo", "argoverse"):
        cams = get_rig_preset(preset_name)
        assert len(cams) >= 3
        for calib in cams.values():
            assert len(calib.intrinsic) == 3 and len(calib.intrinsic[0]) == 3
            assert len(calib.rotation) == 3 and len(calib.translation) == 3


def test_unproject_and_reproject_roundtrip():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    for vid, calib in calibs.items():
        u, v, z = 320.0, 210.0, 14.5
        world = unproject_pixel(u, v, z, calib)
        proj = project_world_to_view(world, calib)
        assert proj is not None, f"Failed reprojection for {vid}"
        u_rec, v_rec, z_rec = proj
        assert abs(u_rec - u) < 1e-4
        assert abs(v_rec - v) < 1e-4
        assert abs(z_rec - z) < 1e-4


def test_vectorized_unproject_depth_map():
    calibs = get_rig_preset("synthetic_rig", image_size=(64, 48))
    views = list(calibs.values())
    ks = torch.tensor([c.intrinsic for c in views], dtype=torch.float32)
    poses = torch.tensor(np.stack([calibration_to_pose_matrix(c) for c in views]), dtype=torch.float32)
    depths = torch.full((len(views), 48, 64), 10.0, dtype=torch.float32)

    pts = unproject_depth_map(ks, poses, depths)
    assert pts.shape == (len(views), 48, 64, 3)
    # Front camera center pixel (32, 24) should unproject to ~(0, 0, 10)
    front_idx = [c.view_id for c in views].index("Front")
    center_xyz = pts[front_idx, 24, 32]
    assert torch.allclose(center_xyz, torch.tensor([0.0, 0.0, 10.0]), atol=1e-3)


def test_physical_plausibility_flags_giant_car_outlier():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    depth = np.full((384, 640), 50.0, dtype=np.float32)
    det = Detection2D("s1", "Front", "car", 100.0, 100.0, 300.0, 260.0, 0.9)
    det3d = lift_detection_to_3d(det, depth, calibs["Front"])
    ok, reason = is_physically_plausible(det3d)
    assert not ok
    assert reason is not None and reason.startswith("implausible_size")
