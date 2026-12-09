"""Unit tests for 2D dual consensus (adapted from evren) and 3D cross-view verification."""

from mv_verifier.calibration import get_rig_preset
from mv_verifier.consensus import (
    ConsensusConfig,
    box_iou,
    filter_dual_consensus,
    filter_missing_non_overlapping,
    verify_multiview_scene,
)
from mv_verifier.geometry import project_world_to_view
from mv_verifier.schemas import Detection2D, Detection3D


def test_dual_consensus_agreement():
    t = [{"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5, "conf": 0.82, "label": "car"}]
    v = [{"x1": 0.11, "y1": 0.11, "x2": 0.49, "y2": 0.51, "conf": 0.64, "label": "car"}]
    res = filter_dual_consensus(t, v, min_iou=0.5, min_teacher_conf=0.5, min_vlm_conf=0.3)
    assert len(res) == 1
    assert res[0]["vlm_conf"] == 0.64


def test_missing_non_overlapping():
    cands = [{"x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.3}, {"x1": 0.6, "y1": 0.6, "x2": 0.8, "y2": 0.8}]
    existing = [(0.1, 0.1, 0.3, 0.3)]
    kept = filter_missing_non_overlapping(cands, existing, max_existing_iou=0.15)
    assert len(kept) == 1 and kept[0]["x1"] == 0.6


def test_box_iou_edge_cases():
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_multiview_3d_consensus_auto_approves_consistent_object():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    world_pt = (1.2, 0.6, 12.0)

    # Project world_pt into Front and Front_Right (both see x=+1.2, z=12)
    p_front = project_world_to_view(world_pt, calibs["Front"])
    p_right = project_world_to_view(world_pt, calibs["Front_Right"])
    assert p_front is not None and p_right is not None

    uf, vf, zf = p_front
    ur, vr, zr = p_right

    prim_front = Detection3D(
        detection=Detection2D("s1", "Front", "car", uf - 30, vf - 20, uf + 30, vf + 20, 0.88, "primary"),
        center_3d=world_pt,
        depth_m=zf,
        width_m=1.8,
        height_m=1.4,
    )
    prim_right = Detection3D(
        detection=Detection2D("s1", "Front_Right", "car", ur - 30, vr - 20, ur + 30, vr + 20, 0.85, "primary"),
        center_3d=(1.35, 0.6, 12.1),
        depth_m=zr,
        width_m=1.8,
        height_m=1.4,
    )
    vlm_front = Detection3D(
        detection=Detection2D("s1", "Front", "car", uf - 29, vf - 19, uf + 29, vf + 19, 0.80, "vlm"),
        center_3d=world_pt,
        depth_m=zf,
        width_m=1.8,
        height_m=1.4,
    )
    vlm_right = Detection3D(
        detection=Detection2D("s1", "Front_Right", "car", ur - 28, vr - 20, ur + 28, vr + 20, 0.78, "vlm"),
        center_3d=(1.35, 0.6, 12.1),
        depth_m=zr,
        width_m=1.8,
        height_m=1.4,
    )

    verified = verify_multiview_scene(
        scene_id="s1",
        primary_dets_3d={"Front": [prim_front], "Front_Right": [prim_right], "Front_Left": []},
        vlm_dets_3d={"Front": [vlm_front], "Front_Right": [vlm_right], "Front_Left": []},
        calibrations=calibs,
        config=ConsensusConfig(),
    )
    front_items = [a for a in verified if a.view_id == "Front"]
    assert len(front_items) == 1
    assert front_items[0].status == "auto_approved"
    assert front_items[0].cross_view_matches >= 1


def test_multiview_flags_hallucination_missing_in_overlapping_view():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    world_pt = (1.5, 0.6, 11.0)
    p_front = project_world_to_view(world_pt, calibs["Front"])
    assert p_front is not None
    uf, vf, zf = p_front

    # Both 2D models fire on a hallucination in Front, but Front_Right sees nothing at world_pt!
    prim_front = Detection3D(
        detection=Detection2D("s1", "Front", "car", uf - 30, vf - 20, uf + 30, vf + 20, 0.85, "primary"),
        center_3d=world_pt,
        depth_m=zf,
        width_m=1.8,
        height_m=1.4,
    )
    vlm_front = Detection3D(
        detection=Detection2D("s1", "Front", "car", uf - 30, vf - 20, uf + 30, vf + 20, 0.75, "vlm"),
        center_3d=world_pt,
        depth_m=zf,
        width_m=1.8,
        height_m=1.4,
    )
    verified = verify_multiview_scene(
        scene_id="s1",
        primary_dets_3d={"Front": [prim_front], "Front_Right": [], "Front_Left": []},
        vlm_dets_3d={"Front": [vlm_front], "Front_Right": [], "Front_Left": []},
        calibrations=calibs,
        config=ConsensusConfig(),
    )
    assert verified[0].status == "review_required"
    assert "cross_view_3d_mismatch" in verified[0].dispute_reasons
