"""Phase 1 tests: bipartite matching, label canonicalization, box clamping, truncation priors, config & ingest validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from mv_verifier.calibration import get_rig_preset
from mv_verifier.config import PipelineSettings
from mv_verifier.consensus import ConsensusConfig, canonicalize_label, verify_multiview_scene
from mv_verifier.geometry import clamp_box, is_physically_plausible, is_truncated_box, lift_detection_to_3d
from mv_verifier.ingest import load_scenes
from mv_verifier.logging_config import configure_logging
from mv_verifier.schemas import Detection2D, Detection3D


def test_label_canonicalization_merges_synonyms():
    assert canonicalize_label("Pedestrian") == "person"
    assert canonicalize_label("sedan") == "car"
    assert canonicalize_label("lorry") == "truck"
    assert canonicalize_label("cyclist") == "bicycle"


def test_bipartite_matching_prevents_double_claim():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    # Two overlapping primary boxes in Front, only ONE VLM box!
    # Bipartite 1-to-1 assignment must assign the single VLM box to only ONE primary box.
    p1 = Detection3D(Detection2D("s1", "Front", "car", 260, 160, 340, 220, 0.90, "primary"), (0.0, 0.5, 12.0), 12.0, 2.0, 1.5)
    p2 = Detection3D(Detection2D("s1", "Front", "car", 265, 162, 342, 222, 0.75, "primary"), (0.1, 0.5, 12.0), 12.0, 2.0, 1.5)
    v1 = Detection3D(Detection2D("s1", "Front", "car", 260, 160, 340, 220, 0.85, "vlm"), (0.0, 0.5, 12.0), 12.0, 2.0, 1.5)

    res = verify_multiview_scene(
        scene_id="s1",
        primary_dets_3d={"Front": [p1, p2], "Front_Left": [], "Front_Right": []},
        vlm_dets_3d={"Front": [v1], "Front_Left": [], "Front_Right": []},
        calibrations=calibs,
        config=ConsensusConfig(require_cross_view_when_visible=False),
    )
    matched_count = sum(1 for r in res if "vlm_disagreement" not in r.dispute_reasons)
    assert matched_count == 1


def test_clamp_box_and_nan_depth_and_truncation_priors():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    clamped = clamp_box((-20.0, -5.0, 700.0, 400.0), 640, 384)
    assert clamped == (0.0, 0.0, 640.0, 384.0)
    assert is_truncated_box((0.0, 100.0, 80.0, 200.0), 640, 384)

    depth = np.full((384, 640), 12.0, dtype=np.float32)
    depth[150:190, 0:20] = np.nan  # NaN inside box
    det = Detection2D("s1", "Front", "car", -5.0, 150.0, 20.0, 210.0, 0.85)
    det3d = lift_detection_to_3d(det, depth, calibs["Front"])
    assert det3d.truncated is True
    assert np.isfinite(det3d.depth_m)
    ok, reason = is_physically_plausible(det3d)
    assert ok, f"Truncated edge car should remain plausible, got {reason}"


def test_config_and_logging_and_corrupt_image_guard(tmp_path: Path):
    logger = configure_logging(level="DEBUG", json_format=True)
    logger.info("smoke", extra={"scene_id": "s_test"})

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps({"rig_preset": "nuscenes", "consensus": {"min_iou_2d": 0.52}}))
    settings = PipelineSettings.from_json_file(cfg_file)
    assert settings.rig_preset == "nuscenes"
    assert settings.consensus.min_iou_2d == 0.52

    bad_dir = tmp_path / "bad_scenes" / "scene_000"
    bad_dir.mkdir(parents=True)
    (bad_dir / "Front.png").write_bytes(b"not-an-image")
    with pytest.raises(ValueError, match="Corrupt or unreadable image"):
        load_scenes(tmp_path / "bad_scenes")
