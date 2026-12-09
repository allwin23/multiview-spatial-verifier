"""Phase 3 tests: active learning budget selection, human review resolution, error slicing, drift, and dHash dedup."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from mv_verifier.active_learning import select_active_learning_batch
from mv_verifier.calibration import get_rig_preset
from mv_verifier.dedup import compute_dhash, find_near_duplicate_frames, hamming_distance
from mv_verifier.drift import compute_dataset_profile, detect_drift
from mv_verifier.error_analysis import analyze_errors_sliced
from mv_verifier.review_ops import apply_review_decisions
from mv_verifier.schemas import SceneFrame


def test_active_learning_budget_enforces_scene_diversity(tmp_path: Path):
    q = tmp_path / "review_queue.jsonl"
    items = [
        {
            "scene_id": "s1",
            "view_id": f"v{i}",
            "dispute_reasons": ["label_conflict:car_vs_truck"],
            "annotation": {"annotation_id": f"a{i}", "consensus_score": 0.25, "primary_conf": 0.9, "vlm_conf": 0.2},
        }
        for i in range(5)
    ] + [
        {
            "scene_id": "s2",
            "view_id": "Front",
            "dispute_reasons": ["cross_view_3d_mismatch"],
            "annotation": {"annotation_id": "b1", "consensus_score": 0.55, "primary_conf": 0.7, "vlm_conf": 0.7},
        }
    ]
    q.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    selected = select_active_learning_batch(q, budget=3, max_per_scene=2)
    assert len(selected) == 3
    s1_count = sum(1 for x in selected if x["scene_id"] == "s1")
    assert s1_count == 2
    assert any(x["scene_id"] == "s2" for x in selected)


def test_review_ops_merge_and_hard_negatives(tmp_path: Path):
    q = tmp_path / "review_queue.jsonl"
    auto = tmp_path / "auto.jsonl"
    auto.write_text(json.dumps({"scene_id": "s0", "view_id": "Front", "label": "car"}) + "\n", encoding="utf-8")

    q_items = [
        {"scene_id": "s1", "view_id": "Front", "image_path": "f1.png", "annotation": {"annotation_id": "id1", "label": "car", "x1": 10, "y1": 10, "x2": 50, "y2": 50}},
        {"scene_id": "s1", "view_id": "Front", "image_path": "f1.png", "annotation": {"annotation_id": "id2", "label": "car", "x1": 80, "y1": 80, "x2": 120, "y2": 120}},
        {"scene_id": "s2", "view_id": "Front", "image_path": "f2.png", "annotation": {"annotation_id": "id3", "label": "person", "x1": 20, "y1": 20, "x2": 40, "y2": 80}},
    ]
    q.write_text("\n".join(json.dumps(x) for x in q_items) + "\n", encoding="utf-8")

    audit = apply_review_decisions(
        q,
        decisions=[
            {"annotation_id": "id1", "action": "relabel", "new_label": "truck"},
            {"annotation_id": "id2", "action": "reject"},
        ],
        output_dir=tmp_path / "out",
        auto_approved_jsonl=auto,
    )
    assert audit["merged_total"] == 2
    assert audit["hard_negatives_total"] == 1
    assert audit["remaining_total"] == 1
    assert len(audit["checksums_sha256"]["verified_merged.jsonl"]) == 64


def test_error_analysis_and_drift_detection():
    preds = {("s1", "Front"): [{"label": "car", "x1": 10, "y1": 10, "x2": 50, "y2": 50, "conf": 0.9}]}
    gts = {
        ("s1", "Front"): [
            {"label": "car", "x1": 10, "y1": 10, "x2": 50, "y2": 50, "center_3d": [0, 0, 8.0]},
            {"label": "person", "x1": 100, "y1": 100, "x2": 120, "y2": 150, "center_3d": [2, 0, 24.0]},
        ]
    }
    sliced = analyze_errors_sliced(preds, gts)
    assert sliced["by_depth_bucket"]["near_0_10m"]["recall"] == 1.0
    assert sliced["by_depth_bucket"]["far_20m_plus"]["recall"] == 0.0

    ref = compute_dataset_profile([{"label": "car", "depth_m": 8.0} for _ in range(10)])
    cur = compute_dataset_profile([{"label": "truck", "depth_m": 28.0} for _ in range(10)])
    drift = detect_drift(ref, cur, psi_threshold=0.25)
    assert drift["drift_detected"] is True
    assert len(drift["alerts"]) == 2


def test_dhash_detects_cross_scene_duplicate(tmp_path: Path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    im = Image.new("RGB", (64, 64), (100, 110, 120))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 40, 40], fill=(220, 40, 40))
    im.save(img1)
    im.save(img2)

    assert hamming_distance(compute_dhash(img1), compute_dhash(img2)) == 0
    cal = get_rig_preset("synthetic_rig")["Front"]
    dups = find_near_duplicate_frames(
        {
            "scene_a": [SceneFrame("scene_a", "Front", str(img1), cal)],
            "scene_b": [SceneFrame("scene_b", "Front", str(img2), cal)],
        }
    )
    assert len(dups) == 1
