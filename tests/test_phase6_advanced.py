"""Phase 6 tests: calibration validation, 3D ATE/F1 metrics, cross-view depth consistency, WBF ensemble, robustness, experiments, CLI."""

import sys
from pathlib import Path

import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.api import app
from mv_verifier.calib_validator import validate_calibration, validate_rig_calibrations
from mv_verifier.calibration import get_rig_preset
from mv_verifier.cli import main as cli_main
from mv_verifier.depth_consistency import check_cross_view_depth_agreement
from mv_verifier.detectors import DEFAULT_CLASSES, build_compact_detector
from mv_verifier.ensemble import wbf_fuse_detections
from mv_verifier.experiments import compare_experiments, load_experiments, log_experiment
from mv_verifier.geometry import project_world_to_view
from mv_verifier.ingest import load_scenes
from mv_verifier.metrics_3d import evaluate_fused_3d
from mv_verifier.pipeline import run_pipeline
from mv_verifier.robustness import evaluate_robustness
from mv_verifier.schemas import CameraCalibration, Detection2D, Detection3D, FusedObject3D, VerifiedAnnotation
from mv_verifier.visualizer import render_annotated_frames
from mv_verifier.dataset import MultiViewDetectionDataset


def test_calibration_validator_detects_bad_rotation():
    for rig in ("synthetic_rig", "nuscenes", "waymo", "argoverse"):
        errs = validate_rig_calibrations(get_rig_preset(rig))
        assert errs == {}, f"Unexpected calibration errors in {rig}: {errs}"

    bad = CameraCalibration(
        view_id="Bad",
        intrinsic=[[-100.0, 0.0, 320.0], [0.0, 100.0, 192.0], [0.0, 0.0, 1.0]],
        rotation=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],  # det = -1!
        translation=[0.0, 0.0, 0.0],
    )
    ok, reasons = validate_calibration(bad)
    assert not ok
    assert any("non_positive_focal" in r for r in reasons)
    assert any("rotation_determinant_invalid" in r for r in reasons)


def test_3d_metrics_and_cross_view_depth_consistency(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_dataset(data_dir, num_scenes=2, seed=31)
    scenes = load_scenes(data_dir, rig_preset="synthetic_rig")

    pipe_res = run_pipeline(input_dir=data_dir, output_dir=tmp_path / "pipe", rig_preset="synthetic_rig")
    assert "metrics_3d" in pipe_res["metrics"]
    assert pipe_res["metrics"]["metrics_3d"]["precision_3d"] >= 0.0

    # Direct check_cross_view_depth_agreement
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    world = (0.8, 0.5, 11.0)
    pf = project_world_to_view(world, calibs["Front"])
    pr = project_world_to_view(world, calibs["Front_Right"])
    assert pf is not None and pr is not None

    d_front = Detection3D(Detection2D("s", "Front", "car", pf[0]-20, pf[1]-15, pf[0]+20, pf[1]+15, 0.9), world, pf[2], 1.8, 1.4)
    d_right = Detection3D(Detection2D("s", "Front_Right", "car", pr[0]-20, pr[1]-15, pr[0]+20, pr[1]+15, 0.85), world, pr[2], 1.8, 1.4)
    chk = check_cross_view_depth_agreement(d_front, {"Front_Right": [d_right]}, calibs)
    assert chk["consistent"] is True
    assert chk["comparisons"] == 1

    # Direct evaluate_fused_3d
    s0 = next(iter(scenes.keys()))
    fused = {s0: [FusedObject3D("f1", s0, "car", scenes[s0][0].ground_truth[0].center_3d, 1.8, 1.4, 0.9, ["Front"])]}
    m3 = evaluate_fused_3d(fused, {s0: scenes[s0]})
    assert m3["tp_3d"] == 1
    assert m3["ate_m"] == 0.0


def test_wbf_ensemble_and_visualizer_and_experiments(tmp_path: Path):
    m1 = [Detection2D("s1", "Front", "car", 100, 100, 200, 180, 0.80, "m1")]
    m2 = [Detection2D("s1", "Front", "sedan", 104, 102, 204, 182, 0.90, "m2")]
    fused = wbf_fuse_detections([m1, m2], weights=[1.0, 2.0])
    assert len(fused) == 1
    assert fused[0].label == "car"
    assert fused[0].source == "wbf_ensemble"

    data_dir = tmp_path / "data"
    generate_dataset(data_dir, num_scenes=1, seed=5)
    scenes = load_scenes(data_dir)
    s0 = next(iter(scenes.keys()))
    flookup = {(s0, f.view_id): f for f in scenes[s0]}
    ann = VerifiedAnnotation(s0, "Front", "car", 100, 100, 200, 180, 0.9, 0.85, 0.9, (0, 0.5, 10), 10.0, 1.8, 1.4, 1.0, 1, 0.88, "auto_approved")
    saved = render_annotated_frames([ann], flookup, tmp_path / "viz")
    assert len(saved) == 1 and Path(saved[0]).exists()

    log_p = tmp_path / "exp.jsonl"
    r_a = log_experiment(log_p, "baseline", {"epochs": 1}, {"mAP_50": 0.2, "f1": 0.1})
    r_b = log_experiment(log_p, "finetuned", {"epochs": 10}, {"mAP_50": 0.7, "f1": 0.68})
    exps = load_experiments(log_p)
    assert len(exps) == 2
    deltas = compare_experiments(r_a, r_b)
    assert deltas["delta_mAP_50"] == 0.5


def test_robustness_eval_and_cli_and_k8s_probes(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_dataset(data_dir, num_scenes=2, seed=42)
    scenes = load_scenes(data_dir)
    samples = [(sid, f.view_id, f.image_path, [g.to_dict() for g in f.ground_truth]) for sid, fs in scenes.items() for f in fs]
    ds = MultiViewDetectionDataset(samples, classes=DEFAULT_CLASSES)
    model = build_compact_detector(len(DEFAULT_CLASSES), pretrained_backbone=False)
    rob = evaluate_robustness(model, ds, DEFAULT_CLASSES, torch.device("cpu"))
    assert "clean" in rob and "motion_blur" in rob and "occlusion_15pct" in rob

    # CLI subcommands
    assert cli_main(["validate-rig", "--rig", "waymo"]) == 0
    assert cli_main(["dedup", "--input-dir", str(data_dir)]) == 0

    client = TestClient(app)
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 200
