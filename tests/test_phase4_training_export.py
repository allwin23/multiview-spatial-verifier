"""Phase 4 tests: SSDLite architecture, detection augmentations, ECE calibration, TorchScript export, and profiler."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.augmentations import DetectionTransform, apply_motion_blur_tensor, apply_occlusion_tensor, random_horizontal_flip
from mv_verifier.calibration_eval import compute_ece, find_optimal_conf_threshold
from mv_verifier.detectors import DEFAULT_CLASSES, build_compact_detector
from mv_verifier.export_model import export_to_torchscript
from mv_verifier.pipeline import run_pipeline
from mv_verifier.profiler import profile_model_latency
from mv_verifier.train_finetune import run_finetuning


def test_ssdlite_build_and_profiler():
    model = build_compact_detector(num_classes=len(DEFAULT_CLASSES), pretrained_backbone=False, arch="ssdlite_mobilenet")
    stats = profile_model_latency(model, image_size=(320, 320), device="cpu", warmup_iters=1, measure_iters=3)
    assert stats["p50_ms"] > 0.0
    assert stats["fps"] > 0.0


def test_augmentations_flip_and_corruptions():
    img = torch.rand(3, 100, 200)
    target = {"boxes": torch.tensor([[10.0, 20.0, 50.0, 80.0]]), "labels": torch.tensor([1])}
    flipped, new_t = random_horizontal_flip(img, target, p=1.0)
    assert flipped.shape == img.shape
    # [10, 50] on width=200 flips to [150, 190]
    assert torch.allclose(new_t["boxes"][0], torch.tensor([150.0, 20.0, 190.0, 80.0]))

    blurred = apply_motion_blur_tensor(img, degree=5, angle=15.0)
    assert blurred.shape == img.shape
    occluded = apply_occlusion_tensor(img, occlusion_percent=10.0)
    assert occluded.shape == img.shape

    tf = DetectionTransform(flip_prob=0.5, jitter=0.1, robust_aug=True)
    out_img, out_t = tf(img, target)
    assert out_img.shape == img.shape
    assert out_t["boxes"].shape == target["boxes"].shape


def test_ece_and_threshold_sweep():
    preds = {
        ("s1", "Front"): [
            {"label": "car", "x1": 10, "y1": 10, "x2": 60, "y2": 60, "conf": 0.9},
            {"label": "car", "x1": 150, "y1": 150, "x2": 200, "y2": 200, "conf": 0.25},
        ]
    }
    gts = {("s1", "Front"): [{"label": "car", "x1": 10, "y1": 10, "x2": 60, "y2": 60}]}
    ece = compute_ece(preds, gts)
    assert 0.0 <= ece["ece"] <= 1.0
    best = find_optimal_conf_threshold(preds, gts)
    assert best["optimal_conf_threshold"] >= 0.30
    assert best["f1"] == 1.0


def test_finetune_enhanced_and_torchscript_export(tmp_path: Path):
    data_dir = tmp_path / "data"
    pipe_dir = tmp_path / "pipe"
    train_dir = tmp_path / "train"
    generate_dataset(data_dir, num_scenes=6, seed=19)
    run_pipeline(input_dir=data_dir, output_dir=pipe_dir, rig_preset="synthetic_rig", backend="lightweight")

    report = run_finetuning(
        input_dir=data_dir,
        output_dir=train_dir,
        auto_approved_jsonl=pipe_dir / "auto_approved.jsonl",
        epochs=1,
        batch_size=2,
        grad_accum_steps=2,
        robust_aug=True,
        seed=19,
    )
    assert "test_ece" in report
    assert "val_threshold_tuning" in report
    assert "by_view" in report["test_error_slices"]

    ts_res = export_to_torchscript(
        checkpoint_path=report["checkpoints"]["best"],
        output_path=train_dir / "model_scripted.pt",
        verify_parity=True,
    )
    assert Path(ts_res["torchscript_path"]).exists()
    assert ts_res["parity_verified"] is True
