"""Smoke test for scene-grouped PyTorch fine-tuning, checkpointing, and before/after evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.pipeline import run_pipeline
from mv_verifier.train_finetune import run_finetuning


def test_train_finetune_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    pipe_dir = tmp_path / "pipe"
    train_dir = tmp_path / "train"

    generate_dataset(data_dir, num_scenes=6, seed=11)
    run_pipeline(input_dir=data_dir, output_dir=pipe_dir, rig_preset="synthetic_rig", backend="lightweight")

    report = run_finetuning(
        input_dir=data_dir,
        output_dir=train_dir,
        auto_approved_jsonl=pipe_dir / "auto_approved.jsonl",
        rig_preset="synthetic_rig",
        device_str="cpu",
        epochs=1,
        batch_size=2,
        seed=11,
    )

    assert (train_dir / "best_detector.pt").exists()
    assert (train_dir / "last_detector.pt").exists()
    assert (train_dir / "training_metrics.json").exists()
    assert (train_dir / "training_metrics.csv").exists()
    assert "mAP_50" in report["test_before"]
    assert "mAP_50" in report["test_after"]
    assert "p95_ms" in report["test_after"]
