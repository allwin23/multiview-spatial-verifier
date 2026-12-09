"""End-to-end smoke test: synthetic multi-view generation -> consensus pipeline -> triage -> HTML report."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.pipeline import run_pipeline


def test_pipeline_e2e_synthetic(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    generate_dataset(data_dir, num_scenes=4, seed=7)

    result = run_pipeline(
        input_dir=data_dir,
        output_dir=out_dir,
        rig_preset="synthetic_rig",
        backend="lightweight",
    )

    metrics = result["metrics"]
    assert metrics["total_scenes"] == 4
    assert metrics["total_frames"] == 12
    assert metrics["total_candidates"] > 0
    assert 0.0 <= metrics["auto_accept_rate"] <= 1.0

    assert (out_dir / "auto_approved.jsonl").exists()
    assert (out_dir / "review_queue.jsonl").exists()
    assert (out_dir / "triage_summary.json").exists()
    assert (out_dir / "pipeline_metrics.json").exists()
    assert (out_dir / "pipeline_metrics.csv").exists()
    assert (out_dir / "report.html").exists()

    summary = json.loads((out_dir / "triage_summary.json").read_text(encoding="utf-8"))
    assert summary["total_annotations"] == metrics["total_candidates"]
