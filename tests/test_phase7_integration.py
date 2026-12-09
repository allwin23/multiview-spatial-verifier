"""Integration tests for consensus filtering, hard-negatives, robustness training report, and new API/CLI endpoints."""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.api import app
from mv_verifier.cli import main as cli_main
from mv_verifier.dataset import build_datasets_from_verified_and_gt, summarize_class_distribution
from mv_verifier.ingest import load_scenes
from mv_verifier.pipeline import run_pipeline
from mv_verifier.train_finetune import run_finetuning


def test_min_consensus_score_and_hard_negative_filtering(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_dataset(data_dir, num_scenes=4, seed=21)
    scenes = load_scenes(data_dir)

    s0 = sorted(scenes.keys())[0]
    f0 = scenes[s0][0]
    auto = tmp_path / "auto.jsonl"
    auto.write_text(
        "\n".join(
            [
                json.dumps({"scene_id": s0, "view_id": f0.view_id, "label": "car", "x1": 10, "y1": 10, "x2": 60, "y2": 60, "consensus_score": 0.90}),
                json.dumps({"scene_id": s0, "view_id": f0.view_id, "label": "car", "x1": 100, "y1": 100, "x2": 160, "y2": 160, "consensus_score": 0.45}),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    hn = tmp_path / "hard_neg.jsonl"
    hn.write_text(
        json.dumps({"scene_id": s0, "view_id": f0.view_id, "box": [10, 10, 60, 60]}) + "\n",
        encoding="utf-8",
    )
    datasets, _ = build_datasets_from_verified_and_gt(
        scenes, auto, min_consensus_score=0.70, hard_negatives_jsonl=hn
    )
    dist = summarize_class_distribution(datasets["train"])
    assert isinstance(dist, dict)


def test_train_with_robustness_and_new_api_cli(tmp_path: Path):
    data_dir = tmp_path / "data"
    pipe_dir = tmp_path / "pipe"
    train_dir = tmp_path / "train"
    generate_dataset(data_dir, num_scenes=6, seed=33)
    run_pipeline(input_dir=data_dir, output_dir=pipe_dir, rig_preset="synthetic_rig")

    report = run_finetuning(
        input_dir=data_dir,
        output_dir=train_dir,
        auto_approved_jsonl=pipe_dir / "auto_approved.jsonl",
        epochs=1,
        batch_size=2,
        eval_robustness=True,
        seed=33,
    )
    assert report["test_robustness"] is not None
    assert "motion_blur" in report["test_robustness"]

    client = TestClient(app)
    r_coco = client.post(
        "/export/coco",
        params={"input_jsonl": str(pipe_dir / "auto_approved.jsonl"), "output_json": str(tmp_path / "api_coco.json")},
    )
    assert r_coco.status_code == 200
    assert Path(r_coco.json()["output"]).exists()

    r_exp = client.get("/experiments", params={"log_file": str(tmp_path / "missing_exp.jsonl")})
    assert r_exp.status_code == 200
    assert r_exp.json()["count"] == 0

    assert cli_main(["robustness", "--input-dir", str(data_dir), "--checkpoint", report["checkpoints"]["best"]]) == 0
