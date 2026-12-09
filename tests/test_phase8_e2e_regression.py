"""Final full-system regression test verifying CLI -> Pipeline -> 3D Fusion -> Train -> Export -> API."""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.api import app
from mv_verifier.cli import main as cli_main


def test_full_system_cli_to_api_regression(tmp_path: Path):
    data_dir = tmp_path / "scenes"
    pipe_dir = tmp_path / "pipe"
    train_dir = tmp_path / "train"
    coco_out = tmp_path / "coco.json"
    ts_out = tmp_path / "model.pt"

    generate_dataset(data_dir, num_scenes=6, seed=101)
    assert cli_main(["run", "--input-dir", str(data_dir), "--output-dir", str(pipe_dir), "--render-viz"]) == 0
    assert (pipe_dir / "fused_objects.jsonl").exists()
    assert (pipe_dir / "auto_approved_coco.json").exists()
    assert (pipe_dir / "report.html").exists()

    assert cli_main(["export-coco", "--input-jsonl", str(pipe_dir / "auto_approved.jsonl"), "--output-json", str(coco_out)]) == 0
    assert json.loads(coco_out.read_text(encoding="utf-8"))["images"]

    assert (
        cli_main(
            [
                "train",
                "--input-dir",
                str(data_dir),
                "--output-dir",
                str(train_dir),
                "--auto-approved",
                str(pipe_dir / "auto_approved.jsonl"),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--eval-robustness",
            ]
        )
        == 0
    )
    ckpt = train_dir / "best_detector.pt"
    assert ckpt.exists()

    assert cli_main(["export-torchscript", "--checkpoint", str(ckpt), "--output", str(ts_out)]) == 0
    assert ts_out.exists()

    client = TestClient(app)
    r_eval = client.post(
        "/evaluate",
        json={"input_dir": str(data_dir), "checkpoint_path": str(ckpt), "rig_preset": "synthetic_rig"},
    )
    assert r_eval.status_code == 200
    assert r_eval.json()["frames_evaluated"] == 18
