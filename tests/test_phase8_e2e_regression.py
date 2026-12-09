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


def test_hf_verifier_and_depth_estimator_adapters(tmp_path: Path):
    import torch
    from PIL import Image
    from mv_verifier.calibration import get_rig_preset
    from mv_verifier.detectors import DepthAnythingV2Estimator, GroundingDINOVerifier
    from mv_verifier.schemas import SceneFrame

    img_p = tmp_path / "Front.png"
    Image.new("RGB", (640, 384), (100, 100, 100)).save(img_p)
    frame = SceneFrame("s0", "Front", str(img_p), get_rig_preset("synthetic_rig")["Front"])

    # Mock GroundingDINOVerifier bypassing HF download
    vlm = GroundingDINOVerifier.__new__(GroundingDINOVerifier)
    vlm.device = torch.device("cpu")
    vlm.prompts = [["car", "person"]]
    vlm.box_threshold = 0.3
    vlm.text_threshold = 0.25

    class _FakeInputs(dict):
        input_ids = torch.zeros((1, 4), dtype=torch.long)
        def to(self, _dev):
            return self

    class _FakeGProc:
        def __call__(self, images, text, return_tensors):
            return _FakeInputs()

        def post_process_grounded_object_detection(self, outputs, input_ids, threshold, text_threshold, target_sizes):
            return [{
                "boxes": torch.tensor([[100.0, 120.0, 220.0, 210.0]]),
                "scores": torch.tensor([0.87]),
                "text_labels": ["car"],
            }]

    vlm.processor = _FakeGProc()
    vlm.model = lambda **_kw: object()
    dets = vlm.predict(frame)
    assert len(dets) == 1 and dets[0].label == "car" and dets[0].source == "vlm"

    # Mock DepthAnythingV2Estimator bypassing HF download
    depth_est = DepthAnythingV2Estimator.__new__(DepthAnythingV2Estimator)
    depth_est.device = torch.device("cpu")
    depth_est.scale = 0.86

    class _FakeDepthOut:
        predicted_depth = torch.full((1, 48, 80), 10.0)

    class _FakeDProc:
        def __call__(self, images, return_tensors):
            return _FakeInputs()

    depth_est.processor = _FakeDProc()
    depth_est.model = lambda **_kw: _FakeDepthOut()
    dmap = depth_est.estimate_depth(frame)
    assert dmap.shape == (384, 640)
    assert abs(float(dmap[0, 0]) - 8.6) < 1e-4
