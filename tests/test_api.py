"""FastAPI endpoint tests (/health, /annotate-batch, /evaluate, /report)."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.api import app


def test_fastapi_endpoints(tmp_path: Path):
    client = TestClient(app)

    # /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Prepare synthetic dataset
    data_dir = tmp_path / "scenes"
    out_dir = tmp_path / "api_out"
    generate_dataset(data_dir, num_scenes=3, seed=99)

    # /annotate-batch
    r_ann = client.post(
        "/annotate-batch",
        json={
            "input_dir": str(data_dir),
            "output_dir": str(out_dir),
            "rig_preset": "synthetic_rig",
            "backend": "lightweight",
        },
    )
    assert r_ann.status_code == 200
    body = r_ann.json()
    assert body["metrics"]["total_scenes"] == 3
    assert Path(body["report_html"]).exists()

    # /report
    r_rep = client.get("/report", params={"report_path": body["report_html"]})
    assert r_rep.status_code == 200
    assert "Multi-View Consensus Auto-Labeler" in r_rep.text

    # /evaluate
    r_eval = client.post(
        "/evaluate",
        json={
            "input_dir": str(data_dir),
            "rig_preset": "synthetic_rig",
            "use_lightweight_fallback": True,
        },
    )
    assert r_eval.status_code == 200
    eval_body = r_eval.json()
    assert eval_body["frames_evaluated"] == 9
    assert "p95_ms" in eval_body["metrics"]
    assert "mAP_50" in eval_body["metrics"]
