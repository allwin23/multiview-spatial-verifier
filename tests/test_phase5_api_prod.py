"""Phase 5 tests: model registry caching, multipart image upload, async jobs, review queue API, metrics, and auth."""

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.api import app, registry


def test_metrics_headers_and_registry_caching(tmp_path: Path):
    registry.clear()
    client = TestClient(app)

    r = client.get("/health")
    assert r.status_code == 200
    assert "X-Request-ID" in r.headers
    assert "X-Process-Time-Ms" in r.headers

    data_dir = tmp_path / "scenes"
    generate_dataset(data_dir, num_scenes=2, seed=55)

    # First /evaluate caches PyTorch detector; second reuses cached instance
    r1 = client.post("/evaluate", json={"input_dir": str(data_dir), "rig_preset": "synthetic_rig"})
    assert r1.status_code == 200
    assert registry.size() == 1
    r2 = client.post("/evaluate", json={"input_dir": str(data_dir), "rig_preset": "synthetic_rig"})
    assert r2.status_code == 200
    assert registry.size() == 1

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "mv_verifier_http_requests_total" in m.text
    assert "mv_verifier_eval_runs_total" in m.text


def test_multipart_upload_and_async_job_and_review_api(tmp_path: Path):
    client = TestClient(app)
    data_dir = tmp_path / "scenes"
    out_dir = tmp_path / "job_out"
    generate_dataset(data_dir, num_scenes=3, seed=77)

    # Multipart image upload for scene_000
    s0 = data_dir / "scene_000"
    files = [
        ("files", ("Front_Left.png", (s0 / "Front_Left.png").read_bytes(), "image/png")),
        ("files", ("Front.png", (s0 / "Front.png").read_bytes(), "image/png")),
        ("files", ("Front_Right.png", (s0 / "Front_Right.png").read_bytes(), "image/png")),
    ]
    r_up = client.post(
        "/annotate-images",
        data={"scene_id": "scene_000", "rig_preset": "synthetic_rig", "view_ids": "Front_Left,Front,Front_Right"},
        files=files,
    )
    assert r_up.status_code == 200
    assert r_up.json()["metrics"]["total_frames"] == 3

    # Async background job
    r_sub = client.post(
        "/jobs/annotate",
        json={"input_dir": str(data_dir), "output_dir": str(out_dir), "rig_preset": "synthetic_rig"},
    )
    assert r_sub.status_code == 200
    job_id = r_sub.json()["job_id"]

    status = None
    for _ in range(40):
        jr = client.get(f"/jobs/{job_id}")
        assert jr.status_code == 200
        status = jr.json()["status"]
        if status in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status == "completed"

    # Review queue list + resolve
    rq = client.get("/review-queue", params={"queue_dir": str(out_dir), "budget": 10})
    assert rq.status_code == 200
    items = rq.json()["items"]
    if items:
        ann_id = items[0]["annotation"]["annotation_id"]
        res = client.post(
            f"/review-queue/{ann_id}/resolve",
            json={"action": "approve", "queue_dir": str(out_dir)},
        )
        assert res.status_code == 200
        assert res.json()["counts"]["approved"] == 1

    # Drift check on generated auto_approved.jsonl against itself (PSI == 0)
    auto_p = str(out_dir / "auto_approved.jsonl")
    dc = client.post("/drift-check", json={"reference_jsonl": auto_p, "current_jsonl": auto_p})
    assert dc.status_code == 200
    assert dc.json()["drift"]["drift_detected"] is False


def test_api_key_auth_enforced_when_env_set(monkeypatch, tmp_path: Path):
    client = TestClient(app)
    monkeypatch.setenv("MV_VERIFIER_API_KEY", "secret-token-123")
    r_unauth = client.post("/drift-check", json={"reference_jsonl": "a", "current_jsonl": "b"})
    assert r_unauth.status_code == 401
    r_auth = client.post(
        "/drift-check",
        headers={"X-API-Key": "secret-token-123"},
        json={"reference_jsonl": "a", "current_jsonl": "b"},
    )
    # Passes auth, fails only with 404 because files don't exist
    assert r_auth.status_code == 404
