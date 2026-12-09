"""Production FastAPI inference, multipart upload, async jobs, review queue, and metrics service."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Literal, Optional

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .active_learning import select_active_learning_batch
from .consensus import ConsensusConfig
from .detectors import DEFAULT_CLASSES
from .drift import compute_dataset_profile, detect_drift
from .experiments import load_experiments
from .exporters import export_to_coco
from .ingest import load_scenes
from .jobs import BackgroundJobManager
from .logging_config import configure_logging
from .metrics import compute_latency_percentiles, evaluate_detections
from .model_registry import DetectorRegistry
from .pipeline import build_backends, run_pipeline
from .review_ops import apply_review_decisions
from .security import require_api_key, validate_upload_size

logger = configure_logging()

registry = DetectorRegistry()
job_manager = BackgroundJobManager(max_workers=2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    registry.clear()


app = FastAPI(
    title="Multi-View Spatial Verifier API",
    version="0.2.0",
    description="Dual-model consensus auto-labeling, cross-view 3D verification, human review queue, and PyTorch evaluation API.",
    lifespan=lifespan,
)

DEFAULT_CHECKPOINT = os.environ.get("MV_VERIFIER_CHECKPOINT")
DEFAULT_REPORT_PATH = os.environ.get("MV_VERIFIER_REPORT_PATH", "artifacts/report.html")
DEFAULT_QUEUE_DIR = os.environ.get("MV_VERIFIER_QUEUE_DIR", "artifacts/api_run")

_metrics_lock = threading.Lock()
_prom_counters: Dict[str, int] = {
    "http_requests_total": 0,
    "annotate_batches_total": 0,
    "eval_runs_total": 0,
    "review_resolutions_total": 0,
}


@app.middleware("http")
async def timing_and_metrics_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:10]
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    with _metrics_lock:
        _prom_counters["http_requests_total"] += 1
    logger.info(
        "%s %s -> %s",
        request.method,
        request.url.path,
        response.status_code,
        extra={"request_id": req_id, "duration_ms": elapsed_ms},
    )
    return response


class AnnotateBatchRequest(BaseModel):
    input_dir: str = Field(..., description="Directory containing multi-view scenes.")
    output_dir: str = Field(default="artifacts/api_run", description="Directory to store output artifacts.")
    rig_preset: str = Field(default="synthetic_rig")
    backend: str = Field(default="lightweight")
    device: str = Field(default="cpu")
    checkpoint_path: Optional[str] = Field(default=None)
    min_iou_2d: float = Field(default=0.48, ge=0.0, le=1.0)
    max_3d_distance_m: float = Field(default=2.5, gt=0.0)


class EvaluateRequest(BaseModel):
    input_dir: str = Field(..., description="Directory containing multi-view scenes with ground truth.")
    rig_preset: str = Field(default="synthetic_rig")
    checkpoint_path: Optional[str] = Field(default=None)
    device: str = Field(default="cpu")
    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    use_lightweight_fallback: bool = Field(
        default=False,
        description="If true and no checkpoint provided, evaluate lightweight detector instead of PyTorch model.",
    )


class ReviewResolutionRequest(BaseModel):
    action: Literal["approve", "relabel", "adjust_box", "reject"]
    new_label: Optional[str] = None
    new_box: Optional[List[float]] = None
    reviewer: str = "api_reviewer"
    queue_dir: Optional[str] = None


class DriftCheckRequest(BaseModel):
    reference_jsonl: str
    current_jsonl: str
    psi_threshold: float = Field(default=0.25, gt=0.0)


@app.get("/health")
@app.get("/livez")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "service": "multiview-spatial-verifier",
        "version": "0.2.0",
        "cached_models": registry.size(),
    }


@app.get("/readyz")
def readiness() -> Dict[str, object]:
    return {
        "status": "ready",
        "cached_models": registry.size(),
        "active_jobs": len(job_manager.list_jobs()),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    with _metrics_lock:
        snapshot = dict(_prom_counters)
    lines = [
        f"# TYPE mv_verifier_{k} counter\nmv_verifier_{k} {v}" for k, v in snapshot.items()
    ]
    lines.append(f"# TYPE mv_verifier_cached_models gauge\nmv_verifier_cached_models {registry.size()}")
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.post("/annotate-batch", dependencies=[Depends(require_api_key)])
def annotate_batch(req: AnnotateBatchRequest) -> Dict[str, object]:
    in_path = Path(req.input_dir)
    if not in_path.exists():
        raise HTTPException(status_code=404, detail=f"input_dir not found: {req.input_dir}")

    cfg = ConsensusConfig(min_iou_2d=req.min_iou_2d, max_3d_distance_m=req.max_3d_distance_m)
    ckpt = req.checkpoint_path or DEFAULT_CHECKPOINT
    primary_det = None
    if req.backend in ("hybrid", "hf") or ckpt:
        primary_det = registry.get_detector(checkpoint_path=ckpt, device=req.device, score_threshold=0.25)

    res = run_pipeline(
        input_dir=in_path,
        output_dir=req.output_dir,
        rig_preset=req.rig_preset,
        backend=req.backend,
        device=req.device,
        checkpoint_path=ckpt,
        consensus_config=cfg,
        primary_detector=primary_det,
    )
    with _metrics_lock:
        _prom_counters["annotate_batches_total"] += 1
    return res


@app.post("/annotate-images", dependencies=[Depends(require_api_key)])
async def annotate_images(
    scene_id: str = Form(default="uploaded_scene"),
    rig_preset: str = Form(default="synthetic_rig"),
    backend: str = Form(default="lightweight"),
    view_ids: str = Form(default="Front_Left,Front,Front_Right"),
    files: List[UploadFile] = File(...),
) -> Dict[str, object]:
    """Run multi-view annotation directly on multipart-uploaded images."""
    vids = [v.strip() for v in view_ids.split(",") if v.strip()]
    if len(vids) != len(files):
        raise HTTPException(
            status_code=400,
            detail=f"Number of view_ids ({len(vids)}) must match uploaded files ({len(files)}).",
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_dir = tmp_path / "scenes" / scene_id
        out_dir = tmp_path / "out"
        scene_dir.mkdir(parents=True, exist_ok=True)

        for vid, up in zip(vids, files):
            raw = await up.read()
            validate_upload_size(len(raw))
            suffix = Path(up.filename or "img.png").suffix or ".png"
            (scene_dir / f"{vid}{suffix}").write_bytes(raw)

        res = run_pipeline(
            input_dir=tmp_path / "scenes",
            output_dir=out_dir,
            rig_preset=rig_preset,
            backend=backend,
        )
        res["annotations"] = json.loads((out_dir / "all_annotations.json").read_text(encoding="utf-8"))
        with _metrics_lock:
            _prom_counters["annotate_batches_total"] += 1
        return res


@app.post("/jobs/annotate", dependencies=[Depends(require_api_key)])
def submit_annotate_job(req: AnnotateBatchRequest) -> Dict[str, str]:
    in_path = Path(req.input_dir)
    if not in_path.exists():
        raise HTTPException(status_code=404, detail=f"input_dir not found: {req.input_dir}")

    cfg = ConsensusConfig(min_iou_2d=req.min_iou_2d, max_3d_distance_m=req.max_3d_distance_m)
    job_id = job_manager.submit(
        run_pipeline,
        input_dir=in_path,
        output_dir=req.output_dir,
        rig_preset=req.rig_preset,
        backend=req.backend,
        device=req.device,
        checkpoint_path=req.checkpoint_path or DEFAULT_CHECKPOINT,
        consensus_config=cfg,
    )
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, object]:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/review-queue")
def list_review_queue(
    queue_dir: Optional[str] = None,
    budget: int = 50,
    max_per_scene: int = 5,
) -> Dict[str, object]:
    q_path = Path(queue_dir or DEFAULT_QUEUE_DIR) / "review_queue.jsonl"
    if not q_path.exists():
        raise HTTPException(status_code=404, detail=f"review_queue.jsonl not found at {q_path}")
    items = select_active_learning_batch(q_path, budget=budget, max_per_scene=max_per_scene)
    return {"count": len(items), "items": items}


@app.post("/review-queue/{annotation_id}/resolve", dependencies=[Depends(require_api_key)])
def resolve_review_item(annotation_id: str, req: ReviewResolutionRequest) -> Dict[str, object]:
    base = Path(req.queue_dir or DEFAULT_QUEUE_DIR)
    q_path = base / "review_queue.jsonl"
    if not q_path.exists():
        raise HTTPException(status_code=404, detail=f"review_queue.jsonl not found at {q_path}")
    auto_path = base / "auto_approved.jsonl"
    audit = apply_review_decisions(
        review_queue_jsonl=q_path,
        decisions=[
            {
                "annotation_id": annotation_id,
                "action": req.action,
                "new_label": req.new_label,
                "new_box": req.new_box,
                "reviewer": req.reviewer,
            }
        ],
        output_dir=base / "reviewed",
        auto_approved_jsonl=auto_path if auto_path.exists() else None,
    )
    with _metrics_lock:
        _prom_counters["review_resolutions_total"] += 1
    return audit


@app.post("/evaluate", dependencies=[Depends(require_api_key)])
def evaluate(req: EvaluateRequest) -> Dict[str, object]:
    in_path = Path(req.input_dir)
    if not in_path.exists():
        raise HTTPException(status_code=404, detail=f"input_dir not found: {req.input_dir}")

    scenes = load_scenes(in_path, rig_preset=req.rig_preset)
    ckpt = req.checkpoint_path or DEFAULT_CHECKPOINT

    if ckpt is not None and not Path(ckpt).exists():
        raise HTTPException(status_code=404, detail=f"checkpoint_path not found: {ckpt}")

    if ckpt is None and req.use_lightweight_fallback:
        detector, _, _ = build_backends(backend="lightweight", device=req.device)
    else:
        detector = registry.get_detector(
            checkpoint_path=ckpt,
            device=req.device,
            score_threshold=0.05,
        )

    preds_by_img: Dict[tuple, List[Dict]] = {}
    gt_by_img: Dict[tuple, List[Dict]] = {}
    latencies_ms: List[float] = []

    for scene_id, frames in sorted(scenes.items()):
        for frame in frames:
            key = (scene_id, frame.view_id)
            gt_by_img[key] = [g.to_dict() for g in frame.ground_truth]
            t0 = time.perf_counter()
            dets = detector.predict(frame)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            preds_by_img[key] = [d.to_dict() for d in dets]

    det_metrics = evaluate_detections(
        preds_by_img,
        gt_by_img,
        iou_threshold=req.iou_threshold,
        conf_threshold=req.conf_threshold,
    )
    lat = compute_latency_percentiles(latencies_ms)
    with _metrics_lock:
        _prom_counters["eval_runs_total"] += 1
    return {
        "frames_evaluated": len(latencies_ms),
        "checkpoint": ckpt,
        "metrics": {**det_metrics, **lat},
    }


@app.post("/drift-check", dependencies=[Depends(require_api_key)])
def drift_check(req: DriftCheckRequest) -> Dict[str, object]:
    ref_path = Path(req.reference_jsonl)
    cur_path = Path(req.current_jsonl)
    if not ref_path.exists() or not cur_path.exists():
        raise HTTPException(status_code=404, detail="Reference or current JSONL file not found.")
    ref_prof = compute_dataset_profile(ref_path)
    cur_prof = compute_dataset_profile(cur_path)
    return {
        "reference": ref_prof,
        "current": cur_prof,
        "drift": detect_drift(ref_prof, cur_prof, psi_threshold=req.psi_threshold),
    }


@app.post("/export/coco", dependencies=[Depends(require_api_key)])
def export_coco_endpoint(
    input_jsonl: str,
    output_json: str = "artifacts/api_run/export_coco.json",
) -> Dict[str, object]:
    if not Path(input_jsonl).exists():
        raise HTTPException(status_code=404, detail=f"input_jsonl not found: {input_jsonl}")
    return export_to_coco(input_jsonl, output_json)


@app.get("/experiments")
def get_experiments(log_file: str = "artifacts/experiments.jsonl") -> Dict[str, object]:
    items = load_experiments(log_file)
    return {"count": len(items), "experiments": items}


@app.get("/report", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
def get_report(report_path: Optional[str] = None) -> HTMLResponse:
    target = Path(report_path or DEFAULT_REPORT_PATH)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Report not found at {target}")
    return HTMLResponse(content=target.read_text(encoding="utf-8"))
