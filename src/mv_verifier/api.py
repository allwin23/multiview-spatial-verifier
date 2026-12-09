"""FastAPI inference, batch auto-annotation, and evaluation service."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .consensus import ConsensusConfig
from .metrics import compute_latency_percentiles, evaluate_detections
from .pipeline import build_backends, run_pipeline
from .detectors import DEFAULT_CLASSES, TorchvisionStudentDetector
from .ingest import load_scenes
from .schemas import SceneFrame

app = FastAPI(
    title="Multi-View Spatial Verifier API",
    version="0.1.0",
    description="Dual-model consensus auto-labeling, cross-view 3D verification, and PyTorch evaluation API.",
)

# Configurable via environment variables; never hardcodes machine paths
DEFAULT_CHECKPOINT = os.environ.get("MV_VERIFIER_CHECKPOINT")
DEFAULT_REPORT_PATH = os.environ.get("MV_VERIFIER_REPORT_PATH", "artifacts/report.html")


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


@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "service": "multiview-spatial-verifier",
        "version": "0.1.0",
    }


@app.post("/annotate-batch")
def annotate_batch(req: AnnotateBatchRequest) -> Dict[str, object]:
    in_path = Path(req.input_dir)
    if not in_path.exists():
        raise HTTPException(status_code=404, detail=f"input_dir not found: {req.input_dir}")

    cfg = ConsensusConfig(min_iou_2d=req.min_iou_2d, max_3d_distance_m=req.max_3d_distance_m)
    res = run_pipeline(
        input_dir=in_path,
        output_dir=req.output_dir,
        rig_preset=req.rig_preset,
        backend=req.backend,
        device=req.device,
        checkpoint_path=req.checkpoint_path or DEFAULT_CHECKPOINT,
        consensus_config=cfg,
    )
    return res


@app.post("/evaluate")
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
        detector = TorchvisionStudentDetector(
            checkpoint_path=ckpt,
            classes=DEFAULT_CLASSES,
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
    return {
        "frames_evaluated": len(latencies_ms),
        "checkpoint": ckpt,
        "metrics": {**det_metrics, **lat},
    }


@app.get("/report", response_class=HTMLResponse)
def get_report(report_path: Optional[str] = None) -> HTMLResponse:
    target = Path(report_path or DEFAULT_REPORT_PATH)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Report not found at {target}")
    return HTMLResponse(content=target.read_text(encoding="utf-8"))
