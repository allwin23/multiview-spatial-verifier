"""End-to-end multi-view auto-labeling, cross-view spatial verification, and CLI entrypoint."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .consensus import ConsensusConfig, verify_multiview_scene
from .detectors import (
    BaseDepthEstimator,
    BaseDetector,
    ColorBlobLightweightDetector,
    DepthAnythingV2Estimator,
    GroundingDINOVerifier,
    LoadedDepthEstimator,
    TorchvisionStudentDetector,
)
from .exporters import export_to_coco
from .fusion import fuse_multiview_objects
from .geometry import lift_detection_to_3d
from .ingest import load_scenes
from .metrics import compute_latency_percentiles, evaluate_detections
from .metrics_3d import evaluate_fused_3d
from .report import generate_html_report
from .schemas import Detection3D, FusedObject3D, PipelineMetrics, SceneFrame, VerifiedAnnotation
from .triage import write_triage_outputs
from .visualizer import render_annotated_frames


def build_backends(
    backend: str = "lightweight",
    device: str = "cpu",
    checkpoint_path: Optional[str | Path] = None,
    vlm_model_id: str = "IDEA-Research/grounding-dino-base",
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
) -> Tuple[BaseDetector, BaseDetector, BaseDepthEstimator]:
    """Instantiate primary detector, secondary VLM verifier, and depth estimator."""
    if backend == "lightweight":
        primary: BaseDetector = (
            TorchvisionStudentDetector(checkpoint_path=checkpoint_path, device=device, source_name="primary")
            if checkpoint_path
            else ColorBlobLightweightDetector(source_name="primary")
        )
        vlm: BaseDetector = ColorBlobLightweightDetector(source_name="vlm")
        depth: BaseDepthEstimator = LoadedDepthEstimator()
        return primary, vlm, depth

    if backend == "hybrid":
        primary = TorchvisionStudentDetector(
            checkpoint_path=checkpoint_path, device=device, source_name="primary"
        )
        vlm = ColorBlobLightweightDetector(source_name="vlm")
        depth = LoadedDepthEstimator()
        return primary, vlm, depth

    if backend == "hf":
        primary = TorchvisionStudentDetector(
            checkpoint_path=checkpoint_path, device=device, source_name="primary"
        )
        vlm = GroundingDINOVerifier(model_id=vlm_model_id, device=device)
        depth = DepthAnythingV2Estimator(model_id=depth_model_id, device=device)
        return primary, vlm, depth

    raise ValueError(f"Unknown backend '{backend}'. Expected one of: lightweight, hybrid, hf.")


def run_pipeline(
    input_dir: str | Path,
    output_dir: str | Path,
    rig_preset: str = "synthetic_rig",
    backend: str = "lightweight",
    device: str = "cpu",
    checkpoint_path: Optional[str | Path] = None,
    consensus_config: Optional[ConsensusConfig] = None,
    primary_detector: Optional[BaseDetector] = None,
    vlm_detector: Optional[BaseDetector] = None,
    depth_estimator: Optional[BaseDepthEstimator] = None,
    fuse_3d: bool = True,
    export_coco: bool = True,
    render_viz: bool = False,
) -> Dict[str, object]:
    """Run full multi-view annotation, dual-verifier + 3D spatial check, triage, and reporting."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    scenes = load_scenes(input_dir, rig_preset=rig_preset)
    if primary_detector is None or vlm_detector is None or depth_estimator is None:
        d_prim, d_vlm, d_depth = build_backends(
            backend=backend, device=device, checkpoint_path=checkpoint_path
        )
        primary_detector = primary_detector or d_prim
        vlm_detector = vlm_detector or d_vlm
        depth_estimator = depth_estimator or d_depth

    cfg = consensus_config or ConsensusConfig()
    all_annotations: List[VerifiedAnnotation] = []
    all_fused_objects: List[FusedObject3D] = []
    fused_by_scene: Dict[str, List[FusedObject3D]] = {}
    frame_lookup: Dict[Tuple[str, str], SceneFrame] = {}
    scene_latencies_ms: List[float] = []

    baseline_preds_by_img: Dict[Tuple[str, str], List[Dict]] = {}
    approved_preds_by_img: Dict[Tuple[str, str], List[Dict]] = {}
    gt_by_img: Dict[Tuple[str, str], List[Dict]] = {}

    for scene_id, frames in sorted(scenes.items()):
        t0 = time.perf_counter()
        prim_3d: Dict[str, List[Detection3D]] = {}
        vlm_3d: Dict[str, List[Detection3D]] = {}
        calibs = {f.view_id: f.calibration for f in frames}

        for frame in frames:
            key = (scene_id, frame.view_id)
            frame_lookup[key] = frame
            if frame.ground_truth:
                gt_by_img[key] = [g.to_dict() for g in frame.ground_truth]

            depth_map = depth_estimator.estimate_depth(frame)
            prim_2d = primary_detector.predict(frame)
            vlm_2d = vlm_detector.predict(frame)

            baseline_preds_by_img[key] = [d.to_dict() for d in prim_2d]
            prim_3d[frame.view_id] = [
                lift_detection_to_3d(d, depth_map, frame.calibration) for d in prim_2d
            ]
            vlm_3d[frame.view_id] = [
                lift_detection_to_3d(d, depth_map, frame.calibration) for d in vlm_2d
            ]

        scene_verified = verify_multiview_scene(
            scene_id=scene_id,
            primary_dets_3d=prim_3d,
            vlm_dets_3d=vlm_3d,
            calibrations=calibs,
            config=cfg,
        )
        scene_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        all_annotations.extend(scene_verified)
        if fuse_3d:
            scene_fused = fuse_multiview_objects(
                scene_id=scene_id,
                annotations=scene_verified,
                calibrations=calibs,
                max_cluster_dist_m=cfg.max_3d_distance_m,
            )
            fused_by_scene[scene_id] = scene_fused
            all_fused_objects.extend(scene_fused)

        for ann in scene_verified:
            if ann.status == "auto_approved":
                approved_preds_by_img.setdefault((ann.scene_id, ann.view_id), []).append(
                    {
                        "label": ann.label,
                        "x1": ann.x1,
                        "y1": ann.y1,
                        "x2": ann.x2,
                        "y2": ann.y2,
                        "conf": ann.consensus_score,
                    }
                )

    triage_summary = write_triage_outputs(out, all_annotations, frame_lookup)
    if fuse_3d:
        with (out / "fused_objects.jsonl").open("w", encoding="utf-8") as f:
            for obj in all_fused_objects:
                f.write(json.dumps(obj.to_dict()) + "\n")
    coco_summary = None
    if export_coco:
        coco_summary = export_to_coco(out / "auto_approved.jsonl", out / "auto_approved_coco.json")
    lat = compute_latency_percentiles(scene_latencies_ms)

    est_prec = est_rec = est_f1 = base_prec = None
    if gt_by_img:
        auto_eval = evaluate_detections(approved_preds_by_img, gt_by_img, iou_threshold=0.50, conf_threshold=0.0)
        base_eval = evaluate_detections(baseline_preds_by_img, gt_by_img, iou_threshold=0.50, conf_threshold=0.0)
        est_prec = auto_eval["precision"]
        est_rec = auto_eval["recall"]
        est_f1 = auto_eval["f1"]
        base_prec = base_eval["precision"]

    dispute_breakdown = Counter()
    missing_count = 0
    for ann in all_annotations:
        if ann.proposal_origin == "missing_discovery":
            missing_count += 1
        for r in ann.dispute_reasons:
            dispute_breakdown[r.split(":")[0].split("(")[0]] += 1

    metrics = PipelineMetrics(
        total_scenes=len(scenes),
        total_frames=len(frame_lookup),
        total_candidates=len(all_annotations),
        auto_approved_count=int(triage_summary["auto_approved_count"]),
        review_required_count=int(triage_summary["review_required_count"]),
        missing_proposals_count=missing_count,
        auto_accept_rate=float(triage_summary["auto_accept_rate"]),
        disagreement_rate=float(triage_summary["disagreement_rate"]),
        estimated_precision=est_prec,
        estimated_recall=est_rec,
        estimated_f1=est_f1,
        baseline_precision=base_prec,
        p50_ms=lat["p50_ms"],
        p95_ms=lat["p95_ms"],
        dispute_breakdown=dict(dispute_breakdown),
    )

    metrics_dict = metrics.to_dict()
    if fuse_3d and gt_by_img:
        metrics_dict["metrics_3d"] = evaluate_fused_3d(fused_by_scene, scenes, match_radius_m=cfg.max_3d_distance_m)
    (out / "pipeline_metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    (out / "all_annotations.json").write_text(
        json.dumps([a.to_dict() for a in all_annotations], indent=2), encoding="utf-8"
    )

    with (out / "pipeline_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "total_scenes",
            "total_frames",
            "total_candidates",
            "auto_approved_count",
            "review_required_count",
            "auto_accept_rate",
            "disagreement_rate",
            "baseline_precision",
            "estimated_precision",
            "estimated_recall",
            "estimated_f1",
            "p50_ms",
            "p95_ms",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({k: metrics_dict[k] for k in fieldnames})

    report_path = generate_html_report(out / "report.html", metrics_dict, all_annotations)
    viz_paths = (
        render_annotated_frames(all_annotations, frame_lookup, out / "annotated_frames")
        if render_viz
        else []
    )
    return {
        "metrics": metrics_dict,
        "triage": triage_summary,
        "fused_objects_count": len(all_fused_objects),
        "coco_export": coco_summary,
        "annotated_frames": viz_paths,
        "report_html": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-view consensus auto-labeling & spatial verifier.")
    parser.add_argument("--input-dir", required=True, help="Directory with multi-view scenes.")
    parser.add_argument("--output-dir", required=True, help="Directory to write verified splits, review queue, and reports.")
    parser.add_argument("--rig", default="synthetic_rig", help="Camera rig preset: synthetic_rig | nuscenes | waymo | argoverse.")
    parser.add_argument("--backend", default="lightweight", help="Detector backend: lightweight | hybrid | hf.")
    parser.add_argument("--device", default="cpu", help="Torch device: cpu | cuda.")
    parser.add_argument("--checkpoint", default=None, help="Optional fine-tuned student detector checkpoint (.pt).")
    parser.add_argument("--min-iou", type=float, default=0.48, help="Minimum 2D IoU between primary and VLM verifier.")
    parser.add_argument("--max-3d-dist", type=float, default=2.5, help="Max 3D centroid distance (meters) across overlapping views.")
    args = parser.parse_args()

    cfg = ConsensusConfig(min_iou_2d=args.min_iou, max_3d_distance_m=args.max_3d_dist)
    res = run_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        rig_preset=args.rig,
        backend=args.backend,
        device=args.device,
        checkpoint_path=args.checkpoint,
        consensus_config=cfg,
    )
    print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()
