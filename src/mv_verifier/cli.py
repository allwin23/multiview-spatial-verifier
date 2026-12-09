"""Unified CLI hub for `mv-verifier` subcommands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .active_learning import select_active_learning_batch
from .calib_validator import validate_rig_calibrations
from .calibration import get_rig_preset
from .consensus import ConsensusConfig
from .dedup import find_near_duplicate_frames
from .drift import compute_dataset_profile, detect_drift
from .export_model import export_to_torchscript
from .exporters import export_to_coco, export_to_yolo
from .ingest import load_scenes
from .pipeline import run_pipeline
from .profiler import profile_model_latency
from .review_ops import apply_review_decisions
from .robustness import evaluate_robustness
from .detectors import DEFAULT_CLASSES, TorchvisionStudentDetector
from .dataset import MultiViewDetectionDataset
from .train_finetune import run_finetuning


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mv-verifier", description="Multi-View Spatial Verifier CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run multi-view auto-labeling & 3D spatial verification.")
    p_run.add_argument("--input-dir", required=True)
    p_run.add_argument("--output-dir", required=True)
    p_run.add_argument("--rig", default="synthetic_rig")
    p_run.add_argument("--backend", default="lightweight")
    p_run.add_argument("--device", default="cpu")
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--min-iou", type=float, default=0.48)
    p_run.add_argument("--max-3d-dist", type=float, default=2.5)
    p_run.add_argument("--render-viz", action="store_true")

    # train
    p_tr = sub.add_parser("train", help="Fine-tune compact PyTorch detector on scene-isolated splits.")
    p_tr.add_argument("--input-dir", required=True)
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--auto-approved", default=None)
    p_tr.add_argument("--rig", default="synthetic_rig")
    p_tr.add_argument("--arch", default="fasterrcnn_mobilenet")
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--epochs", type=int, default=8)
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--pretrained-backbone", action="store_true")
    p_tr.add_argument("--robust-aug", action="store_true")
    p_tr.add_argument("--eval-robustness", action="store_true")
    p_tr.add_argument("--min-consensus-score", type=float, default=0.0)
    p_tr.add_argument("--hard-negatives", default=None)

    # export-coco
    p_coco = sub.add_parser("export-coco", help="Export auto_approved.jsonl to COCO JSON.")
    p_coco.add_argument("--input-jsonl", required=True)
    p_coco.add_argument("--output-json", required=True)

    # export-yolo
    p_yolo = sub.add_parser("export-yolo", help="Export auto_approved.jsonl to YOLO txt labels.")
    p_yolo.add_argument("--input-jsonl", required=True)
    p_yolo.add_argument("--output-dir", required=True)

    # export-torchscript
    p_ts = sub.add_parser("export-torchscript", help="Export trained PyTorch checkpoint to TorchScript.")
    p_ts.add_argument("--checkpoint", required=True)
    p_ts.add_argument("--output", required=True)
    p_ts.add_argument("--device", default="cpu")

    # review-select
    p_rs = sub.add_parser("review-select", help="Select top-K uncertain/disputed review items.")
    p_rs.add_argument("--review-queue", required=True)
    p_rs.add_argument("--budget", type=int, default=20)
    p_rs.add_argument("--max-per-scene", type=int, default=3)

    # drift
    p_dr = sub.add_parser("drift", help="Check dataset class & depth distribution drift (PSI).")
    p_dr.add_argument("--reference", required=True)
    p_dr.add_argument("--current", required=True)
    p_dr.add_argument("--threshold", type=float, default=0.25)

    # dedup
    p_dd = sub.add_parser("dedup", help="Detect cross-scene near-duplicate frames via perceptual dHash.")
    p_dd.add_argument("--input-dir", required=True)
    p_dd.add_argument("--rig", default="synthetic_rig")
    p_dd.add_argument("--max-hamming", type=int, default=4)

    # validate-rig
    p_vr = sub.add_parser("validate-rig", help="Validate camera rig extrinsics SO(3) & intrinsics.")
    p_vr.add_argument("--rig", default="nuscenes")

    # profile
    p_pr = sub.add_parser("profile", help="Profile PyTorch detector latency & FPS.")
    p_pr.add_argument("--checkpoint", default=None)
    p_pr.add_argument("--device", default="cpu")
    p_pr.add_argument("--iters", type=int, default=10)

    # review-apply
    p_ra = sub.add_parser("review-apply", help="Apply JSON review decisions to review_queue.jsonl.")
    p_ra.add_argument("--review-queue", required=True)
    p_ra.add_argument("--decisions-json", required=True)
    p_ra.add_argument("--output-dir", required=True)
    p_ra.add_argument("--auto-approved", default=None)

    # robustness
    p_rb = sub.add_parser("robustness", help="Evaluate detector under motion blur & occlusion corruptions.")
    p_rb.add_argument("--input-dir", required=True)
    p_rb.add_argument("--checkpoint", default=None)
    p_rb.add_argument("--rig", default="synthetic_rig")
    p_rb.add_argument("--device", default="cpu")

    # serve
    p_sv = sub.add_parser("serve", help="Launch FastAPI server via uvicorn.")
    p_sv.add_argument("--host", default="0.0.0.0")
    p_sv.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        cfg = ConsensusConfig(min_iou_2d=args.min_iou, max_3d_distance_m=args.max_3d_dist)
        res = run_pipeline(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            rig_preset=args.rig,
            backend=args.backend,
            device=args.device,
            checkpoint_path=args.checkpoint,
            consensus_config=cfg,
            render_viz=args.render_viz,
        )
        print(json.dumps(res["metrics"], indent=2))
    elif args.command == "train":
        res = run_finetuning(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            auto_approved_jsonl=args.auto_approved,
            rig_preset=args.rig,
            arch=args.arch,
            device_str=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            pretrained_backbone=args.pretrained_backbone,
            robust_aug=args.robust_aug,
            min_consensus_score=args.min_consensus_score,
            hard_negatives_jsonl=args.hard_negatives,
            eval_robustness=args.eval_robustness,
        )
        print(json.dumps({"test_before": res["test_before"], "test_after": res["test_after"]}, indent=2))
    elif args.command == "export-coco":
        print(json.dumps(export_to_coco(args.input_jsonl, args.output_json), indent=2))
    elif args.command == "export-yolo":
        print(json.dumps(export_to_yolo(args.input_jsonl, args.output_dir), indent=2))
    elif args.command == "export-torchscript":
        print(json.dumps(export_to_torchscript(args.checkpoint, args.output, device=args.device), indent=2))
    elif args.command == "review-select":
        items = select_active_learning_batch(args.review_queue, budget=args.budget, max_per_scene=args.max_per_scene)
        print(json.dumps({"selected": len(items), "items": items}, indent=2))
    elif args.command == "drift":
        ref_p = compute_dataset_profile(args.reference)
        cur_p = compute_dataset_profile(args.current)
        print(json.dumps(detect_drift(ref_p, cur_p, psi_threshold=args.threshold), indent=2))
    elif args.command == "dedup":
        scenes = load_scenes(args.input_dir, rig_preset=args.rig)
        dups = find_near_duplicate_frames(scenes, max_hamming_dist=args.max_hamming)
        print(json.dumps({"duplicates_found": len(dups), "duplicates": dups}, indent=2))
    elif args.command == "validate-rig":
        errs = validate_rig_calibrations(get_rig_preset(args.rig))
        print(json.dumps({"rig": args.rig, "valid": len(errs) == 0, "errors": errs}, indent=2))
    elif args.command == "profile":
        det = TorchvisionStudentDetector(checkpoint_path=args.checkpoint, classes=DEFAULT_CLASSES, device=args.device)
        print(json.dumps(profile_model_latency(det.model, device=args.device, measure_iters=args.iters), indent=2))
    elif args.command == "review-apply":
        decs = json.loads(Path(args.decisions_json).read_text(encoding="utf-8"))
        audit = apply_review_decisions(
            review_queue_jsonl=args.review_queue,
            decisions=decs,
            output_dir=args.output_dir,
            auto_approved_jsonl=args.auto_approved,
        )
        print(json.dumps(audit, indent=2))
    elif args.command == "robustness":
        import torch

        scenes = load_scenes(args.input_dir, rig_preset=args.rig)
        samples = [
            (sid, f.view_id, f.image_path, [g.to_dict() for g in f.ground_truth])
            for sid, fs in scenes.items()
            for f in fs
        ]
        ds = MultiViewDetectionDataset(samples, classes=DEFAULT_CLASSES)
        det = TorchvisionStudentDetector(checkpoint_path=args.checkpoint, classes=DEFAULT_CLASSES, device=args.device)
        print(json.dumps(evaluate_robustness(det.model, ds, DEFAULT_CLASSES, torch.device(args.device)), indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("mv_verifier.api:app", host=args.host, port=args.port)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
