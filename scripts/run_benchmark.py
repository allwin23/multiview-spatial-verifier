"""End-to-end benchmark runner producing real, reproducible resume metrics.

Runs:
1. Calibrated multi-view dataset generation (or uses an existing `--input-dir`).
2. Multi-view consensus auto-labeling with a noisy primary teacher + independent
   verifier + 3D spatial checks (measuring baseline precision vs. consensus
   auto-approved precision, auto-accept rate, and disagreement rate).
3. Scene-grouped PyTorch fine-tuning (`train_finetune.py`) evaluating before-vs.-after
   `mAP@0.5`, `F1`, and FastAPI `/evaluate` `p50_ms` / `p95_ms` latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List

from fastapi.testclient import TestClient

from mv_verifier.api import app, registry
from mv_verifier.consensus import ConsensusConfig
from mv_verifier.detectors import BaseDetector, ColorBlobLightweightDetector
from mv_verifier.experiments import log_experiment
from mv_verifier.export_model import export_to_torchscript
from mv_verifier.pipeline import run_pipeline
from mv_verifier.schemas import Detection2D, SceneFrame
from mv_verifier.train_finetune import run_finetuning
from generate_synthetic_scenes import generate_dataset


class NoisyPrimaryTeacher(BaseDetector):
    """Wraps a base detector with realistic teacher failure modes (hallucinations,
    class confusion, and occasional misses) to benchmark consensus verification.
    """

    def __init__(self, base: BaseDetector, seed: int = 42) -> None:
        self.base = base
        self.rng = random.Random(seed)

    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        dets = self.base.predict(frame)
        noisy: List[Detection2D] = []
        for d in dets:
            # 12% chance of class confusion (e.g. car -> truck)
            label = d.label
            if self.rng.random() < 0.12:
                label = "truck" if d.label == "car" else "car"
            noisy.append(
                Detection2D(
                    scene_id=d.scene_id,
                    view_id=d.view_id,
                    label=label,
                    x1=d.x1,
                    y1=d.y1,
                    x2=d.x2,
                    y2=d.y2,
                    conf=round(max(0.46, min(0.95, d.conf + self.rng.uniform(-0.08, 0.05))), 4),
                    source="primary",
                )
            )
        # 25% chance of injecting a false-positive hallucination box per frame
        if self.rng.random() < 0.25:
            w, h = frame.calibration.image_width, frame.calibration.image_height
            x1 = self.rng.uniform(40, w - 140)
            y1 = self.rng.uniform(h * 0.45, h - 90)
            noisy.append(
                Detection2D(
                    scene_id=frame.scene_id,
                    view_id=frame.view_id,
                    label="car",
                    x1=round(x1, 2),
                    y1=round(y1, 2),
                    x2=round(x1 + self.rng.uniform(45, 95), 2),
                    y2=round(y1 + self.rng.uniform(35, 70), 2),
                    conf=round(self.rng.uniform(0.55, 0.78), 4),
                    source="primary",
                )
            )
        return noisy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full multi-view benchmark & fine-tuning.")
    parser.add_argument("--work-dir", default="artifacts/benchmark_run")
    parser.add_argument("--num-scenes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--pretrained-backbone", action="store_true", default=True)
    parser.add_argument("--no-pretrained-backbone", dest="pretrained_backbone", action="store_false")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    work = Path(args.work_dir)
    data_dir = work / "dataset"
    pipe_dir = work / "pipeline_out"
    train_dir = work / "train_out"

    print(f"[1/4] Generating {args.num_scenes} calibrated 3-view scenes...")
    generate_dataset(data_dir, num_scenes=args.num_scenes, seed=args.seed)

    print("[2/4] Running dual-verifier + 3D spatial consensus pipeline...")
    noisy_teacher = NoisyPrimaryTeacher(ColorBlobLightweightDetector(source_name="primary"), seed=args.seed)
    vlm_verifier = ColorBlobLightweightDetector(source_name="vlm")
    pipe_res = run_pipeline(
        input_dir=data_dir,
        output_dir=pipe_dir,
        rig_preset="synthetic_rig",
        consensus_config=ConsensusConfig(
            min_iou_2d=0.48,
            min_primary_conf=0.45,
            min_vlm_conf=0.28,
            max_3d_distance_m=2.5,
            require_cross_view_when_visible=True,
        ),
        primary_detector=noisy_teacher,
        vlm_detector=vlm_verifier,
    )

    print("[3/5] Running scene-grouped PyTorch fine-tuning + ECE + robustness eval...")
    train_res = run_finetuning(
        input_dir=data_dir,
        output_dir=train_dir,
        auto_approved_jsonl=pipe_dir / "auto_approved.jsonl",
        rig_preset="synthetic_rig",
        device_str=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        pretrained_backbone=args.pretrained_backbone,
        eval_robustness=True,
    )

    print("[4/5] Exporting fine-tuned model to TorchScript & verifying parity...")
    ts_res = export_to_torchscript(
        checkpoint_path=train_res["checkpoints"]["best"],
        output_path=train_dir / "best_detector_scripted.pt",
        device="cpu",
        verify_parity=True,
    )

    print("[5/5] Measuring FastAPI /evaluate endpoint latency (warm cached registry)...")
    registry.clear()
    client = TestClient(app)
    eval_payload = {
        "input_dir": str(data_dir),
        "rig_preset": "synthetic_rig",
        "checkpoint_path": train_res["checkpoints"]["best"],
        "device": "cpu" if args.device == "auto" else args.device,
        "conf_threshold": 0.35,
        "iou_threshold": 0.50,
    }
    # Warmup call loads checkpoint into DetectorRegistry; second call measures steady-state serving latency
    _ = client.post("/evaluate", json=eval_payload)
    eval_resp = client.post("/evaluate", json=eval_payload)
    eval_resp.raise_for_status()
    api_eval = eval_resp.json()

    # Compute auto-labeling precision & auto-accept rate specifically on held-out val scenes
    val_scene_set = set(train_res["scene_ids"]["val"])
    all_anns = json.loads((pipe_dir / "all_annotations.json").read_text(encoding="utf-8"))
    val_anns = [a for a in all_anns if a["scene_id"] in val_scene_set]
    val_auto = [a for a in val_anns if a["status"] == "auto_approved"]
    from mv_verifier.ingest import load_scenes
    from mv_verifier.metrics import evaluate_detections

    all_scenes = load_scenes(data_dir, rig_preset="synthetic_rig")
    val_gt = {
        (sid, f.view_id): [g.to_dict() for g in f.ground_truth]
        for sid in val_scene_set
        for f in all_scenes[sid]
    }
    val_auto_preds: Dict[tuple, List[Dict]] = {}
    for a in val_auto:
        val_auto_preds.setdefault((a["scene_id"], a["view_id"]), []).append(
            {"label": a["label"], "x1": a["x1"], "y1": a["y1"], "x2": a["x2"], "y2": a["y2"], "conf": a["consensus_score"]}
        )
    val_auto_eval = evaluate_detections(val_auto_preds, val_gt, iou_threshold=0.50, conf_threshold=0.0)
    val_auto_metrics = {
        "val_scenes": sorted(val_scene_set),
        "val_candidates": len(val_anns),
        "val_auto_approved": len(val_auto),
        "val_auto_accept_rate": round(len(val_auto) / max(1, len(val_anns)), 4),
        "val_disagreement_rate": round((len(val_anns) - len(val_auto)) / max(1, len(val_anns)), 4),
        "val_estimated_precision": val_auto_eval["precision"],
    }

    summary = {
        "auto_labeling": pipe_res["metrics"],
        "val_split_auto_labeling": val_auto_metrics,
        "finetuning_val_before": train_res["val_before"],
        "finetuning_val_after": train_res["val_after"],
        "finetuning_test_before": train_res["test_before"],
        "finetuning_test_after": train_res["test_after"],
        "val_mAP_or_F1": train_res["val_mAP_or_F1"],
        "test_ece": train_res["test_ece"],
        "test_robustness": train_res["test_robustness"],
        "torchscript_export": ts_res,
        "api_evaluate_warm": api_eval["metrics"],
    }
    (work / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_experiment(
        work / "experiments.jsonl",
        run_name=f"bench_s{args.num_scenes}_e{args.epochs}",
        config=vars(args),
        metrics={
            "auto_accept_rate": pipe_res["metrics"]["auto_accept_rate"],
            "estimated_precision": pipe_res["metrics"]["estimated_precision"],
            "test_mAP50_after": train_res["test_after"]["mAP_50"],
            "test_f1_after": train_res["test_after"]["f1"],
            "api_p95_ms": api_eval["metrics"]["p95_ms"],
        },
    )

    with (work / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        m = pipe_res["metrics"]
        tb = train_res["test_before"]
        ta = train_res["test_after"]
        api_m = api_eval["metrics"]
        for k, v in [
            ("auto_accept_rate", m["auto_accept_rate"]),
            ("disagreement_rate", m["disagreement_rate"]),
            ("baseline_noisy_precision", m["baseline_precision"]),
            ("auto_approved_precision", m["estimated_precision"]),
            ("test_mAP50_before", tb["mAP_50"]),
            ("test_mAP50_after", ta["mAP_50"]),
            ("test_f1_before", tb["f1"]),
            ("test_f1_after", ta["f1"]),
            ("api_p50_ms", api_m["p50_ms"]),
            ("api_p95_ms", api_m["p95_ms"]),
        ]:
            w.writerow([k, v])

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
