"""Scene-grouped PyTorch fine-tuning and before-vs.-after evaluation script."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .augmentations import DetectionTransform
from .calibration_eval import compute_ece, find_optimal_conf_threshold
from .dataset import (
    MultiViewDetectionDataset,
    build_datasets_from_verified_and_gt,
    summarize_class_distribution,
    verify_no_scene_leakage,
)
from .detectors import DEFAULT_CLASSES, build_compact_detector
from .error_analysis import analyze_errors_sliced
from .ingest import load_scenes
from .metrics import compute_latency_percentiles, evaluate_detections
from .robustness import evaluate_robustness


def _collate_fn(batch):
    return tuple(zip(*batch))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def collect_predictions_and_gt(
    model: torch.nn.Module,
    dataset: MultiViewDetectionDataset,
    classes: Sequence[str],
    device: torch.device,
) -> Tuple[Dict[Tuple[str, str], List[Dict]], Dict[Tuple[str, str], List[Dict]], List[float]]:
    """Run inference over a dataset split and return `(preds_by_key, gt_by_key, latencies_ms)`."""
    model.eval()
    preds_by_key: Dict[Tuple[str, str], List[Dict]] = {}
    gt_by_key: Dict[Tuple[str, str], List[Dict]] = {}
    latencies_ms: List[float] = []

    for idx in range(len(dataset)):
        sid, vid, _, raw_gt = dataset.samples[idx]
        key = (sid, vid)
        gt_by_key[key] = raw_gt
        img_tensor, _ = dataset[idx]
        img_tensor = img_tensor.to(device)

        t0 = time.perf_counter()
        out = model([img_tensor])[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        boxes = out["boxes"].detach().cpu().tolist()
        scores = out["scores"].detach().cpu().tolist()
        labels = out["labels"].detach().cpu().tolist()
        preds_by_key[key] = [
            {
                "label": classes[cls_idx],
                "x1": float(b[0]),
                "y1": float(b[1]),
                "x2": float(b[2]),
                "y2": float(b[3]),
                "conf": float(s),
            }
            for b, s, cls_idx in zip(boxes, scores, labels)
            if 0 < cls_idx < len(classes) and s >= 0.05
        ]
    return preds_by_key, gt_by_key, latencies_ms


def evaluate_model_on_dataset(
    model: torch.nn.Module,
    dataset: MultiViewDetectionDataset,
    classes: Sequence[str],
    device: torch.device,
    conf_threshold: float = 0.30,
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Evaluate detector on a split and collect per-frame inference latencies."""
    preds_by_key, gt_by_key, latencies_ms = collect_predictions_and_gt(model, dataset, classes, device)
    det_metrics = evaluate_detections(
        preds_by_key,
        gt_by_key,
        iou_threshold=iou_threshold,
        conf_threshold=conf_threshold,
    )
    lat_metrics = compute_latency_percentiles(latencies_ms)
    return {**det_metrics, **lat_metrics}


def run_finetuning(
    input_dir: str | Path,
    output_dir: str | Path,
    auto_approved_jsonl: Optional[str | Path] = None,
    rig_preset: str = "synthetic_rig",
    device_str: str = "auto",
    epochs: int = 8,
    batch_size: int = 4,
    lr: float = 2e-4,
    seed: int = 42,
    pretrained_backbone: bool = False,
    conf_threshold: float = 0.35,
    arch: str = "fasterrcnn_mobilenet",
    grad_accum_steps: int = 1,
    early_stopping_patience: int = 10,
    robust_aug: bool = False,
    resume_from: Optional[str | Path] = None,
    min_consensus_score: float = 0.0,
    hard_negatives_jsonl: Optional[str | Path] = None,
    eval_robustness: bool = False,
) -> Dict[str, object]:
    """Fine-tune compact PyTorch detector on scene-grouped splits with AMP (on CUDA) and eval."""
    _set_seed(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_amp = device.type == "cuda"

    scenes = load_scenes(input_dir, rig_preset=rig_preset)
    approved_path = Path(auto_approved_jsonl) if auto_approved_jsonl else (out / "auto_approved.jsonl")
    train_tf = DetectionTransform(flip_prob=0.5, jitter=0.12, robust_aug=robust_aug)

    datasets, splits = build_datasets_from_verified_and_gt(
        scenes=scenes,
        auto_approved_jsonl=approved_path,
        classes=DEFAULT_CLASSES,
        seed=seed,
        train_transform=train_tf,
        min_consensus_score=min_consensus_score,
        hard_negatives_jsonl=hard_negatives_jsonl,
    )
    verify_no_scene_leakage(splits)
    train_class_dist = summarize_class_distribution(datasets["train"])

    model = build_compact_detector(
        num_classes=len(DEFAULT_CLASSES),
        pretrained_backbone=pretrained_backbone,
        arch=arch,
    ).to(device)

    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))

    val_before = evaluate_model_on_dataset(
        model, datasets["val"], DEFAULT_CLASSES, device, conf_threshold=conf_threshold
    )
    test_before = evaluate_model_on_dataset(
        model, datasets["test"], DEFAULT_CLASSES, device, conf_threshold=conf_threshold
    )

    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_fn,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_score = -1.0
    epochs_without_improvement = 0
    best_ckpt_path = out / "best_detector.pt"
    last_ckpt_path = out / "last_detector.pt"
    history: List[Dict[str, float]] = []

    accum = max(1, grad_accum_steps)
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (images, targets) in enumerate(train_loader, start=1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with ctx:
                loss_dict = model(images, targets)
                raw_loss = sum(loss_dict.values())
                loss = raw_loss / float(accum)

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step_idx % accum == 0 or step_idx == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss += float(raw_loss.detach().cpu().item())
            steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, steps)
        val_metrics = evaluate_model_on_dataset(
            model, datasets["val"], DEFAULT_CLASSES, device, conf_threshold=conf_threshold
        )
        score = val_metrics["mAP_50"] + 0.5 * val_metrics["f1"]
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), **val_metrics})

        if score >= best_val_score:
            best_val_score = score
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "arch": arch,
                    "classes": list(DEFAULT_CLASSES),
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                break

    torch.save(
        {
            "epoch": len(history),
            "arch": arch,
            "classes": list(DEFAULT_CLASSES),
            "model_state_dict": model.state_dict(),
        },
        last_ckpt_path,
    )

    if best_ckpt_path.exists():
        best_state = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_state["model_state_dict"])

    val_preds, val_gt, val_lats = collect_predictions_and_gt(model, datasets["val"], DEFAULT_CLASSES, device)
    test_preds, test_gt, test_lats = collect_predictions_and_gt(model, datasets["test"], DEFAULT_CLASSES, device)

    val_after = {
        **evaluate_detections(val_preds, val_gt, iou_threshold=0.50, conf_threshold=conf_threshold),
        **compute_latency_percentiles(val_lats),
    }
    test_after = {
        **evaluate_detections(test_preds, test_gt, iou_threshold=0.50, conf_threshold=conf_threshold),
        **compute_latency_percentiles(test_lats),
    }

    val_threshold_tuning = find_optimal_conf_threshold(val_preds, val_gt)
    test_ece = compute_ece(test_preds, test_gt)
    test_error_slices = analyze_errors_sliced(test_preds, test_gt, conf_threshold=conf_threshold)
    test_robustness = (
        evaluate_robustness(
            model, datasets["test"], DEFAULT_CLASSES, device, conf_threshold=conf_threshold, seed=seed
        )
        if eval_robustness
        else None
    )

    report = {
        "arch": arch,
        "device": str(device),
        "amp_enabled": use_amp,
        "epochs_requested": epochs,
        "epochs_ran": len(history),
        "batch_size": batch_size,
        "grad_accum_steps": accum,
        "learning_rate": lr,
        "robust_aug": robust_aug,
        "seed": seed,
        "train_class_distribution": train_class_dist,
        "scene_splits": {k: len(v) for k, v in splits.items()},
        "scene_ids": splits,
        "val_before": val_before,
        "val_after": val_after,
        "val_mAP_or_F1": {
            "val_mAP_50": val_after["mAP_50"],
            "val_f1": val_after["f1"],
            "test_mAP_50": test_after["mAP_50"],
            "test_f1": test_after["f1"],
        },
        "test_before": test_before,
        "test_after": test_after,
        "val_threshold_tuning": val_threshold_tuning,
        "test_ece": test_ece,
        "test_error_slices": test_error_slices,
        "test_robustness": test_robustness,
        "history": history,
        "checkpoints": {
            "best": str(best_ckpt_path),
            "last": str(last_ckpt_path),
        },
    }

    (out / "training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = out / "training_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "stage", "precision", "recall", "f1", "mAP_50", "p50_ms", "p95_ms"],
        )
        writer.writeheader()
        for split_name, stage_name, metrics in [
            ("val", "before", val_before),
            ("val", "after", val_after),
            ("test", "before", test_before),
            ("test", "after", test_after),
        ]:
            writer.writerow(
                {
                    "split": split_name,
                    "stage": stage_name,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "mAP_50": metrics["mAP_50"],
                    "p50_ms": metrics["p50_ms"],
                    "p95_ms": metrics["p95_ms"],
                }
            )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune compact PyTorch detector on verified multi-view splits.")
    parser.add_argument("--input-dir", required=True, help="Directory with multi-view scenes.")
    parser.add_argument("--output-dir", required=True, help="Output directory for checkpoints and metrics.")
    parser.add_argument("--auto-approved", default=None, help="Path to auto_approved.jsonl from consensus pipeline.")
    parser.add_argument("--rig", default="synthetic_rig", help="Camera rig preset name.")
    parser.add_argument("--arch", default="fasterrcnn_mobilenet", choices=["fasterrcnn_mobilenet", "ssdlite_mobilenet"])
    parser.add_argument("--device", default="auto", help="Device: auto | cpu | cuda.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained-backbone", action="store_true", help="Initialize backbone from ImageNet/COCO weights.")
    parser.add_argument("--robust-aug", action="store_true", help="Enable motion-blur and occlusion robustness augmentations.")
    parser.add_argument("--resume-from", default=None, help="Optional checkpoint path to resume training from.")
    args = parser.parse_args()

    result = run_finetuning(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        auto_approved_jsonl=args.auto_approved,
        rig_preset=args.rig,
        device_str=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        pretrained_backbone=args.pretrained_backbone,
        arch=args.arch,
        grad_accum_steps=args.grad_accum_steps,
        early_stopping_patience=args.early_stopping_patience,
        robust_aug=args.robust_aug,
        resume_from=args.resume_from,
    )
    print(json.dumps({"test_before": result["test_before"], "test_after": result["test_after"], "test_ece": result["test_ece"]}, indent=2))


if __name__ == "__main__":
    main()
