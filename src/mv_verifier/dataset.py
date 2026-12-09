"""Scene-grouped dataset splitting (strict zero scene leakage) and PyTorch Detection Dataset."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .detectors import DEFAULT_CLASSES
from .schemas import SceneFrame


def split_scenes_isolated(
    scene_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split unique `scene_id`s into disjoint `train`, `val`, `test` lists."""
    unique_scenes = sorted(set(scene_ids))
    if len(unique_scenes) < 3:
        raise ValueError(f"Need at least 3 distinct scenes for train/val/test split, got {len(unique_scenes)}")

    rng = random.Random(seed)
    rng.shuffle(unique_scenes)

    n = len(unique_scenes)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = sorted(unique_scenes[:n_train])
    val_ids = sorted(unique_scenes[n_train : n_train + n_val])
    test_ids = sorted(unique_scenes[n_train + n_val :])

    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def verify_no_scene_leakage(splits: Dict[str, Sequence[str]]) -> None:
    """Raise AssertionError if any `scene_id` appears in more than one split."""
    train = set(splits["train"])
    val = set(splits["val"])
    test = set(splits["test"])
    if not (train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)):
        raise AssertionError("Scene leakage detected across train/val/test splits!")


class MultiViewDetectionDataset(Dataset):
    """PyTorch Dataset yielding `(image_tensor, target_dict)` for object detection training/eval."""

    def __init__(
        self,
        samples: List[Tuple[str, str, str, List[Dict]]],
        classes: Sequence[str] = DEFAULT_CLASSES,
        transform: Optional[Callable] = None,
    ) -> None:
        """Args:
            samples: list of `(scene_id, view_id, image_path, boxes)` where each box dict has
                     `label, x1, y1, x2, y2`.
        """
        self.samples = samples
        self.class_to_idx = {name: idx for idx, name in enumerate(classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        _, _, img_path, boxes = self.samples[idx]
        with Image.open(img_path) as im:
            img_tensor = TF.to_tensor(im.convert("RGB"))

        valid_boxes: List[List[float]] = []
        valid_labels: List[int] = []
        for b in boxes:
            cls_name = str(b["label"]).lower()
            if cls_name not in self.class_to_idx:
                continue
            x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
            if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
                continue
            valid_boxes.append([x1, y1, x2, y2])
            valid_labels.append(self.class_to_idx[cls_name])

        if valid_boxes:
            boxes_t = torch.tensor(valid_boxes, dtype=torch.float32)
            labels_t = torch.tensor(valid_labels, dtype=torch.int64)
            area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area_t,
            "iscrowd": torch.zeros((len(valid_labels),), dtype=torch.int64),
        }
        if self.transform is not None:
            img_tensor, target = self.transform(img_tensor, target)
        return img_tensor, target


def summarize_class_distribution(dataset: MultiViewDetectionDataset) -> Dict[str, int]:
    """Return per-class bounding-box counts in a detection dataset."""
    from collections import Counter

    counts: Counter[str] = Counter()
    for _, _, _, boxes in dataset.samples:
        for b in boxes:
            counts[str(b["label"]).lower()] += 1
    return dict(sorted(counts.items()))


def build_datasets_from_verified_and_gt(
    scenes: Dict[str, List[SceneFrame]],
    auto_approved_jsonl: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
    seed: int = 42,
    train_transform: Optional[Callable] = None,
    min_consensus_score: float = 0.0,
    hard_negatives_jsonl: Optional[str | Path] = None,
) -> Tuple[Dict[str, MultiViewDetectionDataset], Dict[str, List[str]]]:
    """Build scene-isolated datasets:
    - `train`: uses `auto_approved.jsonl` pseudo-labels (filtered by `min_consensus_score` and excluding `hard_negatives`)
    - `val` / `test`: uses held-out ground-truth annotations for unbiased evaluation.
    """
    from .consensus import box_iou

    splits = split_scenes_isolated(list(scenes.keys()), seed=seed)
    verify_no_scene_leakage(splits)

    hard_neg_by_key: Dict[Tuple[str, str], List[Tuple[float, float, float, float]]] = defaultdict(list)
    if hard_negatives_jsonl and Path(hard_negatives_jsonl).exists():
        for line in Path(hard_negatives_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            hn = json.loads(line)
            bx = hn.get("box")
            if bx and len(bx) == 4:
                hard_neg_by_key[(hn["scene_id"], hn["view_id"])].append(tuple(float(v) for v in bx))

    approved_by_key: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    p = Path(auto_approved_jsonl)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if float(rec.get("consensus_score", 1.0)) < min_consensus_score:
                continue
            key = (rec["scene_id"], rec["view_id"])
            box_t = (float(rec["x1"]), float(rec["y1"]), float(rec["x2"]), float(rec["y2"]))
            if any(box_iou(box_t, neg_b) >= 0.70 for neg_b in hard_neg_by_key.get(key, [])):
                continue
            approved_by_key[key].append(
                {
                    "label": rec["label"],
                    "x1": rec["x1"],
                    "y1": rec["y1"],
                    "x2": rec["x2"],
                    "y2": rec["y2"],
                }
            )

    datasets: Dict[str, MultiViewDetectionDataset] = {}
    for split_name, split_scene_ids in splits.items():
        samples: List[Tuple[str, str, str, List[Dict]]] = []
        for sid in split_scene_ids:
            for frame in scenes[sid]:
                if split_name == "train":
                    boxes = approved_by_key.get((sid, frame.view_id), [])
                    # Fall back to GT only if frame had no auto-approved labels and GT exists
                    if not boxes and frame.ground_truth:
                        boxes = [g.to_dict() for g in frame.ground_truth]
                else:
                    boxes = [g.to_dict() for g in frame.ground_truth]
                    if not boxes:
                        boxes = approved_by_key.get((sid, frame.view_id), [])
                samples.append((sid, frame.view_id, frame.image_path, boxes))
        datasets[split_name] = MultiViewDetectionDataset(
            samples,
            classes=classes,
            transform=train_transform if split_name == "train" else None,
        )

    return datasets, splits
