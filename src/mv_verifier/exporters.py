"""Dataset exporters converting verified `auto_approved.jsonl` splits to COCO JSON and YOLO txt."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from .detectors import DEFAULT_CLASSES


def _load_jsonl(path: str | Path, allow_missing: bool = False) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        if allow_missing:
            return []
        raise FileNotFoundError(f"Annotation JSONL not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def export_to_coco(
    auto_approved_jsonl: str | Path,
    output_json: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
) -> Dict[str, object]:
    """Export `auto_approved.jsonl` records into standard COCO object detection JSON."""
    records = _load_jsonl(auto_approved_jsonl)
    cat_map = {name.lower(): idx for idx, name in enumerate(classes) if name != "__background__"}

    categories = [{"id": cid, "name": name} for name, cid in sorted(cat_map.items(), key=lambda kv: kv[1])]
    images: List[Dict] = []
    annotations: List[Dict] = []
    img_id_by_key: Dict[tuple, int] = {}

    for rec in records:
        key = (rec["scene_id"], rec["view_id"])
        if key not in img_id_by_key:
            img_id = len(images) + 1
            img_id_by_key[key] = img_id
            images.append(
                {
                    "id": img_id,
                    "file_name": rec.get("image_path") or f"{rec['scene_id']}/{rec['view_id']}.png",
                    "width": int(rec.get("image_width", 640)),
                    "height": int(rec.get("image_height", 384)),
                    "scene_id": rec["scene_id"],
                    "view_id": rec["view_id"],
                }
            )
        label = str(rec["label"]).lower()
        if label not in cat_map:
            continue
        x1, y1, x2, y2 = float(rec["x1"]), float(rec["y1"]), float(rec["x2"]), float(rec["y2"])
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": img_id_by_key[key],
                "category_id": cat_map[label],
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
                "score": float(rec.get("consensus_score", 1.0)),
                "center_3d": rec.get("center_3d"),
            }
        )

    coco = {
        "info": {"description": "multiview-spatial-verifier auto-approved COCO export", "version": "1.0"},
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return {"images": len(images), "annotations": len(annotations), "output": str(out)}


def export_to_yolo(
    auto_approved_jsonl: str | Path,
    output_dir: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
) -> Dict[str, object]:
    """Export `auto_approved.jsonl` records into YOLO normalized `<scene>_<view>.txt` files."""
    records = _load_jsonl(auto_approved_jsonl)
    cls_list = [c for c in classes if c != "__background__"]
    cls_to_id = {c.lower(): idx for idx, c in enumerate(cls_list)}

    by_frame: Dict[tuple, List[str]] = defaultdict(list)
    for rec in records:
        label = str(rec["label"]).lower()
        if label not in cls_to_id:
            continue
        iw = float(rec.get("image_width", 640))
        ih = float(rec.get("image_height", 384))
        x1, y1, x2, y2 = float(rec["x1"]), float(rec["y1"]), float(rec["x2"]), float(rec["y2"])
        cx = ((x1 + x2) / 2.0) / iw
        cy = ((y1 + y2) / 2.0) / ih
        bw = max(1e-4, (x2 - x1) / iw)
        bh = max(1e-4, (y2 - y1) / ih)
        by_frame[(rec["scene_id"], rec["view_id"])].append(
            f"{cls_to_id[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        )

    out = Path(output_dir)
    labels_dir = out / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(cls_list) + "\n", encoding="utf-8")

    for (sid, vid), lines in by_frame.items():
        (labels_dir / f"{sid}__{vid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"files_written": len(by_frame), "output_dir": str(out)}
