"""Adapter converting Ego3D-Bench JSONL / sample records into calibrated `SceneFrame`s."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from PIL import Image

from .calibration import get_rig_preset
from .schemas import SceneFrame

EGO3D_VIEW_ORDER: Dict[str, List[str]] = {
    "nuscenes": ["Front_Left", "Front", "Front_Right", "Back_Right", "Back", "Back_Left"],
    "waymo": ["Front", "Front_Left", "Side_Left", "Front_Right", "Side_Right"],
    "argoverse": ["Front_Left", "Front", "Front_Right", "Side_Right", "Back_Right", "Back_Left", "Side_Left"],
}


def load_ego3d_bench_samples(
    samples: Iterable[Dict] | str | Path,
    image_root: str | Path,
    est_rt: bool = False,
) -> Dict[str, List[SceneFrame]]:
    """Convert Ego3D-Bench sample dicts (or JSONL file) into `Dict[scene_id, List[SceneFrame]]`."""
    if isinstance(samples, (str, Path)):
        p = Path(samples)
        records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        records = list(samples)

    root = Path(image_root)
    scenes: Dict[str, List[SceneFrame]] = {}

    for idx, rec in enumerate(records):
        source = str(rec.get("source", "nuscenes")).lower()
        scene_id = str(rec.get("scene_id") or rec.get("id") or f"ego3d_{source}_{idx:04d}")
        img_map: Dict[str, str] = rec.get("images", {})
        view_order = EGO3D_VIEW_ORDER.get(source, sorted(img_map.keys()))

        frames: List[SceneFrame] = []
        for view_id in view_order:
            rel_path = img_map.get(view_id)
            if not rel_path:
                continue
            full_path = (root / rel_path).resolve()
            if not full_path.exists():
                raise FileNotFoundError(f"Ego3D-Bench image missing: {full_path}")
            with Image.open(full_path) as im:
                w, h = im.size

            calibs = get_rig_preset(source, est_rt=est_rt, image_size=(w, h))
            if view_id not in calibs:
                raise KeyError(f"View '{view_id}' not found in Ego3D rig '{source}'")

            frames.append(
                SceneFrame(
                    scene_id=scene_id,
                    view_id=view_id,
                    image_path=str(full_path),
                    calibration=calibs[view_id],
                )
            )
        if frames:
            scenes[scene_id] = frames

    return scenes
