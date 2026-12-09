"""Perceptual dHash frame deduplication & cross-scene leakage guard."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from .schemas import SceneFrame


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) of an image."""
    with Image.open(image_path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def find_near_duplicate_frames(
    scenes: Dict[str, List[SceneFrame]],
    max_hamming_dist: int = 4,
) -> List[Dict[str, object]]:
    """Detect near-identical frames appearing across DIFFERENT `scene_id`s."""
    entries: List[Tuple[str, str, str, int]] = []
    for sid, frames in sorted(scenes.items()):
        for f in frames:
            entries.append((sid, f.view_id, f.image_path, compute_dhash(f.image_path)))

    duplicates: List[Dict[str, object]] = []
    for i in range(len(entries)):
        sid1, vid1, p1, h1 = entries[i]
        for j in range(i + 1, len(entries)):
            sid2, vid2, p2, h2 = entries[j]
            if sid1 == sid2:
                continue
            dist = hamming_distance(h1, h2)
            if dist <= max_hamming_dist:
                duplicates.append(
                    {
                        "scene_a": sid1,
                        "view_a": vid1,
                        "scene_b": sid2,
                        "view_b": vid2,
                        "hamming_distance": dist,
                        "path_a": p1,
                        "path_b": p2,
                    }
                )
    return duplicates
