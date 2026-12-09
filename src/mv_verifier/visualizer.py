"""Visual annotation overlay renderer for debugging and review inspection."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import cv2

from .schemas import SceneFrame, VerifiedAnnotation


def render_annotated_frames(
    annotations: Iterable[VerifiedAnnotation],
    frame_lookup: Dict[tuple, SceneFrame],
    output_dir: str | Path,
    max_frames: int = 30,
) -> List[str]:
    """Draw verified/disputed 2D boxes and 3D depth tags onto copies of scene frames."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    by_frame: Dict[tuple, List[VerifiedAnnotation]] = defaultdict(list)
    for ann in annotations:
        by_frame[(ann.scene_id, ann.view_id)].append(ann)

    saved_paths: List[str] = []
    for (sid, vid), anns in sorted(by_frame.items())[:max_frames]:
        frame = frame_lookup.get((sid, vid))
        if frame is None:
            continue
        img = cv2.imread(frame.image_path)
        if img is None:
            continue

        for a in anns:
            color = (40, 180, 40) if a.status == "auto_approved" else (35, 35, 220)
            p1 = (int(round(a.x1)), int(round(a.y1)))
            p2 = (int(round(a.x2)), int(round(a.y2)))
            cv2.rectangle(img, p1, p2, color, 2)
            tag = f"{a.label} {a.consensus_score:.2f} | z={a.depth_m:.1f}m"
            ty = max(14, p1[1] - 6)
            cv2.putText(img, tag, (p1[0], ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        out_file = out / f"{sid}__{vid}.png"
        cv2.imwrite(str(out_file), img)
        saved_paths.append(str(out_file))

    return saved_paths
