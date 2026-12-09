"""Multi-view scene ingestion grouped by `scene_id` and `view_id`."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, UnidentifiedImageError

from .calibration import get_rig_preset, load_calibrations_from_json
from .schemas import CameraCalibration, GroundTruthBox, SceneFrame

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _inspect_image_size(img_path: Path) -> tuple[int, int]:
    """Open and verify image integrity, returning `(width, height)`."""
    if not img_path.exists():
        raise FileNotFoundError(f"Scene image does not exist: {img_path}")
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im2:
            w, h = im2.size
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Corrupt or unreadable image file '{img_path}': {exc}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions ({w}x{h}) for '{img_path}'")
    return w, h


def load_scenes(
    input_dir: str | Path,
    rig_preset: str = "synthetic_rig",
    est_rt: bool = False,
) -> Dict[str, List[SceneFrame]]:
    """Load multi-view scenes from `input_dir`.

    Supports two layouts:
    1. Manifest layout: `<input_dir>/manifest.json` containing scenes & view metadata.
    2. Directory layout: `<input_dir>/<scene_id>/<view_id>.(png|jpg)` with optional
       `calibration.json`, `depth/<view_id>.npy`, and `ground_truth.json`.
    """
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")

    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        return _load_from_manifest(root, manifest_path, default_rig=rig_preset, est_rt=est_rt)
    return _load_from_directory_tree(root, rig_preset=rig_preset, est_rt=est_rt)


def _load_from_manifest(
    root: Path,
    manifest_path: Path,
    default_rig: str,
    est_rt: bool,
) -> Dict[str, List[SceneFrame]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes_out: Dict[str, List[SceneFrame]] = defaultdict(list)

    for scene in data.get("scenes", []):
        scene_id = str(scene["scene_id"])
        rig_name = str(scene.get("rig_preset", default_rig))
        scene_calibs: Optional[Dict[str, CameraCalibration]] = None

        if "calibration_file" in scene:
            calib_path = (root / scene["calibration_file"]).resolve()
            scene_calibs = load_calibrations_from_json(calib_path)
        elif "calibration" in scene:
            scene_calibs = {
                vid: CameraCalibration(
                    view_id=vid,
                    intrinsic=cfg["intrinsic"],
                    rotation=cfg["rotation"],
                    translation=cfg["translation"],
                    image_width=int(cfg.get("image_width", 640)),
                    image_height=int(cfg.get("image_height", 384)),
                )
                for vid, cfg in scene["calibration"].items()
            }

        seen_views = set()
        for view in scene.get("views", []):
            view_id = str(view["view_id"])
            if view_id in seen_views:
                raise ValueError(f"Duplicate view_id '{view_id}' in scene '{scene_id}'")
            seen_views.add(view_id)

            img_path = Path(view["image_path"])
            if not img_path.is_absolute():
                img_path = (root / img_path).resolve()
            w, h = _inspect_image_size(img_path)

            if scene_calibs and view_id in scene_calibs:
                calib = scene_calibs[view_id]
                if calib.image_width != w or calib.image_height != h:
                    calib = CameraCalibration(
                        view_id=calib.view_id,
                        intrinsic=calib.intrinsic,
                        rotation=calib.rotation,
                        translation=calib.translation,
                        image_width=w,
                        image_height=h,
                    )
            else:
                preset = get_rig_preset(rig_name, est_rt=est_rt, image_size=(w, h))
                if view_id not in preset:
                    raise KeyError(
                        f"View '{view_id}' not found in rig preset '{rig_name}' and no calibration provided."
                    )
                calib = preset[view_id]

            depth_path = view.get("depth_path")
            if depth_path is not None:
                dp = Path(depth_path)
                if not dp.is_absolute():
                    dp = (root / dp).resolve()
                depth_path = str(dp)

            gt_boxes = [
                GroundTruthBox(
                    label=str(g["label"]),
                    x1=float(g["x1"]),
                    y1=float(g["y1"]),
                    x2=float(g["x2"]),
                    y2=float(g["y2"]),
                    center_3d=tuple(g["center_3d"]) if g.get("center_3d") else None,
                )
                for g in view.get("ground_truth", [])
            ]

            scenes_out[scene_id].append(
                SceneFrame(
                    scene_id=scene_id,
                    view_id=view_id,
                    image_path=str(img_path),
                    calibration=calib,
                    depth_path=depth_path,
                    ground_truth=gt_boxes,
                )
            )

    return dict(scenes_out)


def _load_from_directory_tree(
    root: Path,
    rig_preset: str,
    est_rt: bool,
) -> Dict[str, List[SceneFrame]]:
    scenes_out: Dict[str, List[SceneFrame]] = defaultdict(list)

    for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        scene_id = scene_dir.name
        calib_file = scene_dir / "calibration.json"
        custom_calibs = load_calibrations_from_json(calib_file) if calib_file.exists() else None

        gt_file = scene_dir / "ground_truth.json"
        gt_by_view: Dict[str, List[GroundTruthBox]] = defaultdict(list)
        if gt_file.exists():
            raw_gt = json.loads(gt_file.read_text(encoding="utf-8"))
            for vid, items in raw_gt.items():
                for g in items:
                    gt_by_view[vid].append(
                        GroundTruthBox(
                            label=str(g["label"]),
                            x1=float(g["x1"]),
                            y1=float(g["y1"]),
                            x2=float(g["x2"]),
                            y2=float(g["y2"]),
                            center_3d=tuple(g["center_3d"]) if g.get("center_3d") else None,
                        )
                    )

        img_files = sorted(
            p for p in scene_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for img_path in img_files:
            view_id = img_path.stem
            w, h = _inspect_image_size(img_path)
            if custom_calibs and view_id in custom_calibs:
                calib = custom_calibs[view_id]
            else:
                preset = get_rig_preset(rig_preset, est_rt=est_rt, image_size=(w, h))
                if view_id not in preset:
                    raise KeyError(f"View '{view_id}' missing from rig preset '{rig_preset}'.")
                calib = preset[view_id]

            depth_npy = scene_dir / "depth" / f"{view_id}.npy"
            depth_path = str(depth_npy.resolve()) if depth_npy.exists() else None

            scenes_out[scene_id].append(
                SceneFrame(
                    scene_id=scene_id,
                    view_id=view_id,
                    image_path=str(img_path.resolve()),
                    calibration=calib,
                    depth_path=depth_path,
                    ground_truth=gt_by_view.get(view_id, []),
                )
            )

    return dict(scenes_out)


def iter_scene_chunks(
    input_dir: str | Path,
    chunk_size: int = 10,
    rig_preset: str = "synthetic_rig",
    est_rt: bool = False,
):
    """Yield `(scene_id, frames)` slices of size `chunk_size` for memory-bounded batching."""
    all_scenes = load_scenes(input_dir, rig_preset=rig_preset, est_rt=est_rt)
    keys = sorted(all_scenes.keys())
    for i in range(0, len(keys), max(1, chunk_size)):
        batch_keys = keys[i : i + max(1, chunk_size)]
        yield {k: all_scenes[k] for k in batch_keys}
