"""Cross-view stereo/depth consistency checking across overlapping camera views."""

from __future__ import annotations

from typing import Dict, List, Optional

from .geometry import euclidean_distance_3d, project_world_to_view
from .schemas import CameraCalibration, Detection3D


def check_cross_view_depth_agreement(
    det3d: Detection3D,
    neighbor_dets_3d: Dict[str, List[Detection3D]],
    calibrations: Dict[str, CameraCalibration],
    max_depth_discrepancy_ratio: float = 0.30,
    max_3d_distance_m: float = 2.5,
) -> Dict[str, object]:
    """Compare `det3d`'s estimated depth against reprojected depth from matching neighbor views."""
    src_view = det3d.detection.view_id
    src_label = det3d.detection.label.lower()
    discrepancies: List[Dict[str, float | str]] = []

    for vid, candidates in neighbor_dets_3d.items():
        if vid == src_view or vid not in calibrations:
            continue
        calib = calibrations[vid]
        for cand in candidates:
            if cand.detection.label.lower() != src_label:
                continue
            dist_3d = euclidean_distance_3d(det3d.center_3d, cand.center_3d)
            if dist_3d > max_3d_distance_m:
                continue
            proj = project_world_to_view(det3d.center_3d, calib)
            if proj is None:
                continue
            _, _, expected_z_in_neighbor = proj
            rel_err = abs(cand.depth_m - expected_z_in_neighbor) / max(0.5, expected_z_in_neighbor)
            discrepancies.append(
                {
                    "neighbor_view": vid,
                    "expected_z_m": round(expected_z_in_neighbor, 3),
                    "observed_z_m": round(cand.depth_m, 3),
                    "rel_error": round(rel_err, 4),
                }
            )

    max_rel = max((float(d["rel_error"]) for d in discrepancies), default=0.0)
    consistent = max_rel <= max_depth_discrepancy_ratio
    return {
        "consistent": consistent,
        "comparisons": len(discrepancies),
        "max_relative_depth_error": round(max_rel, 4),
        "details": discrepancies,
    }
