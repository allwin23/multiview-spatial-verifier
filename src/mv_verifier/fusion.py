"""Cross-view 3D object clustering, BEV NMS, and ray-consistency fusion."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence

from .geometry import compute_ray_to_point_distance, euclidean_distance_3d
from .schemas import CameraCalibration, Detection2D, FusedObject3D, VerifiedAnnotation


def bev_nms(
    objects: Sequence[FusedObject3D],
    min_center_dist_m: float = 1.8,
) -> List[FusedObject3D]:
    """Suppress duplicate 3D objects of the same class within `min_center_dist_m` in BEV."""
    ordered = sorted(objects, key=lambda o: o.confidence, reverse=True)
    kept: List[FusedObject3D] = []
    for obj in ordered:
        duplicate = any(
            obj.label == k.label and euclidean_distance_3d(obj.center_3d, k.center_3d) < min_center_dist_m
            for k in kept
        )
        if not duplicate:
            kept.append(obj)
    return kept


def fuse_multiview_objects(
    scene_id: str,
    annotations: Sequence[VerifiedAnnotation],
    calibrations: Dict[str, CameraCalibration],
    max_cluster_dist_m: float = 2.5,
    include_review_items: bool = False,
) -> List[FusedObject3D]:
    """Cluster multi-view detections of the same physical 3D object into unified `FusedObject3D`s.

    Computes a confidence-weighted 3D centroid and mean ray-intersection error across
    all supporting camera views, then applies BEV non-maximum suppression.
    """
    candidates = [
        a
        for a in annotations
        if a.scene_id == scene_id and (include_review_items or a.status == "auto_approved")
    ]
    if not candidates:
        return []

    # Sort descending by consensus score for deterministic greedy clustering
    candidates.sort(key=lambda a: a.consensus_score, reverse=True)
    clusters: List[List[VerifiedAnnotation]] = []

    for ann in candidates:
        placed = False
        for cluster in clusters:
            anchor = cluster[0]
            if anchor.label != ann.label:
                continue
            # Avoid clustering two boxes from the exact same camera view
            if any(member.view_id == ann.view_id for member in cluster):
                continue
            if euclidean_distance_3d(anchor.center_3d, ann.center_3d) <= max_cluster_dist_m:
                cluster.append(ann)
                placed = True
                break
        if not placed:
            clusters.append([ann])

    fused: List[FusedObject3D] = []
    for idx, cluster in enumerate(clusters):
        weights = [max(1e-3, m.consensus_score) for m in cluster]
        w_sum = sum(weights)
        cx = sum(m.center_3d[0] * w for m, w in zip(cluster, weights)) / w_sum
        cy = sum(m.center_3d[1] * w for m, w in zip(cluster, weights)) / w_sum
        cz = sum(m.center_3d[2] * w for m, w in zip(cluster, weights)) / w_sum
        centroid = (round(cx, 3), round(cy, 3), round(cz, 3))

        ray_errors: List[float] = []
        for m in cluster:
            calib = calibrations.get(m.view_id)
            if calib is not None:
                det2d = Detection2D(
                    scene_id=m.scene_id,
                    view_id=m.view_id,
                    label=m.label,
                    x1=m.x1,
                    y1=m.y1,
                    x2=m.x2,
                    y2=m.y2,
                    conf=m.consensus_score,
                )
                ray_errors.append(compute_ray_to_point_distance(det2d, centroid, calib))

        mean_ray_err = round(sum(ray_errors) / len(ray_errors), 4) if ray_errors else 0.0
        mean_w = round(sum(m.width_m for m in cluster) / len(cluster), 3)
        mean_h = round(sum(m.height_m for m in cluster) / len(cluster), 3)
        conf = round(max(m.consensus_score for m in cluster), 4)
        views = sorted({m.view_id for m in cluster})
        status = "auto_approved" if all(m.status == "auto_approved" for m in cluster) else "review_required"
        obj_id = hashlib.sha1(f"{scene_id}:{idx}:{cluster[0].label}".encode("utf-8")).hexdigest()[:12]

        fused.append(
            FusedObject3D(
                object_id=obj_id,
                scene_id=scene_id,
                label=cluster[0].label,
                center_3d=centroid,
                width_m=mean_w,
                height_m=mean_h,
                confidence=conf,
                supporting_views=views,
                mean_ray_error_m=mean_ray_err,
                status=status,
            )
        )

    return bev_nms(fused)
