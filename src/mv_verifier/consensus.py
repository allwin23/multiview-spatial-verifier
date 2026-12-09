"""Dual-model 2D consensus + cross-view 3D geometric verification.

Core 2D consensus functions (`box_iou`, `filter_dual_consensus`,
`filter_missing_non_overlapping`) are adapted from:
    evren-dual-verifier-auto-annotator (`src/dual_annotator/consensus.py`, MIT License)
and extended with 1-to-1 matching, label-conflict detection, cross-view 3D
projection checks, and structured dispute triage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import euclidean_distance_3d, is_physically_plausible, project_world_to_view
from .schemas import CameraCalibration, Detection2D, Detection3D, VerifiedAnnotation

Box = Tuple[float, float, float, float]


@dataclass
class ConsensusConfig:
    """Thresholds controlling 2D dual-verifier and 3D spatial acceptance."""

    min_iou_2d: float = 0.48
    min_primary_conf: float = 0.45
    min_vlm_conf: float = 0.28
    max_existing_iou: float = 0.15
    max_3d_distance_m: float = 2.5
    min_consensus_score: float = 0.55
    require_cross_view_when_visible: bool = True


def box_iou(b1: Box, b2: Box) -> float:
    """Compute intersection-over-union between two `[x1, y1, x2, y2]` boxes."""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    a1 = max(1e-9, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-9, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


def filter_dual_consensus(
    teacher_preds: List[Dict],
    vlm_preds: List[Dict],
    min_iou: float = 0.48,
    min_teacher_conf: float = 0.50,
    min_vlm_conf: float = 0.28,
) -> List[Dict]:
    """Keep bounding boxes independently confirmed by both Teacher and zero-shot VLM."""
    accepted = []
    for t in teacher_preds:
        if t["conf"] < min_teacher_conf:
            continue
        tb = (t["x1"], t["y1"], t["x2"], t["y2"])
        best_vlm = max(
            (
                v["conf"]
                for v in vlm_preds
                if v.get("label") == t.get("label")
                and box_iou(tb, (v["x1"], v["y1"], v["x2"], v["y2"])) >= min_iou
            ),
            default=0.0,
        )
        if best_vlm >= min_vlm_conf:
            out = dict(t)
            out["vlm_conf"] = best_vlm
            out["consensus_score"] = round((t["conf"] + best_vlm) / 2.0, 4)
            accepted.append(out)
    return accepted


def filter_missing_non_overlapping(
    candidates: List[Dict],
    existing_boxes: List[Box],
    max_existing_iou: float = 0.15,
) -> List[Dict]:
    """Filter candidate detections so only genuinely unannotated objects are proposed."""
    return [
        c
        for c in candidates
        if all(box_iou((c["x1"], c["y1"], c["x2"], c["y2"]), eb) < max_existing_iou for eb in existing_boxes)
    ]


def _match_vlm_detection(
    primary: Detection2D,
    vlm_dets: Sequence[Detection2D],
    min_iou: float,
) -> Tuple[Optional[Detection2D], float, bool]:
    """Find highest-IoU VLM detection in the same view, distinguishing label conflicts."""
    best_same: Optional[Detection2D] = None
    best_same_iou = 0.0
    best_any: Optional[Detection2D] = None
    best_any_iou = 0.0

    for v in vlm_dets:
        iou = box_iou(primary.box, v.box)
        if iou > best_any_iou:
            best_any = v
            best_any_iou = iou
        if v.label.lower() == primary.label.lower() and iou >= min_iou and iou > best_same_iou:
            best_same = v
            best_same_iou = iou

    if best_same is not None:
        return best_same, best_same_iou, False
    if best_any is not None and best_any_iou >= min_iou:
        return best_any, best_any_iou, True
    return None, best_any_iou, False


def _evaluate_cross_view_consistency(
    det3d: Detection3D,
    all_view_calibs: Dict[str, CameraCalibration],
    other_view_dets: Dict[str, List[Detection3D]],
    max_3d_distance_m: float,
) -> Tuple[float, int, int, List[str]]:
    """Verify whether `det3d` projected into overlapping views agrees with neighbor detections.

    Returns:
        `(spatial_score, supporting_matches, expected_visible_views, reasons)`
    """
    src_view = det3d.detection.view_id
    src_label = det3d.detection.label.lower()
    expected_visible = 0
    supporting_matches = 0
    reasons: List[str] = []

    plausible, size_reason = is_physically_plausible(det3d)
    if not plausible and size_reason is not None:
        reasons.append(f"depth_outlier({size_reason})")

    for other_vid, calib in all_view_calibs.items():
        if other_vid == src_view:
            continue
        proj = project_world_to_view(det3d.center_3d, calib)
        if proj is None:
            continue

        u, v, _ = proj
        # Avoid penalizing detections right on the extreme 15px image border where truncation happens
        margin = 15.0
        if not (margin <= u <= calib.image_width - margin and margin <= v <= calib.image_height - margin):
            continue

        expected_visible += 1
        candidates = other_view_dets.get(other_vid, [])
        best_dist = float("inf")
        matched = False
        for cand in candidates:
            if cand.detection.label.lower() != src_label:
                continue
            dist = euclidean_distance_3d(det3d.center_3d, cand.center_3d)
            if dist <= max_3d_distance_m:
                matched = True
                best_dist = min(best_dist, dist)
        if matched:
            supporting_matches += 1

    if expected_visible == 0:
        spatial_score = 0.80 if plausible else 0.25
    else:
        ratio = supporting_matches / float(expected_visible)
        spatial_score = (0.35 + 0.65 * ratio) if plausible else (0.20 * ratio)
        if supporting_matches == 0:
            reasons.append("cross_view_3d_mismatch")

    return round(spatial_score, 4), supporting_matches, expected_visible, reasons


def verify_multiview_scene(
    scene_id: str,
    primary_dets_3d: Dict[str, List[Detection3D]],
    vlm_dets_3d: Dict[str, List[Detection3D]],
    calibrations: Dict[str, CameraCalibration],
    config: Optional[ConsensusConfig] = None,
) -> List[VerifiedAnnotation]:
    """Run dual-verifier + cross-view 3D spatial verification across all views in a scene."""
    cfg = config or ConsensusConfig()
    results: List[VerifiedAnnotation] = []

    for view_id, prim_list in primary_dets_3d.items():
        vlm_list = vlm_dets_3d.get(view_id, [])
        vlm_2d = [d.detection for d in vlm_list]
        existing_boxes = [d.detection.box for d in prim_list]

        for det3d in prim_list:
            det = det3d.detection
            disputes: List[str] = []

            if det.conf < cfg.min_primary_conf:
                disputes.append("low_confidence")

            vlm_match, iou_val, is_label_conflict = _match_vlm_detection(
                det, vlm_2d, min_iou=cfg.min_iou_2d
            )
            if vlm_match is None:
                vlm_conf = 0.0
                disputes.append("vlm_disagreement")
            elif is_label_conflict:
                vlm_conf = vlm_match.conf
                disputes.append(f"label_conflict:{det.label}_vs_{vlm_match.label}")
            else:
                vlm_conf = vlm_match.conf
                if vlm_conf < cfg.min_vlm_conf:
                    disputes.append("low_vlm_confidence")

            spatial_score, matches_3d, expected_vis, spatial_reasons = _evaluate_cross_view_consistency(
                det3d=det3d,
                all_view_calibs=calibrations,
                other_view_dets=primary_dets_3d,
                max_3d_distance_m=cfg.max_3d_distance_m,
            )
            if not cfg.require_cross_view_when_visible:
                spatial_reasons = [r for r in spatial_reasons if r != "cross_view_3d_mismatch"]
            disputes.extend(spatial_reasons)

            # Combined consensus score weighting primary detector, VLM verifier, and 3D geometry
            vlm_term = 0.0 if is_label_conflict else vlm_conf
            consensus_score = round(
                0.40 * det.conf + 0.35 * vlm_term + 0.25 * spatial_score,
                4,
            )
            if consensus_score < cfg.min_consensus_score and "low_confidence" not in disputes:
                disputes.append("low_consensus_score")

            status = "auto_approved" if len(disputes) == 0 else "review_required"
            results.append(
                VerifiedAnnotation(
                    scene_id=scene_id,
                    view_id=view_id,
                    label=det.label,
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    primary_conf=round(det.conf, 4),
                    vlm_conf=round(vlm_conf, 4),
                    iou_2d=round(iou_val, 4),
                    center_3d=det3d.center_3d,
                    depth_m=det3d.depth_m,
                    width_m=det3d.width_m,
                    height_m=det3d.height_m,
                    spatial_consistency_score=spatial_score,
                    cross_view_matches=matches_3d,
                    consensus_score=consensus_score,
                    status=status,
                    dispute_reasons=disputes,
                    proposal_origin="dual_verified",
                )
            )

        # Stage 3 (from evren): Discover non-overlapping VLM candidates missed by primary detector
        for v_det3d in vlm_list:
            v_det = v_det3d.detection
            if v_det.conf < max(cfg.min_vlm_conf, 0.40):
                continue
            if all(box_iou(v_det.box, eb) < cfg.max_existing_iou for eb in existing_boxes):
                spatial_score, matches_3d, _, spatial_reasons = _evaluate_cross_view_consistency(
                    det3d=v_det3d,
                    all_view_calibs=calibrations,
                    other_view_dets=vlm_dets_3d,
                    max_3d_distance_m=cfg.max_3d_distance_m,
                )
                disputes = ["missing_box_proposal"] + spatial_reasons
                consensus_score = round(0.55 * v_det.conf + 0.45 * spatial_score, 4)
                results.append(
                    VerifiedAnnotation(
                        scene_id=scene_id,
                        view_id=view_id,
                        label=v_det.label,
                        x1=v_det.x1,
                        y1=v_det.y1,
                        x2=v_det.x2,
                        y2=v_det.y2,
                        primary_conf=0.0,
                        vlm_conf=round(v_det.conf, 4),
                        iou_2d=0.0,
                        center_3d=v_det3d.center_3d,
                        depth_m=v_det3d.depth_m,
                        width_m=v_det3d.width_m,
                        height_m=v_det3d.height_m,
                        spatial_consistency_score=spatial_score,
                        cross_view_matches=matches_3d,
                        consensus_score=consensus_score,
                        status="review_required",
                        dispute_reasons=disputes,
                        proposal_origin="missing_discovery",
                    )
                )

    return results
