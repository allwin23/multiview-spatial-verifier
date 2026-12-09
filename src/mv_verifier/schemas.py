"""Typed domain schemas for multi-view ingestion, verification, triage, and metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple


@dataclass
class CameraCalibration:
    """Pinhole intrinsics and camera-to-ego extrinsics for a single view."""

    view_id: str
    intrinsic: List[List[float]]  # 3x3 K matrix
    rotation: List[List[float]]  # 3x3 R (camera-to-ego)
    translation: List[float]  # 3-element t (camera-to-ego)
    image_width: int = 640
    image_height: int = 384

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroundTruthBox:
    """Optional ground-truth 2D/3D annotation for evaluation splits."""

    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    center_3d: Optional[Tuple[float, float, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SceneFrame:
    """Single camera frame belonging to a multi-view scene."""

    scene_id: str
    view_id: str
    image_path: str
    calibration: CameraCalibration
    depth_path: Optional[str] = None
    ground_truth: List[GroundTruthBox] = field(default_factory=list)


@dataclass
class Detection2D:
    """2D bounding-box detection produced by a primary detector or VLM verifier."""

    scene_id: str
    view_id: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str = "primary"  # "primary" | "vlm"

    @property
    def box(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Detection3D:
    """2D detection lifted to 3D ego-frame coordinates using metric depth."""

    detection: Detection2D
    center_3d: Tuple[float, float, float]
    depth_m: float
    width_m: float
    height_m: float
    depth_std_m: float = 0.0
    truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class VerifiedAnnotation:
    """Result of dual-model + cross-view 3D spatial verification."""

    scene_id: str
    view_id: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    primary_conf: float
    vlm_conf: float
    iou_2d: float
    center_3d: Tuple[float, float, float]
    depth_m: float
    width_m: float
    height_m: float
    spatial_consistency_score: float
    cross_view_matches: int
    consensus_score: float
    status: Literal["auto_approved", "review_required"]
    dispute_reasons: List[str] = field(default_factory=list)
    proposal_origin: str = "dual_verified"  # "dual_verified" | "missing_discovery"
    truncated: bool = False
    annotation_id: str = ""
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusedObject3D:
    """Scene-level physical 3D object fused across one or more overlapping camera views."""

    object_id: str
    scene_id: str
    label: str
    center_3d: Tuple[float, float, float]
    width_m: float
    height_m: float
    confidence: float
    supporting_views: List[str]
    mean_ray_error_m: float = 0.0
    status: Literal["auto_approved", "review_required"] = "auto_approved"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReviewItem:
    """Structured review-queue entry written to review_queue.jsonl."""

    scene_id: str
    view_id: str
    image_path: str
    annotation: VerifiedAnnotation
    priority: Literal["high", "medium", "low"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "view_id": self.view_id,
            "image_path": self.image_path,
            "priority": self.priority,
            "dispute_reasons": self.annotation.dispute_reasons,
            "consensus_score": self.annotation.consensus_score,
            "annotation": self.annotation.to_dict(),
        }


@dataclass
class PipelineMetrics:
    """End-to-end auto-labeling, verification, and latency metrics."""

    total_scenes: int
    total_frames: int
    total_candidates: int
    auto_approved_count: int
    review_required_count: int
    missing_proposals_count: int
    auto_accept_rate: float
    disagreement_rate: float
    estimated_precision: Optional[float] = None
    estimated_recall: Optional[float] = None
    estimated_f1: Optional[float] = None
    baseline_precision: Optional[float] = None
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    dispute_breakdown: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
