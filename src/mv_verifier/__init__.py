"""multiview-spatial-verifier: Multi-view consensus auto-annotation and 3D spatial grounding."""

from .consensus import (
    box_iou,
    filter_dual_consensus,
    filter_missing_non_overlapping,
    verify_multiview_scene,
)
from .schemas import (
    CameraCalibration,
    Detection2D,
    Detection3D,
    GroundTruthBox,
    PipelineMetrics,
    ReviewItem,
    SceneFrame,
    VerifiedAnnotation,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CameraCalibration",
    "Detection2D",
    "Detection3D",
    "GroundTruthBox",
    "PipelineMetrics",
    "ReviewItem",
    "SceneFrame",
    "VerifiedAnnotation",
    "box_iou",
    "filter_dual_consensus",
    "filter_missing_non_overlapping",
    "verify_multiview_scene",
]
