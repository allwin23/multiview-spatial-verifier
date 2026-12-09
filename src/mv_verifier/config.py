"""Validated configuration models supporting JSON/env overrides."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ConsensusSettings(BaseModel):
    min_iou_2d: float = Field(default=0.48, ge=0.0, le=1.0)
    min_primary_conf: float = Field(default=0.45, ge=0.0, le=1.0)
    min_vlm_conf: float = Field(default=0.28, ge=0.0, le=1.0)
    max_existing_iou: float = Field(default=0.15, ge=0.0, le=1.0)
    max_3d_distance_m: float = Field(default=2.5, gt=0.0)
    min_consensus_score: float = Field(default=0.55, ge=0.0, le=1.0)
    require_cross_view_when_visible: bool = True


class PipelineSettings(BaseModel):
    rig_preset: Literal["synthetic_rig", "nuscenes", "waymo", "argoverse"] = "synthetic_rig"
    backend: Literal["lightweight", "hybrid", "hf"] = "lightweight"
    device: str = Field(default_factory=lambda: os.environ.get("MV_VERIFIER_DEVICE", "cpu"))
    checkpoint_path: Optional[str] = Field(default_factory=lambda: os.environ.get("MV_VERIFIER_CHECKPOINT"))
    vlm_model_id: str = "IDEA-Research/grounding-dino-base"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
    consensus: ConsensusSettings = Field(default_factory=ConsensusSettings)
    fuse_3d_clusters: bool = True

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PipelineSettings":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class TrainSettings(BaseModel):
    arch: Literal["fasterrcnn_mobilenet", "ssdlite_mobilenet"] = "fasterrcnn_mobilenet"
    epochs: int = Field(default=10, ge=1)
    batch_size: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    grad_accum_steps: int = Field(default=1, ge=1)
    early_stopping_patience: int = Field(default=5, ge=1)
    seed: int = 42
    pretrained_backbone: bool = True
    robust_aug: bool = False
