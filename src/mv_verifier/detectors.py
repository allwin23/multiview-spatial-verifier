"""Detector and depth-estimator backends (PyTorch compact detector, GroundingDINO, Depth-Anything-V2, and lightweight CPU fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torchvision
import functools

from PIL import Image
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import functional as TF

from .schemas import Detection2D, SceneFrame

# Canonical label map shared by PyTorch student detector & synthetic/real scenes
DEFAULT_CLASSES: Tuple[str, ...] = ("__background__", "car", "person", "truck", "bicycle")


def build_compact_detector(
    num_classes: int = len(DEFAULT_CLASSES),
    pretrained_backbone: bool = False,
    arch: str = "fasterrcnn_mobilenet",
) -> torch.nn.Module:
    """Construct a compact TorchVision object detector suitable for fine-tuning and low-latency inference."""
    if arch == "fasterrcnn_mobilenet":
        weights = (
            torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
            if pretrained_backbone
            else None
        )
        backbone_weights = (
            torchvision.models.MobileNet_V3_Large_Weights.DEFAULT
            if not pretrained_backbone
            else None
        )
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=weights,
            weights_backbone=backbone_weights,
            box_score_thresh=0.05,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if arch == "ssdlite_mobilenet":
        weights = (
            torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            if pretrained_backbone
            else None
        )
        backbone_weights = (
            torchvision.models.MobileNet_V3_Large_Weights.DEFAULT
            if not pretrained_backbone
            else None
        )
        model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
            weights=weights,
            weights_backbone=backbone_weights,
        )
        in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
        num_anchors = model.anchor_generator.num_anchors_per_location()
        norm_layer = functools.partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
        model.head.classification_head = SSDLiteClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=num_classes,
            norm_layer=norm_layer,
        )
        return model

    raise ValueError(f"Unsupported compact detector architecture: {arch}")


class BaseDetector(ABC):
    """Abstract 2D detector interface."""

    @abstractmethod
    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        raise NotImplementedError


class BaseDepthEstimator(ABC):
    """Abstract metric depth estimator interface returning `(H, W)` float32 meters."""

    @abstractmethod
    def estimate_depth(self, frame: SceneFrame) -> np.ndarray:
        raise NotImplementedError


class TorchvisionStudentDetector(BaseDetector):
    """Compact PyTorch detector (domain teacher / fine-tuned student)."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        classes: Sequence[str] = DEFAULT_CLASSES,
        device: str = "cpu",
        score_threshold: float = 0.25,
        source_name: str = "primary",
        arch: str = "fasterrcnn_mobilenet",
    ) -> None:
        self.classes = list(classes)
        self.device = torch.device(device)
        self.score_threshold = score_threshold
        self.source_name = source_name

        state = None
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and "arch" in state:
                arch = str(state["arch"])
            if isinstance(state, dict) and "classes" in state:
                self.classes = list(state["classes"])

        self.arch = arch
        self.model = build_compact_detector(
            num_classes=len(self.classes), pretrained_backbone=False, arch=self.arch
        )
        if state is not None:
            model_state = state.get("model_state_dict", state)
            self.model.load_state_dict(model_state)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        with Image.open(frame.image_path) as im:
            img_rgb = im.convert("RGB")
        tensor = TF.to_tensor(img_rgb).to(self.device)
        outputs = self.model([tensor])[0]

        dets: List[Detection2D] = []
        boxes = outputs["boxes"].detach().cpu().tolist()
        scores = outputs["scores"].detach().cpu().tolist()
        labels = outputs["labels"].detach().cpu().tolist()

        for box, score, cls_idx in zip(boxes, scores, labels):
            if score < self.score_threshold:
                continue
            if cls_idx <= 0 or cls_idx >= len(self.classes):
                continue
            dets.append(
                Detection2D(
                    scene_id=frame.scene_id,
                    view_id=frame.view_id,
                    label=self.classes[cls_idx],
                    x1=round(float(box[0]), 2),
                    y1=round(float(box[1]), 2),
                    x2=round(float(box[2]), 2),
                    y2=round(float(box[3]), 2),
                    conf=round(float(score), 4),
                    source=self.source_name,
                )
            )
        return dets


class GroundingDINOVerifier(BaseDetector):
    """Zero-shot GroundingDINO VLM verifier adapted from Ego3D-VLM (`models/qwen2.5_vl_ego3dvlm.py`)."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        prompts: Sequence[str] = ("car", "person", "truck", "bicycle"),
        box_threshold: float = 0.32,
        text_threshold: float = 0.25,
        device: str = "cpu",
    ) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device(device)
        self.prompts = [list(prompts)]
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        with Image.open(frame.image_path) as im:
            img = im.convert("RGB")
        target_sizes = [(img.height, img.width)]
        inputs = self.processor(images=img, text=self.prompts, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=target_sizes,
        )[0]

        dets: List[Detection2D] = []
        pred_labels = results.get("text_labels") or results.get("labels", [])
        for box, score, label in zip(results["boxes"], results["scores"], pred_labels):
            b = [round(float(x), 2) for x in box.tolist()]
            dets.append(
                Detection2D(
                    scene_id=frame.scene_id,
                    view_id=frame.view_id,
                    label=str(label).strip().lower(),
                    x1=b[0],
                    y1=b[1],
                    x2=b[2],
                    y2=b[3],
                    conf=round(float(score.item()), 4),
                    source="vlm",
                )
            )
        return dets


class DepthAnythingV2Estimator(BaseDepthEstimator):
    """Metric depth estimator adapted from Ego3D-VLM (`Depth-Anything-V2-Metric`)."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        scale: float = 1.0,
        device: str = "cpu",
    ) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device)
        self.scale = scale
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def estimate_depth(self, frame: SceneFrame) -> np.ndarray:
        if frame.depth_path and Path(frame.depth_path).exists():
            return np.load(frame.depth_path).astype(np.float32)

        with Image.open(frame.image_path) as im:
            img = im.convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        pred = self.model(**inputs).predicted_depth
        interp = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=(img.height, img.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        return (interp.cpu().numpy() * self.scale).astype(np.float32)


class LoadedDepthEstimator(BaseDepthEstimator):
    """Loads precomputed `.npy` depth maps or estimates smooth fallback depth."""

    def estimate_depth(self, frame: SceneFrame) -> np.ndarray:
        if frame.depth_path and Path(frame.depth_path).exists():
            return np.load(frame.depth_path).astype(np.float32)
        h = frame.calibration.image_height
        w = frame.calibration.image_width
        # Simple perspective ground-plane prior (closer at bottom, farther near horizon)
        y = np.linspace(35.0, 5.0, h, dtype=np.float32)[:, None]
        return np.repeat(y, w, axis=1)


class ColorBlobLightweightDetector(BaseDetector):
    """Fast CPU-only color/contour detector for local smoke tests and active-learning baselines.

    Detects distinct foreground objects rendered against road/sky backgrounds by HSV
    color segmentation and aspect-ratio classification (`car`, `person`, `truck`).
    """

    def __init__(self, source_name: str = "primary", min_area: int = 180) -> None:
        self.source_name = source_name
        self.min_area = min_area

    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        bgr = cv2.imread(frame.image_path)
        if bgr is None:
            return []
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Foreground objects have higher saturation than neutral road/sky background
        sat_mask = cv2.inRange(hsv, (0, 65, 45), (180, 255, 255))
        kernel = np.ones((3, 3), np.uint8)
        sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dets: List[Detection2D] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < self.min_area:
                continue
            roi_hsv = hsv[y : y + bh, x : x + bw]
            mean_hue = float(np.mean(roi_hsv[:, :, 0]))
            mean_sat = float(np.mean(roi_hsv[:, :, 1]))
            aspect = bw / max(1.0, float(bh))

            # Hue + aspect heuristic matching rendered scene palette:
            # Red/Blue/Yellow vehicles vs Cyan/Green/Orange pedestrians
            if aspect < 0.72 and bh > bw:
                label = "person"
            elif area > 5500 and (10 <= mean_hue <= 28):
                label = "truck"
            else:
                label = "car"

            conf = min(0.95, 0.52 + (mean_sat / 255.0) * 0.35 + min(0.08, area / 40000.0))
            dets.append(
                Detection2D(
                    scene_id=frame.scene_id,
                    view_id=frame.view_id,
                    label=label,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + bw),
                    y2=float(y + bh),
                    conf=round(conf, 4),
                    source=self.source_name,
                )
            )
        return dets


class PrecomputedManifestDetector(BaseDetector):
    """Loads candidate detections from a JSON file `{scene_id: {view_id: [dict...]}}`."""

    def __init__(self, json_path: str | Path, source_name: str = "vlm") -> None:
        import json

        self.source_name = source_name
        self.data: Dict[str, Dict[str, List[Dict]]] = json.loads(
            Path(json_path).read_text(encoding="utf-8")
        )

    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        items = self.data.get(frame.scene_id, {}).get(frame.view_id, [])
        return [
            Detection2D(
                scene_id=frame.scene_id,
                view_id=frame.view_id,
                label=str(d["label"]),
                x1=float(d["x1"]),
                y1=float(d["y1"]),
                x2=float(d["x2"]),
                y2=float(d["y2"]),
                conf=float(d["conf"]),
                source=self.source_name,
            )
            for d in items
        ]
