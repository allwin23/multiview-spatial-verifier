"""Detection-safe training augmentations and Ego3D-Bench robustness corruptions."""

from __future__ import annotations

import random
from typing import Dict, Tuple

import cv2
import numpy as np
import torch


def random_horizontal_flip(
    image: torch.Tensor,
    target: Dict[str, torch.Tensor],
    p: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Flip `(C, H, W)` image tensor and update `[x1, y1, x2, y2]` bounding boxes."""
    if random.random() >= p:
        return image, target
    _, _, w = image.shape
    flipped = torch.flip(image, dims=[2])
    new_target = dict(target)
    boxes = target["boxes"].clone()
    if boxes.numel() > 0:
        old_x1 = boxes[:, 0].clone()
        old_x2 = boxes[:, 2].clone()
        boxes[:, 0] = float(w) - old_x2
        boxes[:, 2] = float(w) - old_x1
        new_target["boxes"] = boxes
    return flipped, new_target


def apply_brightness_contrast(image: torch.Tensor, jitter: float = 0.15) -> torch.Tensor:
    """Apply mild multiplicative contrast and additive brightness jitter in `[0, 1]`."""
    alpha = 1.0 + random.uniform(-jitter, jitter)
    beta = random.uniform(-jitter * 0.5, jitter * 0.5)
    return torch.clamp(image * alpha + beta, 0.0, 1.0)


def apply_motion_blur_tensor(image: torch.Tensor, degree: int = 9, angle: float = 0.0) -> torch.Tensor:
    """Apply directional motion blur adapted from Ego3D-Bench `utils/common.py`."""
    np_img = (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    kernel = np.zeros((degree, degree), dtype=np.float32)
    kernel[int((degree - 1) / 2), :] = np.ones(degree, dtype=np.float32) / float(degree)
    rot_mat = cv2.getRotationMatrix2D((degree / 2.0, degree / 2.0), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot_mat, (degree, degree))
    blurred = cv2.filter2D(np_img, -1, kernel)
    return torch.from_numpy(blurred.astype(np.float32) / 255.0).permute(2, 0, 1)


def apply_occlusion_tensor(image: torch.Tensor, occlusion_percent: float = 15.0) -> torch.Tensor:
    """Add random rectangular occlusion patches adapted from Ego3D-Bench `utils/common.py`."""
    out = image.clone()
    _, h, w = out.shape
    target_area = (h * w) * (occlusion_percent / 100.0)
    covered = 0.0
    for _ in range(12):
        if covered >= target_area:
            break
        pw = random.randint(max(8, w // 16), max(12, w // 6))
        ph = random.randint(max(8, h // 16), max(12, h // 6))
        x0 = random.randint(0, max(0, w - pw))
        y0 = random.randint(0, max(0, h - ph))
        out[:, y0 : y0 + ph, x0 : x0 + pw] = 0.0
        covered += pw * ph
    return out


class DetectionTransform:
    """Composable transform applied in `MultiViewDetectionDataset` during training."""

    def __init__(self, flip_prob: float = 0.5, jitter: float = 0.12, robust_aug: bool = False) -> None:
        self.flip_prob = flip_prob
        self.jitter = jitter
        self.robust_aug = robust_aug

    def __call__(
        self,
        image: torch.Tensor,
        target: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image, target = random_horizontal_flip(image, target, p=self.flip_prob)
        if self.jitter > 0:
            image = apply_brightness_contrast(image, jitter=self.jitter)
        if self.robust_aug and random.random() < 0.25:
            image = apply_motion_blur_tensor(image, degree=7, angle=random.uniform(-25, 25))
        if self.robust_aug and random.random() < 0.25:
            image = apply_occlusion_tensor(image, occlusion_percent=10.0)
        return image, target
