"""Export fine-tuned PyTorch detector checkpoints to TorchScript with output parity verification."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch

from .detectors import DEFAULT_CLASSES, TorchvisionStudentDetector


def export_to_torchscript(
    checkpoint_path: str | Path,
    output_path: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
    device: str = "cpu",
    verify_parity: bool = True,
) -> Dict[str, object]:
    """Script a trained TorchVision student detector to TorchScript `.pt`."""
    detector = TorchvisionStudentDetector(
        checkpoint_path=checkpoint_path,
        classes=classes,
        device=device,
    )
    model = detector.model.eval()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        scripted = torch.jit.script(model)
        scripted.save(str(out))

    parity_ok = True
    max_box_diff = 0.0
    if verify_parity:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            warnings.simplefilter("ignore", category=UserWarning)
            reloaded = torch.jit.load(str(out), map_location=device)
            reloaded.eval()
            sample = [torch.rand(3, 320, 320, device=device)]
            with torch.inference_mode():
                eager_out = model(sample)[0]
                # TorchVision scripted detection models return (losses_dict, detections_list)
                _, ts_list = reloaded(sample)
                ts_out = ts_list[0]
        if eager_out["boxes"].numel() > 0 and ts_out["boxes"].numel() > 0:
            max_box_diff = float(torch.max(torch.abs(eager_out["boxes"] - ts_out["boxes"])).item())
            parity_ok = max_box_diff < 1e-3
        else:
            parity_ok = eager_out["boxes"].shape == ts_out["boxes"].shape

    return {
        "torchscript_path": str(out),
        "arch": detector.arch,
        "parity_verified": parity_ok,
        "max_box_diff": round(max_box_diff, 6),
    }
