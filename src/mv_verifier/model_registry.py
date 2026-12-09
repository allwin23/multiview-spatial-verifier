"""Thread-safe detector model cache eliminating per-request checkpoint reloads."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

from .detectors import DEFAULT_CLASSES, TorchvisionStudentDetector


class DetectorRegistry:
    """Caches `TorchvisionStudentDetector` instances keyed by `(checkpoint, device, arch)`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[Optional[str], str, str], TorchvisionStudentDetector] = {}

    def get_detector(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device: str = "cpu",
        arch: str = "fasterrcnn_mobilenet",
        score_threshold: float = 0.05,
    ) -> TorchvisionStudentDetector:
        ckpt_key = str(Path(checkpoint_path).resolve()) if checkpoint_path else None
        key = (ckpt_key, device, arch)
        with self._lock:
            det = self._cache.get(key)
            if det is None:
                det = TorchvisionStudentDetector(
                    checkpoint_path=ckpt_key,
                    classes=DEFAULT_CLASSES,
                    device=device,
                    score_threshold=score_threshold,
                    arch=arch,
                )
                self._cache[key] = det
            else:
                det.score_threshold = score_threshold
            return det

    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
