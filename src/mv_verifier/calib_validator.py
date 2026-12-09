"""Camera calibration matrix validator (SO(3) orthogonality, chirality, and intrinsic bounds)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .schemas import CameraCalibration


def validate_calibration(calib: CameraCalibration, tol: float = 1e-3) -> Tuple[bool, List[str]]:
    """Verify intrinsics and SO(3) rotation validity for a `CameraCalibration`."""
    errors: List[str] = []
    k = np.asarray(calib.intrinsic, dtype=np.float64)
    r = np.asarray(calib.rotation, dtype=np.float64)
    t = np.asarray(calib.translation, dtype=np.float64)

    if k.shape != (3, 3):
        errors.append(f"intrinsic_shape:{k.shape}")
    else:
        if k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
            errors.append(f"non_positive_focal:{k[0,0]:.2f},{k[1,1]:.2f}")
        if not (0.0 <= k[0, 2] <= calib.image_width * 1.5 and 0.0 <= k[1, 2] <= calib.image_height * 1.5):
            errors.append(f"principal_point_out_of_bounds:({k[0,2]:.1f},{k[1,2]:.1f})")

    if r.shape != (3, 3):
        errors.append(f"rotation_shape:{r.shape}")
    else:
        ortho_err = float(np.max(np.abs(r.T @ r - np.eye(3))))
        if ortho_err > tol:
            errors.append(f"rotation_not_orthogonal:{ortho_err:.5f}")
        det_r = float(np.linalg.det(r))
        if abs(det_r - 1.0) > tol:
            errors.append(f"rotation_determinant_invalid:{det_r:.5f}")

    if t.shape != (3,) or not np.all(np.isfinite(t)):
        errors.append("translation_invalid")

    return len(errors) == 0, errors


def validate_rig_calibrations(calibs: Dict[str, CameraCalibration]) -> Dict[str, List[str]]:
    """Validate all views in a rig, returning only views with errors."""
    failures: Dict[str, List[str]] = {}
    for vid, cal in calibs.items():
        ok, errs = validate_calibration(cal)
        if not ok:
            failures[vid] = errs
    return failures
