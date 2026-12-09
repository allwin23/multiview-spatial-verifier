# Upstream Attribution & License Notice

`multiview-spatial-verifier` unifies and extends concepts and utilities from two open-source upstream repositories. We preserve clear attribution and license boundaries below.

## 1. Upstream A: `evren-dual-verifier-auto-annotator`
- **Repository:** https://github.com/kenantabak/evren-dual-verifier-auto-annotator
- **Author:** Kenan Tabak
- **License:** MIT License (`Copyright (c) 2026 Kenan Tabak`)
- **Adapted Components:**
  - `src/dual_annotator/consensus.py` (`box_iou`, `filter_dual_consensus`, `filter_missing_non_overlapping`) → extended in `src/mv_verifier/consensus.py` with structured dispute tagging (`vlm_disagreement`, `low_confidence`, `cross_view_3d_mismatch`, `depth_outlier`), non-max-suppression / greedy matching, and fusion with 3D spatial consistency scores.
  - `tests/test_consensus.py` → preserved and expanded in `tests/test_consensus.py`.

## 2. Upstream B: `Ego3D-Bench` (Ego3D-VLM)
- **Repository:** https://github.com/vbdi/Ego3D-Bench
- **Authors:** Mohsen Gholami, Ahmad Rezaei, Zhou Weimin, Sitong Mao, Shunbo Zhou, Yong Zhang, Mohammad Akbari (*Spatial Reasoning with Vision-Language Models in Ego-Centric Multi-View Scenes*, arXiv:2509.06266, ICLR 2026)
- **License Status:** Upstream repository does not currently include a `LICENSE` file (`licenseInfo: null` on GitHub). Only clean mathematical/camera-rig concepts and explicit citations are adapted here; no large benchmark weights or dataset images are redistributed.
- **Adapted Components:**
  - `utils/cam_info.py` (`camera_info`, `estimate_rt` for `nuscenes`, `waymo`, `argoverse`) → refactored and type-checked in `src/mv_verifier/calibration.py` (fixing upstream syntax/shape quirks such as 3x4 Argoverse intrinsics and missing-comma translation literals in Waymo).
  - `utils/common.py` (`unproject`, `pad_images`, `plot_cog_map`) → refactored in `src/mv_verifier/geometry.py` and `src/mv_verifier/report.py` with vectorized 3D unprojection, physical bounding-box dimension estimation (`pixel_w * Z / fx`), and cross-view 3D-to-2D reprojection consistency checks.
  - `models/qwen2.5_vl_ego3dvlm.py` (GroundingDINO + Depth-Anything-V2 inference orchestration) → encapsulated behind clean detector/depth interfaces in `src/mv_verifier/detectors.py`.

## 3. External Pretrained Model Ecosystems
- **GroundingDINO:** `IDEA-Research/grounding-dino-base` (Apache-2.0) via Hugging Face `transformers`
- **Depth-Anything-V2-Metric:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` (Apache-2.0) via Hugging Face `transformers`
- **TorchVision Backbones:** `ssdlite320_mobilenet_v3_large` / `fasterrcnn_mobilenet_v3_large_320_fpn` (BSD-3-Clause)
