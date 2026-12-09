# multiview-spatial-verifier

**Production Multi-View Consensus Auto-Labeler, 3D Spatial Consistency Verifier, Active-Learning PyTorch Fine-Tuner & FastAPI Service.**

Unifies and extends:
- **Upstream A:** [`kenantabak/evren-dual-verifier-auto-annotator`](https://github.com/kenantabak/evren-dual-verifier-auto-annotator) (MIT License) — dual-architecture 2D consensus (`Teacher` vs. zero-shot `GroundingDINO` VLM) and non-overlapping missing-box discovery.
- **Upstream B:** [`vbdi/Ego3D-Bench`](https://github.com/vbdi/Ego3D-Bench) (ICLR 2026, Gholami et al., `arXiv:2509.06266`) — calibrated multi-view camera rigs (`nuScenes`, `Waymo`, `Argoverse`), metric depth lifting (`Depth-Anything-V2`), `unproject()`, and 3D ego-frame cognitive mapping.

---

## Key Engineering Capabilities

- **Dual-Model + Cross-View 3D Verification (`consensus.py`, `geometry.py`, `depth_consistency.py`):**
  - Hungarian 1-to-1 bipartite matching (`scipy.optimize.linear_sum_assignment`) with class-synonym canonicalization.
  - Inner-50% median-core box depth lifting (avoiding center-pixel & boundary depth bleed), truncation-aware physical dimension priors, and cross-view 3D-to-2D projection + stereo depth agreement checks.
  - Scene-level 3D object clustering, ray-intersection error, and BEV NMS (`fusion.py`, `metrics_3d.py`).
  - Geometric road-plane depth scale estimation (`depth_calibration.py`) and SO(3) / intrinsic validation (`calib_validator.py`).
- **Active Learning & MLOps (`active_learning.py`, `review_ops.py`, `drift.py`, `dedup.py`, `error_analysis.py`):**
  - Scene-diversity-budgeted uncertainty sampling, human review resolution (`approve`, `relabel`, `adjust_box`, `reject`), hard-negative mining, and SHA256 dataset audit logs.
  - Perceptual `dHash` cross-scene duplicate detection, PSI distribution drift alerts, and error slicing by view, class, and depth bucket (`0–10m`, `10–20m`, `20m+`).
  - Standard **COCO JSON** and **YOLO `.txt`** exporters (`exporters.py`) + `Ego3D-Bench` JSONL adapter (`ego3d_adapter.py`).
- **PyTorch Training, Calibration & Export (`train_finetune.py`, `calibration_eval.py`, `export_model.py`, `robustness.py`):**
  - Scene-grouped `train`/`val`/`test` isolation (zero `scene_id` leakage), supporting `fasterrcnn_mobilenet` and `ssdlite_mobilenet`, CUDA `AMP`, gradient accumulation, early stopping, and resume-from-checkpoint.
  - Expected Calibration Error (`ECE`), validation F1 threshold sweep, Ego3D-Bench motion-blur/occlusion robustness evaluation, and TorchScript parity export.
- **Production FastAPI & Container Serving (`api.py`, `model_registry.py`, `jobs.py`, `security.py`, `Dockerfile`):**
  - Cached `DetectorRegistry`, multipart `/annotate-images`, async `/jobs/annotate`, `/review-queue/.../resolve`, `/export/coco`, `/drift-check`, `/experiments`, `/metrics` (Prometheus), `/livez`, `/readyz`, optional `X-API-Key` auth, and interactive HTML BEV/review UI (`/ui`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, 3D geometry derivations, and design trade-offs.

---

## Measured Benchmark Results (Reproducible Locally)

Measured via `scripts/run_benchmark.py --num-scenes 24 --epochs 12 --batch-size 4 --lr 5e-4` on a calibrated 3-view `synthetic_rig` (`72` frames across `24` scenes, CPU execution):

| Stage / Metric | Baseline / Before | Verified / After | Notes |
|---|---:|---:|---|
| **Auto-Label Precision (All / Held-Out Val)** | `68.15%` | **`100.00%` / `100.00%`** | Dual 2D + 3D spatial gate filters hallucinations & label swaps |
| **Auto-Accept Rate (All / Held-Out Val)** | — | **`54.14%` / `62.50%`** | `85/157` overall (`15/24` held-out val) auto-approved; remainder in `review_queue.jsonl` |
| **3D Fused Precision / ATE** | — | **`97.73%` / `0.257 m`** | `f1_3d = 63.70%` across BEV-fused multi-view clusters |
| **Held-Out Val `mAP@0.5` / `F1`** | `5.21% / 0.00%` | **`73.15%` / `82.14%`** | Scene-grouped split (`17` train / `4` val / `3` test scenes, zero leakage) |
| **Held-Out Test `mAP@0.5` / `F1`** | `7.13% / 0.00%` | **`62.59%` / `65.38%`** | Held-out `ECE = 0.1354`; occlusion retention = `82.92%` |
| **TorchScript Parity** | — | **`0.0` max diff** | Scripted `.pt` verified against eager PyTorch |
| **CPU Inference (`p50` / `p95`)** | `52.52 / 67.07 ms` | **`54.50 / 62.96 ms`** | Warm FastAPI `/evaluate` across all 72 frames: `49.11 / 71.42 ms` (`80.33% mAP@0.5`) |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hf]"

# Run full test suite (45 tests)
pytest -v

# Run end-to-end demo (generate -> verify -> train -> export TorchScript)
bash scripts/demo_quickstart.sh
```

### CLI Hub (`mv-cli`)
```bash
mv-cli run --input-dir artifacts/sample_scenes --output-dir artifacts/out --render-viz
mv-cli train --input-dir artifacts/sample_scenes --output-dir artifacts/train --auto-approved artifacts/out/auto_approved.jsonl --epochs 10 --pretrained-backbone --eval-robustness
mv-cli export-coco --input-jsonl artifacts/out/auto_approved.jsonl --output-json artifacts/out/coco.json
mv-cli export-torchscript --checkpoint artifacts/train/best_detector.pt --output artifacts/train/model.pt
mv-cli validate-rig --rig nuscenes
mv-cli dedup --input-dir artifacts/sample_scenes
mv-cli serve --host 0.0.0.0 --port 8000
```

### Docker
```bash
docker compose up --build
```

---

## Attribution & Licenses
See [UPSTREAM_ATTRIBUTION.md](UPSTREAM_ATTRIBUTION.md) and [LICENSE](LICENSE).
