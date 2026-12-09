# multiview-spatial-verifier

**Multi-View Consensus Auto-Labeler, 3D Spatial Consistency Verifier, PyTorch Fine-Tuner & FastAPI Service.**

Unifies and extends:
- **Upstream A:** [`kenantabak/evren-dual-verifier-auto-annotator`](https://github.com/kenantabak/evren-dual-verifier-auto-annotator) (MIT License) — dual-architecture 2D consensus (`Teacher` vs. zero-shot `GroundingDINO` VLM) and non-overlapping missing-box discovery.
- **Upstream B:** [`vbdi/Ego3D-Bench`](https://github.com/vbdi/Ego3D-Bench) (ICLR 2026, Gholami et al., `arXiv:2509.06266`) — calibrated multi-view camera rigs (`nuScenes`, `Waymo`, `Argoverse`), metric depth lifting (`Depth-Anything-V2`), `unproject()`, and 3D ego-frame cognitive mapping.

---

## Why This Project Exists (Problem & Architecture)

Single-view 2D auto-labeling pipelines suffer from two systemic failure modes in multi-camera perception rigs:
1. **2D Hallucinations & Class Confusion:** A domain teacher detector fires false positives or swaps labels (`car` vs. `truck`) in single frames.
2. **Scale/Depth Ambiguity & Cross-View Inconsistency:** Naive 3D unprojection (as in raw Ego3D-VLM) projects single-view false positives or boundary-bleed depth spikes into phantom 3D objects, even when overlapping cameras (`Front`, `Front_Left`, `Front_Right`) disagree.

`multiview-spatial-verifier` solves this with a 4-stage pipeline:
```text
Multi-View Scene Frames (grouped by scene_id + view_id + K/R/T)
   │
   ├─► Primary Detector (PyTorch Student / Domain Teacher)
   ├─► Secondary Verifier (GroundingDINO VLM / Pluggable Verifier)
   └─► Metric Depth Estimator (Depth-Anything-V2 / Precomputed .npy)
          │
          ▼
   Inner-Core Median 3D Lifting (`geometry.py`)
     • Avoids center-pixel & box-edge depth bleed
     • Computes 3D ego-frame centroid + physical (W_m, H_m)
          │
          ▼
   Dual-Model + Cross-View 3D Consensus (`consensus.py`)
     • 2D IoU & label agreement (`evren`)
     • Physical size & depth-variance plausibility checks
     • Cross-view 3D-to-2D projection consistency across overlapping cameras
          │
          ├──► High agreement ──────────────► `auto_approved.jsonl`
          └──► Disputed / low-conf / 3D mismatch ► `review_queue.jsonl` + `report.html`
          │
          ▼
   Scene-Grouped PyTorch Fine-Tuning (`train_finetune.py`)
     • Zero scene_id leakage across train / val / test
     • Compact FasterRCNN-MobileNetV3-Large-320-FPN + AMP on CUDA
     • FastAPI Service (`/health`, `/annotate-batch`, `/evaluate`, `/report`)
```

---

## Measured Benchmark Results (Reproducible Locally)

Measured via `scripts/run_benchmark.py --num-scenes 24 --epochs 12 --batch-size 4 --lr 5e-4` on a calibrated 3-view `synthetic_rig` (`72` frames across `24` scenes, CPU execution):

| Stage / Metric | Baseline / Before | Verified / After | Notes |
|---|---:|---:|---|
| **Auto-Label Precision** | `68.15%` | **`100.00%`** | Dual 2D + 3D spatial gate filters hallucinations & label swaps |
| **Auto-Accept Rate** | — | **`54.14%`** | `85 / 157` detections auto-approved (`45.86%` sent to `review_queue.jsonl`) |
| **Held-Out Test `mAP@0.5`** | `7.13%` | **`64.36%`** | Scene-grouped split (`17` train / `4` val / `3` test scenes, zero leakage) |
| **Held-Out Test `F1`** | `0.00%` | **`68.00%`** | `Precision = 70.83%`, `Recall = 65.38%` (`val F1 = 81.48%`, `val mAP@0.5 = 73.15%`) |
| **Inference Latency (`p50` / `p95`)** | `52.97 / 70.00 ms` | **`39.55 / 41.88 ms`** | CPU per-frame PyTorch eval (`46.79 / 55.62 ms` across all 72 frames via FastAPI `/evaluate`) |

---

## Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hf]"
```

### 2. Run Unit & Integration Tests
```bash
pytest -v
```

### 3. Generate Calibrated Multi-View Sample Scenes
```bash
python scripts/generate_synthetic_scenes.py --output-dir artifacts/sample_scenes --num-scenes 12
```

### 4. Run Multi-View Consensus Auto-Labeling Pipeline
```bash
mv-verifier \
  --input-dir artifacts/sample_scenes \
  --output-dir artifacts/pipeline_out \
  --rig synthetic_rig \
  --backend lightweight
```
Outputs in `artifacts/pipeline_out/`:
- `auto_approved.jsonl`
- `review_queue.jsonl`
- `triage_summary.json`
- `pipeline_metrics.json` & `pipeline_metrics.csv`
- `report.html` (embedded BEV 3D cognitive map + dispute inspector)

To use real Hugging Face `GroundingDINO` + `Depth-Anything-V2-Metric`:
```bash
mv-verifier --input-dir <scenes> --output-dir artifacts/hf_run --rig nuscenes --backend hf --device cuda
```

### 5. Run Scene-Grouped PyTorch Fine-Tuning
```bash
mv-train \
  --input-dir artifacts/sample_scenes \
  --output-dir artifacts/train_out \
  --auto-approved artifacts/pipeline_out/auto_approved.jsonl \
  --epochs 10 \
  --batch-size 4 \
  --device auto \
  --pretrained-backbone
```

### 6. Start the FastAPI Service
```bash
uvicorn mv_verifier.api:app --host 0.0.0.0 --port 8000
```
Endpoints:
- `GET /health`
- `POST /annotate-batch`
- `POST /evaluate`
- `GET /report`

---

## Attribution & Licenses
See [UPSTREAM_ATTRIBUTION.md](UPSTREAM_ATTRIBUTION.md) and [LICENSE](LICENSE) for full upstream module mapping, bug fixes, and academic citation details.
