# System Architecture & Technical Design

## 1. End-to-End Multi-View Consensus & Active-Learning Flow

```mermaid
flowchart TD
    A["Multi-View Scene Frames (scene_id, view_id, K, R, t)"] --> B["Primary Detector (PyTorch Student / Teacher)"]
    A --> C["Secondary Verifier (GroundingDINO VLM)"]
    A --> D["Metric Depth (Depth-Anything-V2 / Precomputed)"]

    B & D --> E["Inner-50% Median 3D Lifting + Physical Bounds"]
    C & D --> E

    E --> F["Hungarian 1-to-1 Dual Consensus (2D IoU + Label Canon)"]
    F --> G["Cross-View 3D Projection & Stereo Depth Agreement"]

    G -->|"Pass 2D + 3D Gates"| H["auto_approved.jsonl + FusedObject3D BEV"]
    G -->|"Disputed / 3D Mismatch / Outlier"| I["review_queue.jsonl (Prioritized Active Learning)"]

    H --> J["COCO / YOLO Export"]
    H --> K["Scene-Grouped PyTorch Fine-Tuner (AMP + Early Stop)"]
    I -->|"Human Resolve + Hard Negatives"| K

    K --> L["Best Checkpoint (.pt) + TorchScript Export"]
    L --> M["FastAPI Service (/annotate-images, /evaluate, /review-queue, /metrics)"]
```

---

## 2. Core Mathematical Formulations

### 2.1 Vectorized Multi-View 3D Unprojection
Given pixel $(u, v)$, robust median core depth $z$, intrinsics $K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$, and camera-to-ego pose $T_{\text{cam}\to\text{ego}} = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$:
$$
p_{\text{cam}} = \begin{bmatrix} \frac{(u - c_x) z}{f_x} \\ \frac{(v - c_y) z}{f_y} \\ z \\ 1 \end{bmatrix}, \qquad
p_{\text{ego}} = T_{\text{cam}\to\text{ego}} \, p_{\text{cam}}
$$
Physical object size priors check $W_m = \frac{(x_2 - x_1) z}{f_x}$ and $H_m = \frac{(y_2 - y_1) z}{f_y}$ (dynamically relaxed when the box is boundary-truncated).

### 2.2 Cross-View Reprojection & Ray-Intersection Error
For a 3D ego point $P_{\text{ego}}$ lifted from View $A$, we project into overlapping View $B$:
$$
p_{\text{cam}, B} = T_{\text{cam}\to\text{ego}, B}^{-1} \, P_{\text{ego}}
$$
If $z_{\text{cam}, B} > 0.2\,\text{m}$ and $(u_B, v_B)$ lands inside View $B$'s interior (15px border margin), View $B$ is expected to observe the same object class within `max_3d_distance_m` ($2.5\,\text{m}$) AND agree on relative depth (`cross_view_depth_mismatch` if relative depth error $> 45\%$).

---

## 3. Production Design Decisions & Interviewer Q&A

1. **Why inner-50% median depth instead of single center-pixel depth (Ego3D-VLM)?**
   Center pixels frequently hit gaps (windshields, bicycle frames, pedestrian legs) or background sky/road, creating 15–40m depth spikes. Median over the inner 50% core is robust to outliers while `depth_std_m` detects foreground/background bleed from merged boxes.
2. **Why Hungarian 1-to-1 bipartite assignment (`linear_sum_assignment`)?**
   Independent greedy matching lets two overlapping primary boxes claim the exact same VLM box. Bipartite assignment enforces 1-to-1 exclusivity while preferring same-label pairs over label conflicts.
3. **Why strict `scene_id`-grouped splits + perceptual `dHash` deduplication?**
   Adjacent camera frames from the same driving scene share nearly identical backgrounds, vehicles, and lighting. Frame-level random splits inflate validation mAP via spatial leakage. Grouping by `scene_id` + checking cross-scene `dHash` Hamming distance guarantees zero scene leakage.
4. **Why cache checkpoints in `DetectorRegistry`?**
   Reloading a 74MB TorchVision checkpoint on every HTTP request adds ~15–25ms overhead and disk I/O contention. Thread-safe caching in `app.state` keeps steady-state CPU `/evaluate` latency flat and deterministic.
