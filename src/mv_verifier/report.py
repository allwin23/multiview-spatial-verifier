"""Lightweight HTML inspection report with embedded BEV cognitive map and review-queue summary."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Optional

from .schemas import VerifiedAnnotation


def _render_bev_svg(annotations: List[VerifiedAnnotation], width: int = 340, height: int = 340) -> str:
    """Render an inline SVG Bird's-Eye-View cognitive map (X right/left vs Z forward/back)."""
    cx, cy = width / 2.0, height * 0.78
    scale_px_per_m = 6.5

    markers = []
    # Ego vehicle rectangle at origin (0, 0)
    markers.append(
        f'<rect x="{cx - 7:.1f}" y="{cy - 14:.1f}" width="14" height="28" rx="3" '
        'fill="#2563eb" stroke="#1e3a8a" stroke-width="1.5"/>'
    )
    markers.append(
        f'<text x="{cx + 10:.1f}" y="{cy + 4:.1f}" font-size="10" fill="#1e3a8a">Ego (0,0)</text>'
    )

    for ann in annotations[:120]:
        wx, _, wz = ann.center_3d
        px = cx + wx * scale_px_per_m
        py = cy - wz * scale_px_per_m
        if not (8 <= px <= width - 8 and 8 <= py <= height - 8):
            continue
        color = "#16a34a" if ann.status == "auto_approved" else "#dc2626"
        tip = html.escape(f"{ann.scene_id}/{ann.view_id}: {ann.label} z={ann.depth_m}m ({ann.status})")
        markers.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}" fill-opacity="0.82">'
            f"<title>{tip}</title></circle>"
        )

    grid_lines = []
    for r_m in (10, 20, 30):
        r_px = r_m * scale_px_per_m
        grid_lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" fill="none" '
            'stroke="#e2e8f0" stroke-dasharray="4 3"/>'
        )
        grid_lines.append(
            f'<text x="{cx + 3:.1f}" y="{cy - r_px + 11:.1f}" font-size="9" fill="#64748b">{r_m}m</text>'
        )

    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;">'
        + "".join(grid_lines)
        + "".join(markers)
        + "</svg>"
    )


def generate_html_report(
    output_path: str | Path,
    metrics: Dict,
    annotations: List[VerifiedAnnotation],
    training_comparison: Optional[Dict] = None,
) -> Path:
    """Write a standalone HTML inspection report for auto-approved and disputed annotations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bev_svg = _render_bev_svg(annotations)
    disputed = [a for a in annotations if a.status != "auto_approved"][:80]
    approved = [a for a in annotations if a.status == "auto_approved"][:80]

    def _rows(items: List[VerifiedAnnotation], interactive: bool = False) -> str:
        buf = []
        for a in items:
            reasons = ", ".join(a.dispute_reasons) if a.dispute_reasons else "—"
            badge_bg = "#dcfce7" if a.status == "auto_approved" else "#fee2e2"
            badge_fg = "#166534" if a.status == "auto_approved" else "#991b1b"
            actions_td = ""
            if interactive and a.annotation_id:
                aid = html.escape(a.annotation_id)
                actions_td = (
                    f'<td><button onclick="resolveItem(\'{aid}\', \'approve\')" '
                    'style="background:#16a34a;color:#fff;border:none;padding:4px 8px;border-radius:4px;cursor:pointer;">Approve</button> '
                    f'<button onclick="resolveItem(\'{aid}\', \'reject\')" '
                    'style="background:#dc2626;color:#fff;border:none;padding:4px 8px;border-radius:4px;cursor:pointer;">Reject</button></td>'
                )
            elif interactive:
                actions_td = "<td>—</td>"
            buf.append(
                f'<tr id="row-{html.escape(a.annotation_id)}">'
                f"<td>{html.escape(a.scene_id)}</td>"
                f"<td>{html.escape(a.view_id)}</td>"
                f"<td><b>{html.escape(a.label)}</b></td>"
                f"<td>{a.primary_conf:.2f} / {a.vlm_conf:.2f}</td>"
                f"<td>{a.iou_2d:.2f}</td>"
                f"<td>({a.center_3d[0]:.1f}, {a.center_3d[1]:.1f}, {a.center_3d[2]:.1f})m</td>"
                f"<td>{a.spatial_consistency_score:.2f} ({a.cross_view_matches}x)</td>"
                f"<td>{a.consensus_score:.2f}</td>"
                f'<td><span style="background:{badge_bg};color:{badge_fg};padding:2px 6px;border-radius:4px;font-size:12px;">{html.escape(a.status)}</span></td>'
                f"<td>{html.escape(reasons)}</td>"
                f"{actions_td}"
                "</tr>"
            )
        return "\n".join(buf)

    m3d_block = ""
    if metrics.get("metrics_3d"):
        m3 = metrics["metrics_3d"]
        m3d_block = f"""
        <div class="card">
          <h2>3D Fused Object Evaluation (Scene-Level BEV)</h2>
          <p>3D Precision@2.0m = <b>{m3.get('precision_3d', 0)*100:.1f}%</b> |
             3D Recall@2.0m = <b>{m3.get('recall_3d', 0)*100:.1f}%</b> |
             3D F1@2.0m = <b>{m3.get('f1_3d', 0)*100:.1f}%</b> |
             Mean Translation Error (ATE) = <b>{m3.get('ate_m', 0):.3f} m</b></p>
        </div>
        """

    train_block = ""
    if training_comparison:
        tb = training_comparison.get("test_before", {})
        ta = training_comparison.get("test_after", {})
        train_block = f"""
        <div class="card">
          <h2>Held-Out Test Fine-Tuning Lift (Scene-Grouped Isolation)</h2>
          <p>Before: mAP@0.5 = <b>{tb.get('mAP_50', 0):.4f}</b>, F1 = <b>{tb.get('f1', 0):.4f}</b>, p95 = <b>{tb.get('p95_ms', 0)} ms</b>
          &rarr; After: mAP@0.5 = <b>{ta.get('mAP_50', 0):.4f}</b>, F1 = <b>{ta.get('f1', 0):.4f}</b>, p95 = <b>{ta.get('p95_ms', 0)} ms</b></p>
        </div>
        """

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Multi-View Spatial Verifier Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #0f172a; background: #f1f5f9; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border-radius: 8px; padding: 14px; border: 1px solid #e2e8f0; }}
  .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .card {{ background: #fff; border-radius: 8px; padding: 16px; border: 1px solid #e2e8f0; margin-bottom: 20px; overflow-x: auto; }}
  .flex {{ display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f8fafc; font-weight: 600; }}
</style>
</head>
<body>
  <h1>Multi-View Consensus Auto-Labeler &amp; Spatial Verifier</h1>
  <div class="grid">
    <div class="kpi"><div class="label">Scenes / Frames</div><div class="val">{metrics.get('total_scenes', 0)} / {metrics.get('total_frames', 0)}</div></div>
    <div class="kpi"><div class="label">Auto-Accept Rate</div><div class="val">{metrics.get('auto_accept_rate', 0)*100:.1f}%</div></div>
    <div class="kpi"><div class="label">Disagreement Rate</div><div class="val">{metrics.get('disagreement_rate', 0)*100:.1f}%</div></div>
    <div class="kpi"><div class="label">Auto-Label Precision</div><div class="val">{(metrics.get('estimated_precision') or 0)*100:.1f}%</div></div>
    <div class="kpi"><div class="label">Latency p50 / p95</div><div class="val">{metrics.get('p50_ms', 0):.1f} / {metrics.get('p95_ms', 0):.1f} ms</div></div>
  </div>
  {train_block}
  {m3d_block}
  <div class="card flex">
    <div>
      <h2>BEV Spatial Cognitive Map</h2>
      <p style="font-size:13px;color:#475569;">Green = Auto-Approved, Red = Review Queue (ego-frame X/Z meters)</p>
      {bev_svg}
    </div>
    <div style="flex:1;min-width:260px;">
      <h2>Dispute Breakdown</h2>
      <pre style="background:#f8fafc;padding:12px;border-radius:6px;border:1px solid #e2e8f0;">{html.escape(str(metrics.get('dispute_breakdown', {})))}</pre>
    </div>
  </div>
  <div class="card">
    <h2>Review Queue Sample ({len(disputed)} shown)</h2>
    <table>
      <thead><tr><th>Scene</th><th>View</th><th>Label</th><th>Prim / VLM</th><th>IoU</th><th>3D Center</th><th>Spatial (Matches)</th><th>Consensus</th><th>Status</th><th>Dispute Reasons</th><th>Review Action</th></tr></thead>
      <tbody>{_rows(disputed, interactive=True)}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Auto-Approved Sample ({len(approved)} shown)</h2>
    <table>
      <thead><tr><th>Scene</th><th>View</th><th>Label</th><th>Prim / VLM</th><th>IoU</th><th>3D Center</th><th>Spatial (Matches)</th><th>Consensus</th><th>Status</th><th>Dispute Reasons</th></tr></thead>
      <tbody>{_rows(approved, interactive=False)}</tbody>
    </table>
  </div>
<script>
async function resolveItem(annotationId, action) {{
  try {{
    const resp = await fetch('/review-queue/' + annotationId + '/resolve', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{action: action}})
    }});
    if (resp.ok) {{
      const row = document.getElementById('row-' + annotationId);
      if (row) row.style.opacity = '0.45';
    }}
  }} catch (err) {{
    console.warn('Interactive review API unavailable in offline mode:', err);
  }}
}}
</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
