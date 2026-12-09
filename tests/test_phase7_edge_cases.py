"""Edge-case hardening tests: malformed calibration JSON, empty exporters, depth mismatch, and chunked ingest."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_synthetic_scenes import generate_dataset
from mv_verifier.calibration import get_rig_preset, load_calibrations_from_json
from mv_verifier.consensus import ConsensusConfig, verify_multiview_scene
from mv_verifier.exporters import export_to_coco, export_to_yolo
from mv_verifier.geometry import project_world_to_view
from mv_verifier.ingest import iter_scene_chunks
from mv_verifier.pipeline import run_pipeline
from mv_verifier.schemas import Detection2D, Detection3D


def test_load_calibrations_rejects_bad_rotation(tmp_path: Path):
    bad_json = tmp_path / "calib.json"
    bad_json.write_text(
        json.dumps(
            {
                "Front": {
                    "intrinsic": [[500, 0, 320], [0, 500, 192], [0, 0, 1]],
                    "rotation": [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
                    "translation": [0, 0, 0],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid calibration"):
        load_calibrations_from_json(bad_json)


def test_empty_jsonl_exporters(tmp_path: Path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    coco_res = export_to_coco(empty, tmp_path / "coco.json")
    assert coco_res["annotations"] == 0
    yolo_res = export_to_yolo(empty, tmp_path / "yolo")
    assert yolo_res["files_written"] == 0


def test_cross_view_depth_mismatch_flagged():
    calibs = get_rig_preset("synthetic_rig", image_size=(640, 384))
    world_f = (0.8, 0.5, 10.0)
    pf = project_world_to_view(world_f, calibs["Front"])
    pr = project_world_to_view(world_f, calibs["Front_Right"])
    assert pf is not None and pr is not None

    # Front estimates depth 10m; Front_Right center is ~1.5m away in 3D (<2.5m)
    # BUT Front_Right's reported depth_m=17.0m disagrees strongly with reprojected z!
    d_front = Detection3D(Detection2D("s", "Front", "car", pf[0]-20, pf[1]-15, pf[0]+20, pf[1]+15, 0.9), world_f, pf[2], 1.8, 1.4)
    d_right = Detection3D(Detection2D("s", "Front_Right", "car", pr[0]-20, pr[1]-15, pr[0]+20, pr[1]+15, 0.9), (0.9, 0.5, 11.4), 17.5, 1.8, 1.4)
    v_front = Detection3D(Detection2D("s", "Front", "car", pf[0]-20, pf[1]-15, pf[0]+20, pf[1]+15, 0.85, "vlm"), world_f, pf[2], 1.8, 1.4)
    v_right = Detection3D(Detection2D("s", "Front_Right", "car", pr[0]-20, pr[1]-15, pr[0]+20, pr[1]+15, 0.85, "vlm"), (0.9, 0.5, 11.4), 17.5, 1.8, 1.4)

    res = verify_multiview_scene(
        "s",
        {"Front": [d_front], "Front_Right": [d_right], "Front_Left": []},
        {"Front": [v_front], "Front_Right": [v_right], "Front_Left": []},
        calibs,
        config=ConsensusConfig(),
    )
    front_item = [a for a in res if a.view_id == "Front"][0]
    assert any("cross_view_depth_mismatch" in r for r in front_item.dispute_reasons)


def test_iter_scene_chunks_and_render_viz(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_dataset(data_dir, num_scenes=5, seed=8)
    chunks = list(iter_scene_chunks(data_dir, chunk_size=2))
    assert [len(c) for c in chunks] == [2, 2, 1]

    res = run_pipeline(input_dir=data_dir, output_dir=tmp_path / "out", render_viz=True)
    assert len(res["annotated_frames"]) > 0
    assert Path(res["annotated_frames"][0]).exists()
