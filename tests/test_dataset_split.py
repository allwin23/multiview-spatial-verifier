"""Tests enforcing strict scene-grouped train/val/test split isolation (no scene leakage)."""

import pytest

from mv_verifier.dataset import split_scenes_isolated, verify_no_scene_leakage


def test_scene_split_zero_leakage():
    scenes = [f"scene_{i:03d}" for i in range(24)]
    splits = split_scenes_isolated(scenes, train_ratio=0.70, val_ratio=0.15, seed=42)
    verify_no_scene_leakage(splits)

    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 24
    assert len(splits["train"]) >= 15
    assert len(splits["val"]) >= 3
    assert len(splits["test"]) >= 3


def test_verify_no_scene_leakage_catches_overlap():
    with pytest.raises(AssertionError):
        verify_no_scene_leakage(
            {
                "train": ["scene_001", "scene_002"],
                "val": ["scene_002", "scene_003"],
                "test": ["scene_004"],
            }
        )
