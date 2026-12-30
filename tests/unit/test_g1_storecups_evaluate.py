# SPDX-License-Identifier: Apache-2.0
"""Regression tests for paired validation chunk coverage."""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "g1_evaluate", Path(__file__).resolve().parents[2] / "scripts/g1_storecups/evaluate.py"
)
evaluate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(evaluate)


def test_target_frames_count_once_across_short_and_long_episodes() -> None:
    assert list(evaluate.windows([2, 7, 8], 3)) == [(0, 0, 2), (1, 2, 3), (1, 5, 2), (2, 7, 1)]


def test_rejects_disordered_ends() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        list(evaluate.windows([2, 2], 8))


def test_paired_delta_weights_episodes_equally() -> None:
    pytest.importorskip("numpy")

    def report(values: list[float]) -> dict:
        return {
            "checkpoint": "test",
            "protocol": {"seed": 1},
            "episodes": [
                {"episode_index": i, "frames": length, **dict.fromkeys(evaluate.METRICS, value)}
                for i, (length, value) in enumerate(zip((2, 60), values, strict=True))
            ],
            "frame_weighted": dict.fromkeys(evaluate.METRICS, (values[0] * 2 + values[1] * 60) / 62),
        }

    a, b = report([2.0, 1.0]), report([1.0, 1.0])
    result = evaluate.compare(a, b)["metrics"]["arm_mae_rad"]
    assert result["episode_macro_mean_delta"] == -0.5
    assert result["episodes_improved"] == 1
    assert result["before_frame_weighted"] - result["after_frame_weighted"] == pytest.approx(2 / 62)
    b["protocol"] = {}
    with pytest.raises(ValueError, match="identical protocols"):
        evaluate.compare(a, b)
