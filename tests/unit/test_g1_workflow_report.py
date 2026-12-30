# SPDX-License-Identifier: Apache-2.0
"""Validate final checkpoint identity, offline coverage and policy outcomes before publishing scores."""

import importlib.util
import json
from pathlib import Path

import pytest

_MODULE = Path(__file__).resolve().parents[2] / "scripts/g1_storecups/workflow_report.py"
_SPEC = importlib.util.spec_from_file_location("g1_workflow_report", _MODULE)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


@pytest.fixture
def experiment(tmp_path: Path) -> tuple[dict, Path]:
    config = {
        "dataset": {"source": "data/demo"},
        "model": {"base_checkpoint": "model/pi05_base"},
        "training": {"total_steps": 4, "gpus": "all"},
        "bench": {
            "name": "g1_dex1_storecups",
            "evaluator": "examples.g1_storecups_arena.evaluate",
            "control_hz": 30,
            "seed": 11,
            "episodes": 2,
            "seconds": 1,
            "replan": 5,
        },
    }
    (tmp_path / "config.yaml").touch()
    (tmp_path / "run-4").mkdir()
    (tmp_path / "run-4/run.json").write_text(json.dumps({"gpu_count": 3}))
    offline = {
        "checkpoint": str(tmp_path / "run-4/checkpoints/4"),
        "episodes": [{"frames": 5}, {"frames": 20}],
        "protocol": {"target_frames": 25},
        "frame_weighted": {"arm_mae_rad": 0.1, "gripper_mae_units": 0.2},
    }
    (tmp_path / "heldout").mkdir()
    (tmp_path / "heldout/step-4.json").write_text(json.dumps(offline))
    directory = tmp_path / "bench/step-4"
    directory.mkdir(parents=True)
    rows = [
        {"seed": seed, "success": seed == 11, "steps": 30, "start_xy": [[0, 1], [2, 3], [4, seed]]} for seed in (11, 12)
    ]
    (directory / "results.json").write_text(json.dumps({"mode": "policy", "episodes": rows, "success_rate": 0.5}))
    return config, tmp_path


def test_reports_final_checkpoint_on_all_training_devices(experiment: tuple[dict, Path]) -> None:
    config, root = experiment
    contents = report.write_report(config, root).read_text()
    for fragment in (
        "1/2",
        "50.0%",
        "0.1000",
        "0.2000",
        "3 张 GPU",
        "2 条示范、25 帧",
        "bench/step-4/results.json",
        "heldout/step-4.json",
        "config.yaml",
        "run-4/run.json",
        "data/demo",
    ):
        assert fragment in contents
    assert "comparison.json" not in contents


@pytest.mark.parametrize("defect", ["mode", "seed", "layout", "count", "success", "steps", "bad_rate", "early_failure"])
def test_rejects_corrupt_or_incomplete_policy_rollout(experiment: tuple[dict, Path], defect: str) -> None:
    config, root = experiment
    path = root / "bench/step-4/results.json"
    data = json.loads(path.read_text())
    if defect == "mode":
        data["mode"] = "hold"
    elif defect == "count":
        data["episodes"].pop()
    elif defect == "layout":
        data["episodes"][0]["start_xy"][0].pop()
    elif defect == "bad_rate":
        data["success_rate"] = 0
    elif defect == "early_failure":
        data["episodes"][1]["steps"] = 1
    else:
        data["episodes"][0][defect] = {"seed": 12, "steps": 31, "success": "false"}[defect]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        report.write_report(config, root)
    assert not (root / "REPORT.md").exists()


@pytest.mark.parametrize("defect", ["checkpoint", "frames", "metric"])
def test_requires_complete_final_validation(experiment: tuple[dict, Path], defect: str) -> None:
    config, root = experiment
    path = root / "heldout/step-4.json"
    data = json.loads(path.read_text())
    if defect == "checkpoint":
        data["checkpoint"] = "another/experiment/run-4/checkpoints/4"
    elif defect == "frames":
        data["episodes"].pop()
    else:
        data["frame_weighted"]["arm_mae_rad"] = -0.1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        report.write_report(config, root)
    assert not (root / "REPORT.md").exists()
