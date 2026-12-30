# SPDX-License-Identifier: Apache-2.0
"""Verify paired and single-checkpoint closed-loop reports from real rollout schemas."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Path]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    cfg = {
        "bench": {
            "name": "StoreCups",
            "evaluator": "examples.g1_storecups_arena.evaluate",
            "seed": 42,
            "seconds": 2,
            "control_hz": 30,
            "replan": 5,
            "episodes": 3,
        },
        "checkpoints": [
            {"name": "旧|模型", "path": "checkpoints/step 300"},
            {"name": "新`模型", "path": "checkpoints/10000"},
        ],
    }
    (tmp_path / "config.yaml").touch()
    for index, flags in enumerate(([True, False, False], [False, True, True]), start=1):
        path = tmp_path / f"bench/checkpoint-{index}/results.json"
        path.parent.mkdir(parents=True)
        rows = [
            {"seed": seed, "success": success, "steps": 19 if success else 60, "start_xy": [[seed, 1], [2, 3], [4, 5]]}
            for seed, success in zip(range(42, 45), flags, strict=True)
        ]
        path.write_text(json.dumps({"mode": "policy", "success_rate": sum(flags) / 3, "episodes": rows}))
    return cfg, tmp_path


def test_paired_report_checks_and_explains_model_outcomes(experiment: tuple[dict, Path]) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    report = write_replay_report(cfg, run).read_text()
    for fragment in (
        r"旧\|模型",
        "新`模型",
        "checkpoints/step 300",
        "1/3",
        "2/3",
        "+33.3 个百分点",
        "成功的场景有 2 个",
        "成功的场景有 1 个",
        "| 42 | 成功（19 步） | 超时（60 步） |",
        "| 43 | 超时（60 步） | 成功（19 步） |",
        "bench/checkpoint-2/results.json",
        "(config.yaml)",
    ):
        assert fragment in report


def test_single_checkpoint_report(experiment: tuple[dict, Path]) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    cfg["checkpoints"].pop()
    (run / "bench/checkpoint-2/results.json").unlink()
    report = write_replay_report(cfg, run).read_text()
    assert "1/3" in report
    assert "| 42 | 成功（19 步） |" in report
    assert "个百分点" not in report


@pytest.mark.parametrize("defect", ["different_layout", "seed_order", "hold", "failed_early", "bad_rate", "partial"])
def test_invalid_results_do_not_publish_report(experiment: tuple[dict, Path], defect: str) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    source = run / "bench/checkpoint-2/results.json"
    data = json.loads(source.read_text())
    if defect == "different_layout":
        data["episodes"][-1]["start_xy"][0][1] += 0.1
    elif defect == "seed_order":
        data["episodes"].reverse()
    elif defect == "hold":
        data["mode"] = "hold"
    elif defect == "failed_early":
        data["episodes"][0]["steps"] = 5
    elif defect == "bad_rate":
        data["success_rate"] = 0
    else:
        data["episodes"].pop()
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        write_replay_report(cfg, run)
    assert not (run / "REPORT.md").exists()
