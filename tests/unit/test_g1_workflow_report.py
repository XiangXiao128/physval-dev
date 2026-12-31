# SPDX-License-Identifier: Apache-2.0
"""Validate final checkpoint identity, offline coverage and policy outcomes before publishing scores."""

import json
import re
import shlex
from pathlib import Path

import pytest

from scripts.g1_storecups import workflow_report as report
from scripts.g1_storecups.replay_report import write_replay_report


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
    (tmp_path / "run-4/steps.jsonl").write_text(
        "".join(json.dumps({"step": i, "loss": 1 / i}) + "\n" for i in range(1, 5))
    )
    offline = {
        "checkpoint": str(tmp_path / "run-4/checkpoints/4"),
        "episodes": [{"frames": 5}, {"frames": 20}],
        "protocol": {"target_frames": 25},
        "frame_weighted": {"flow_loss": 0.0312, "arm_mae_rad": 0.1, "gripper_mae_units": 0.2},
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
    html = (root / "REPORT.html").read_text()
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
        assert fragment in contents and fragment in html
    assert "0.0312" in contents
    assert "(run-4/steps.jsonl)" in contents
    (image,) = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", contents)
    assert f'src="{image}"' in html and html.count("<table>") == 3
    assert (root / image).stat().st_size > 0
    assert "comparison.json" not in contents
    assert "TensorBoard" not in contents


def test_tensorboard_report_command_handles_custom_paths(experiment: tuple[dict, Path]) -> None:
    config, run = experiment
    config["training"]["tensorboard"] = True
    source = run / "OpenPI user's checkout"
    config["model"]["openpi_src"] = str(source)
    text = report.write_report(config, run).read_text()
    command = re.search(r"```bash\n(.*?)\n```", text).group(1)
    assert shlex.split(command) == [
        str(source / ".venv/bin/tensorboard"),
        "--logdir",
        str(run / "run-4/tensorboard"),
        "--host",
        "127.0.0.1",
        "--port",
        "6006",
    ]
    html = (run / "REPORT.html").read_text()
    assert 'href="http://127.0.0.1:6006/"' in html and "--logdir" in html
    assert "[打开 TensorBoard](http://127.0.0.1:6006/)" in text


def test_shared_closed_loop_tables(experiment: tuple[dict, Path]) -> None:
    config, root = experiment
    workflow_md = report.write_report(config, root).read_text()
    source = root / "bench/step-4/results.json"
    target = root / "bench/checkpoint-1/results.json"
    target.parent.mkdir()
    target.write_bytes(source.read_bytes())
    config["checkpoints"] = [{"name": "step-4", "path": str(root / "run-4/checkpoints/4")}]
    replay_md = write_replay_report(config, root).read_text()

    def table_lines(markdown: str) -> list[str]:
        return [line for line in markdown.splitlines() if line.startswith("|")]

    replay_tables = table_lines(replay_md.replace("bench/checkpoint-1", "bench/step-4"))
    assert table_lines(workflow_md)[: len(replay_tables)] == replay_tables
    assert "| 11 | 成功（30 步） |" in workflow_md
    assert "![" not in replay_md


def test_historical_report_without_training_log(experiment: tuple[dict, Path]) -> None:
    config, root = experiment
    (root / "run-4/steps.jsonl").unlink()
    contents = report.write_report(config, root).read_text()
    assert "steps.jsonl" in contents and "50.0%" in contents
    assert "![" not in contents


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


def test_training_report_checks_final_calibrated_reset(experiment: tuple[dict, Path]) -> None:
    from examples.g1_storecups_arena.episode0.layouts import make_plan

    cfg, root = experiment
    bench = cfg["bench"]
    bench["layout"] = {"mode": "fixed"}
    manifest = make_plan(bench["layout"], bench["seed"], bench["episodes"])
    (root / "layouts.json").write_text(json.dumps(manifest))
    path = root / "bench/step-4/results.json"
    result = json.loads(path.read_text())
    result.update(scene=manifest["scene"], object_order=manifest["object_order"])
    for row, planned in zip(result["episodes"], manifest["episodes"], strict=True):
        row["start_xy"] = planned["start_xy"]
    path.write_text(json.dumps(result))
    text = report.write_report(cfg, root).read_text()
    assert "三杯一架" in text and "(layouts.json)" in text and "训练 loss" in text and "离线验证" in text
    result["episodes"][0]["start_xy"][3][1] += 0.02
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="reset coordinates"):
        report.write_report(cfg, root)


def test_disabled_closed_loop_report_has_training_and_offline_results(experiment):
    config, run = experiment
    config["bench"]["enabled"] = False
    (run / "bench/step-4/results.json").unlink()
    md = report.write_report(config, run).read_text()
    assert "闭环评测已按配置跳过" in md and "离线验证" in md and "微调" in md
    assert "逐场景结果" not in md
    assert (run / "REPORT.html").is_file()


def test_three_stage_report_shows_all_three_differences(experiment):
    import yaml

    cfg, run = experiment
    result = json.loads((run / "bench/step-4/results.json").read_text())
    entries = []
    for index, (name, successes) in enumerate([("pi05_base", 0), ("step-0", 1), ("step-4", 2)], 1):
        entries.append({"name": name, "path": f"weights/{name}"})
        flag_rows = [dict(row, success=i < successes) for i, row in enumerate(result["episodes"])]
        directory = run / f"bench/checkpoint-{index}"
        directory.mkdir()
        (directory / "results.json").write_text(
            json.dumps(dict(result, episodes=flag_rows, success_rate=successes / 2))
        )
    (run / "replay.yaml").write_text(yaml.safe_dump({"checkpoints": entries}))
    text = report.write_report(cfg, run).read_text()
    assert text.count("+50.0 个百分点") == 2 and text.count("+100.0 个百分点") == 1
    assert "bench/checkpoint-3/results.json" in text
