# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import yaml

from scripts.g1_storecups import workflow


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("training", "total_steps", 0),
        ("training", "dual_gpus", [0, 0]),
        ("training", "gpus", 3),
        ("training", "gpus", 0),
        ("training", "gpus", 2.0),
        ("training", "gpus", "ALLLL"),
        ("bench", "replan", 51),
        ("bench", "control_hz", 15),
        ("bench", "invalid_option", True),
    ],
)
def test_config_rejects_invalid_protocol(tmp_path: Path, section: str, key: str, value: object) -> None:
    config = workflow.load_config(workflow.DEFAULT_CONFIG)
    config[section][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        workflow.load_config(path)


def test_other_compatible_benchmark_can_be_selected(tmp_path: Path) -> None:
    config = workflow.load_config(workflow.DEFAULT_CONFIG)
    config["bench"].update(name="variant", evaluator="custom.arena_eval", control_hz=15)
    path = tmp_path / "variant.yaml"
    path.write_text(yaml.safe_dump(config))
    assert workflow.load_config(path)["bench"] == config["bench"]


@pytest.mark.parametrize("enabled", [True, False])
def test_workflow_calls_final_checkpoint_and_publishes_config(
    tmp_path: Path, monkeypatch, capsys, enabled: bool
) -> None:
    config = workflow.load_config(workflow.DEFAULT_CONFIG)
    config["training"]["tensorboard"] = enabled
    config["output_root"] = str(tmp_path)
    monkeypatch.setattr(workflow.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(workflow, "openpi_runtime", lambda cfg: (Path("python"), {}))
    monkeypatch.setattr(workflow, "ensure_inputs", lambda *args: None)
    monkeypatch.setattr(workflow, "prepare_data", lambda cfg: tmp_path / "prepared")
    calls = []

    def train(config, data, python, env, run):
        stdout = capsys.readouterr().out
        assert (workflow.TENSORBOARD_URL in stdout) is enabled
        assert (workflow.tensorboard_command(config, run) in stdout) is enabled
        calls.append("train")

    monkeypatch.setattr(workflow, "run_train", train)
    monkeypatch.setattr(workflow, "run_offline", lambda *args: calls.append("offline"))

    def simulate(entries, bench, python, env, run):
        assert (run / "layouts.json").is_file()
        assert [e["name"] for e in entries] == ["pi05_base", "step-0", "step-10000"]
        assert Path(entries[0]["base_norm_stats"]) == run / "run-10000/assets/g1_dex1_storecups"
        assert Path(entries[1]["path"]) == run / "run-10000/snapshots/0"
        assert Path(entries[2]["path"]) == run / "run-10000/checkpoints/10000"
        from scripts.g1_storecups import replay

        assert replay.load_config(run / "replay.yaml")["checkpoints"] == entries
        calls.append("three policies")

    monkeypatch.setattr(workflow, "evaluate_checkpoints", simulate)
    monkeypatch.setattr(workflow, "write_report", lambda cfg, run: run / "REPORT.md")
    report = workflow.execute(config)
    assert calls == ["train", "offline", "three policies"]
    assert yaml.safe_load((report.parent / "config.yaml").read_text()) == config


def test_failed_download_can_retry_without_publishing_partial_input(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "dataset"

    def incomplete(args: list, **kwargs) -> None:
        Path(args[-1]).mkdir()

    monkeypatch.setattr(workflow.subprocess, "run", incomplete)
    with pytest.raises(FileNotFoundError):
        workflow.ensure_directory(destination, "marker", ["fetch"], {})
    assert not destination.exists()

    def complete(args: list, **kwargs) -> None:
        stage = Path(args[-1])
        stage.mkdir()
        (stage / "marker").write_text("verified")

    monkeypatch.setattr(workflow.subprocess, "run", complete)
    workflow.ensure_directory(destination, "marker", ["fetch"], {})
    monkeypatch.setattr(
        workflow, "asset_lock", lambda path: pytest.fail("existing inputs should require no write access")
    )
    workflow.ensure_directory(destination, "marker", None, {})
    assert (destination / "marker").read_text() == "verified"


def test_omitted_gpu_selects_one_and_accepts_odd_global_batch(tmp_path: Path) -> None:
    config = workflow.load_config(workflow.DEFAULT_CONFIG)
    assert config["training"].pop("gpus") == "all"
    config["training"]["batch_size"] = 3
    path = tmp_path / "single.yaml"
    path.write_text(yaml.safe_dump(config))
    assert workflow.load_config(path)["training"]["gpus"] == 1


@pytest.mark.parametrize("invalid", [[-0.01, 0], [0.01], [True, 0], [float("inf"), 0], [0, float("nan")]])
def test_invalid_layout_range_is_rejected(tmp_path: Path, invalid: list) -> None:
    config = workflow.load_config(workflow.DEFAULT_CONFIG)
    config["bench"]["layout"]["cup_xy_range_m"] = invalid
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        workflow.load_config(path)


def test_disabled_bench_needs_no_docker_or_robot(tmp_path, monkeypatch):
    config = workflow.load_config(workflow.DEFAULT_CONFIG)
    config.update(bench={"enabled": False}, output_root=str(tmp_path / "runs"))
    config["dataset"]["source"] = str(tmp_path / "dataset")
    config["model"]["base_checkpoint"] = str(tmp_path / "model")
    for file in ("dataset/meta/info.json", "model/params/_METADATA"):
        path = tmp_path / file
        path.parent.mkdir(parents=True)
        path.touch()
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    config = workflow.load_config(path)
    monkeypatch.setattr(workflow.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected subprocess"))
    monkeypatch.setattr(workflow, "ensure_robot", lambda *a: pytest.fail("Unexpected robot download"))
    monkeypatch.setattr(workflow, "openpi_runtime", lambda cfg: (Path("/python"), {}))
    monkeypatch.setattr(workflow, "prepare_data", lambda cfg: tmp_path / "data")
    stages = []
    monkeypatch.setattr(workflow, "run_train", lambda *a: stages.append("train"))
    monkeypatch.setattr(workflow, "run_offline", lambda *a: stages.append("offline"))
    monkeypatch.setattr(workflow, "write_report", lambda cfg, run: run / "REPORT.md")
    report = workflow.execute(config)
    assert stages == ["train", "offline"]
    assert not (report.parent / "layouts.json").exists() and not (report.parent / "replay.yaml").exists()
