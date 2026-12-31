# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from scripts.g1_storecups import replay, workflow_bench


def test_only_inference_bundles_needed(tmp_path: Path, monkeypatch) -> None:
    config = replay.load_config(replay.DEFAULT_CONFIG)
    config["checkpoints"] = [{"name": f"step-{i}", "path": ""} for i in (1, 2, 3)]
    config["output_root"] = str(tmp_path / "results")
    # Inference needs the OpenPI venv; a trainer checkout, raw demonstrations and base weights aren't consulted.
    runtime = tmp_path / "openpi"
    python = runtime / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    config["model"]["openpi_src"] = str(runtime)
    calls = []
    manifests = []
    for entry in config["checkpoints"]:
        folder = tmp_path / entry["name"]
        for name in ("params/_METADATA", "assets/g1_dex1_storecups/norm_stats.json"):
            file = folder / name
            file.parent.mkdir(parents=True)
            file.touch()
        entry["path"] = str(folder)
    monkeypatch.setattr(replay, "ensure_robot", lambda path: None)
    monkeypatch.setattr(replay.subprocess, "run", lambda *args, **kwargs: None)

    def bench(protocol, executable, env, checkpoint, out, *, layouts_path, base_norm_stats):
        assert base_norm_stats is None
        manifests.append((layouts_path, layouts_path.read_bytes()))
        assert executable == python
        calls.append((deepcopy(protocol), checkpoint, out.name))

    monkeypatch.setattr(workflow_bench, "run_bench", bench)
    monkeypatch.setattr(replay, "write_replay_report", lambda cfg, run: run / "REPORT.md")
    result = replay.execute(config)
    assert [call[0] for call in calls] == [config["bench"]] * 3
    assert manifests[0] == manifests[1] == manifests[2]
    assert manifests[0][0] == result.parent / "layouts.json"
    plan = json.loads(manifests[0][1])
    assert plan["object_order"] == ["cup_a", "cup_b", "cup_c", "rack"]
    assert len(plan["episodes"]) == config["bench"]["episodes"]
    assert plan["episodes"][0]["start_xy"] != plan["episodes"][1]["start_xy"]
    assert [call[1] for call in calls] == [Path(entry["path"]) for entry in config["checkpoints"]]
    assert [call[2] for call in calls] == ["checkpoint-1", "checkpoint-2", "checkpoint-3"]
    assert yaml.safe_load((result.parent / "config.yaml").read_text()) == config
    (calls[1][1] / "assets/g1_dex1_storecups/norm_stats.json").unlink()
    calls.clear()
    with pytest.raises(FileNotFoundError, match="norm_stats.json"):
        replay.execute(config)
    assert not calls


def test_config_accepts_single_policy_and_rejects_ambiguous_names(tmp_path: Path) -> None:
    cfg = replay.load_config(replay.DEFAULT_CONFIG)
    file = tmp_path / "replay.yaml"
    cfg["checkpoints"] = [{"name": "one", "path": "checkpoint"}]
    file.write_text(yaml.safe_dump(cfg))
    assert replay.load_config(file) == cfg
    cfg["checkpoints"] *= 2
    file.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="distinct name"):
        replay.load_config(file)


def test_latest_uses_training_completion_and_skips_incomplete_runs(tmp_path):
    import os

    assert "checkpoints" not in replay.load_config(replay.DEFAULT_CONFIG)
    with pytest.raises(FileNotFoundError, match="completed"):
        replay.latest_checkpoint(tmp_path)
    for order, step in enumerate((10000, 300, 900), 1):
        folder = tmp_path / str(order) / f"run-{step}"
        ckpt = folder / "checkpoints" / str(step)
        for rel in ("params/_METADATA", "assets/g1_dex1_storecups/norm_stats.json"):
            (ckpt / rel).parent.mkdir(parents=True)
            (ckpt / rel).touch()
        timing = folder / "timing.json"
        timing.write_text(json.dumps({"checkpoint_restored_step": step}))
        os.utime(timing, (order, order))
    (ckpt / "params/_METADATA").unlink()
    assert replay.latest_checkpoint(tmp_path) == {
        "name": "step-300",
        "path": str(tmp_path / "2/run-300/checkpoints/300"),
    }


def test_recorded_completion_precedes_file_copy_time(tmp_path):
    import os

    for step, completed in ((200, 10), (100, 20)):
        folder = tmp_path / str(step) / f"run-{step}"
        ckpt = folder / "checkpoints" / str(step)
        for rel in ("params/_METADATA", "assets/g1_dex1_storecups/norm_stats.json"):
            (ckpt / rel).parent.mkdir(parents=True)
            (ckpt / rel).touch()
        timing = folder / "timing.json"
        timing.write_text(json.dumps({"checkpoint_restored_step": step, "completed_at_ns": completed}))
        os.utime(timing, (step, step))
    assert replay.latest_checkpoint(tmp_path)["name"] == "step-100"


def test_default_replay_records_resolved_checkpoint(tmp_path, monkeypatch):
    cfg = replay.load_config(replay.DEFAULT_CONFIG)
    cfg.update(output_root=str(tmp_path / "replays"), training_output_root=str(tmp_path / "training"))
    selected = {"name": "step-5", "path": str(tmp_path / "weights")}
    seen = []

    def select(root):
        assert root == tmp_path / "training"
        return selected

    monkeypatch.setattr(replay, "latest_checkpoint", select)
    monkeypatch.setattr(replay, "evaluate_checkpoints", lambda entries, *args: seen.extend(entries))
    monkeypatch.setattr(replay, "ensure_robot", lambda *args: None)
    monkeypatch.setattr(replay.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(replay, "openpi_runtime", lambda *args, **kwargs: (Path("/python"), {}))
    monkeypatch.setattr(replay, "write_replay_report", lambda cfg, run: run / "REPORT.md")
    run = replay.execute(cfg).parent
    assert seen == [selected] == yaml.safe_load((run / "config.yaml").read_text())["checkpoints"]
    assert "checkpoints" not in cfg
