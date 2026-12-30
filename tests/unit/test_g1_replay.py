# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import importlib
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    return importlib.import_module("scripts.g1_storecups.replay")


def test_only_inference_bundles_needed(replay, tmp_path: Path, monkeypatch) -> None:
    config = replay.load_config(replay.DEFAULT_CONFIG)
    config["output_root"] = str(tmp_path / "results")
    # Inference needs the OpenPI venv; a trainer checkout, raw demonstrations and base weights aren't consulted.
    runtime = tmp_path / "openpi"
    python = runtime / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    config["model"]["openpi_src"] = str(runtime)
    calls = []
    for entry in config["checkpoints"]:
        folder = tmp_path / entry["name"]
        for name in ("params/_METADATA", "assets/g1_dex1_storecups/norm_stats.json"):
            file = folder / name
            file.parent.mkdir(parents=True)
            file.touch()
        entry["path"] = str(folder)
    monkeypatch.setattr(replay, "ensure_robot", lambda path: None)
    monkeypatch.setattr(replay.subprocess, "run", lambda *args, **kwargs: None)

    def bench(protocol, executable, env, checkpoint, out):
        assert executable == python
        calls.append((deepcopy(protocol), checkpoint, out.name))

    monkeypatch.setattr(replay, "run_bench", bench)
    monkeypatch.setattr(replay, "write_replay_report", lambda cfg, run: run / "REPORT.md")
    result = replay.execute(config)
    assert [call[0] for call in calls] == [config["bench"]] * 2
    assert [call[1] for call in calls] == [Path(entry["path"]) for entry in config["checkpoints"]]
    assert [call[2] for call in calls] == ["checkpoint-1", "checkpoint-2"]
    assert yaml.safe_load((result.parent / "config.yaml").read_text()) == config
    (calls[1][1] / "assets/g1_dex1_storecups/norm_stats.json").unlink()
    calls.clear()
    with pytest.raises(FileNotFoundError, match="norm_stats.json"):
        replay.execute(config)
    assert not calls


def test_config_accepts_single_policy_and_rejects_ambiguous_names(replay, tmp_path: Path) -> None:
    cfg = replay.load_config(replay.DEFAULT_CONFIG)
    file = tmp_path / "replay.yaml"
    cfg["checkpoints"] = cfg["checkpoints"][:1]
    file.write_text(yaml.safe_dump(cfg))
    assert replay.load_config(file) == cfg
    cfg["checkpoints"] *= 2
    file.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="distinct name"):
        replay.load_config(file)
