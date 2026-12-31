# SPDX-License-Identifier: Apache-2.0
"""Regression tests for connecting the StoreCups training and held-out evaluation entry points."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.g1_storecups import workflow_train as stages


@pytest.fixture
def case(tmp_path: Path) -> dict:
    raw, data = tmp_path / "raw", tmp_path / "prepared"
    info = json.dumps({"total_episodes": 2, "total_frames": 60}).encode()
    (raw / "meta").mkdir(parents=True)
    (raw / "meta/info.json").write_bytes(info)
    (raw / "sample.mp4").touch()
    for index, split in enumerate(("val", "train")):
        (data / split).mkdir(parents=True)
        for filename in ("action.npy", "state.npy", "episode_ends.npy"):
            (data / split / filename).touch()
        row = {"episode_index": index, "cameras": {"base_0_rgb": ["sample.mp4", 0]}}
        (data / split / "episodes.json").write_text(json.dumps([row]))
    (data / "prompt.txt").write_text("Store the cups.")
    manifest = {
        "source": "../raw",
        "source_info_sha256": hashlib.sha256(info).hexdigest(),
        "split_seed": 43,
        "splits": {"train": {"episodes": 1, "frames": 40}, "val": {"episodes": 1, "frames": 20}},
    }
    (data / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "base/params").mkdir(parents=True)
    return {
        "dataset": {"source": str(raw), "prepared": str(data), "split_seed": 43, "validation_episodes": 1},
        "model": {"base_checkpoint": str(tmp_path / "base"), "openpi_src": str(tmp_path / "openpi")},
        "training": {
            "total_steps": 7,
            "batch_size": 2,
            "seed": 44,
            "workers": 0,
            "save_every": 8,
            "runtime": "system",
        },
        "offline": {"seed": 725, "batch_size": 4},
    }


def test_reuse_validates_dataset_identity_and_source_videos(case: dict) -> None:
    dataset = case["dataset"]
    assert stages.prepare_data(case) == Path(dataset["prepared"])
    dataset["split_seed"] += 1
    with pytest.raises(ValueError, match="differs"):
        stages.prepare_data(case)
    dataset["split_seed"] -= 1
    (Path(dataset["source"]) / "sample.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="sample.mp4"):
        stages.prepare_data(case)


@pytest.mark.parametrize("repo", [None, "example-org/storecups"])
def test_missing_prepared_invokes_real_adapter(
    monkeypatch: pytest.MonkeyPatch, case: dict, tmp_path: Path, repo: str | None
) -> None:
    from shutil import copytree

    cached = Path(case["dataset"]["prepared"])
    target = tmp_path / "fresh"
    case["dataset"]["prepared"] = str(target)
    if repo:
        case["dataset"]["download"] = {"repo_id": repo}
    monkeypatch.setattr(stages, "openpi_runtime", lambda cfg: (Path("/venv/python"), {}))

    def simulate_command(argv: list, **kwargs: object) -> None:
        assert Path(argv[1]).name == "prepare.py"
        assert argv[2:] == [
            "--source",
            case["dataset"]["source"],
            "--output",
            str(target),
            "--seed",
            "43",
            "--val-episodes",
            "1",
            *(["--source-repo", repo] if repo else []),
        ]
        copytree(cached, target)

    monkeypatch.setattr(stages.subprocess, "run", simulate_command)
    assert stages.prepare_data(case) == target


@pytest.mark.parametrize(
    ("gpus", "inherited", "training_mask", "offline_mask"),
    [
        (None, None, "0", "0"),
        (None, "GPU-aaa,GPU-bbb", "GPU-aaa", "GPU-aaa"),
        ("all", None, None, "0"),
        ("all", "3,1", "3,1", "3"),
        (2, "GPU-a,GPU-b,GPU-c", "GPU-a,GPU-b", "GPU-a"),
    ],
)
def test_single_training_run_and_final_evaluation(
    gpus: int | str | None,
    inherited: str | None,
    training_mask: str | None,
    offline_mask: str,
    case: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = Mock()
    monkeypatch.setattr(stages.subprocess, "run", spawn)
    env = {"CUDA_VISIBLE_DEVICES": inherited} if inherited is not None else {}
    if gpus is not None:
        case["training"]["gpus"] = gpus
    # The direct trainer can span multiple shuffled epochs.
    case["training"]["total_steps"] = 25
    python = Path("/venv/python")
    data = stages.prepare_data(case)
    stages.run_train(case, data, python, env, tmp_path)
    stages.run_offline(case, data, python, env, tmp_path)
    train, evaluate = spawn.call_args_list
    assert train.kwargs["env"].get("CUDA_VISIBLE_DEVICES") == training_mask
    assert evaluate.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == offline_mask
    cmd, test = train.args[0], evaluate.args[0]
    assert "--tensorboard" not in cmd
    assert Path(cmd[1]).name == "train.py"
    assert cmd[cmd.index("--gpus") + 1] == str(1 if gpus is None else gpus)
    assert cmd[cmd.index("--steps") + 1] == "25"
    assert cmd[cmd.index("--save-every") + 1] == "8"
    assert cmd[cmd.index("--base-checkpoint") + 1] == str(tmp_path / "base")
    assert cmd[cmd.index("--output-dir") + 1] == str(tmp_path / "run-25")
    assert Path(test[1]).name == "evaluate.py" and test[2] == "evaluate"
    assert test[test.index("--checkpoint") + 1] == str(tmp_path / "run-25/checkpoints/25")
    assert test[test.index("--seed") + 1] == "725"
    assert test[test.index("--output") + 1] == str(tmp_path / "heldout/step-25.json")


@pytest.mark.parametrize("enabled", [True, False])
def test_tensorboard_training_flag(case: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    spawn = Mock()
    monkeypatch.setattr(stages.subprocess, "run", spawn)
    case["training"]["tensorboard"] = enabled
    case["bench"] = {"enabled": not enabled}
    stages.run_train(case, Path(case["dataset"]["prepared"]), Path("/venv/python"), {}, tmp_path)
    assert ("--tensorboard" in spawn.call_args.args[0]) is enabled
    assert ("--save-step-zero" in spawn.call_args.args[0]) is (not enabled)
