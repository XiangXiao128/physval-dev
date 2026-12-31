# SPDX-License-Identifier: Apache-2.0
"""Run the StoreCups data, training, and offline evaluation stages using their existing entry points."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .train import select_gpu_visibility

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]


def openpi_runtime(config: dict, *, for_training: bool = True) -> tuple[Path, dict[str, str]]:
    source = (ROOT / config["model"]["openpi_src"]).resolve()
    python = source / ".venv/bin/python"
    if not python.is_file() or (for_training and not (source / "scripts/train.py").is_file()):
        raise FileNotFoundError(f"Install the OpenPI checkout and its Python 3.12 environment at {source}")
    cuda_bin = source / ".venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin"
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(cuda_bin), os.environ.get("PATH", ""))),
        "OPENPI_DATA_HOME": str(source / ".cache"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.85",
    }
    return python, env


def _run(python: Path, script: str, env: dict[str, str], *args: Any) -> None:
    subprocess.run([python, SCRIPTS / script, *map(str, args)], cwd=ROOT, env=env, check=True)


def _verify_prepared(data: Path, source: Path, dataset: dict) -> None:
    manifest = json.loads((data / "manifest.json").read_text())
    source_info = (source / "meta/info.json").read_bytes()
    info = json.loads(source_info)
    splits = manifest["splits"]
    if (
        (data / manifest["source"]).resolve() != source
        or manifest["source_info_sha256"] != hashlib.sha256(source_info).hexdigest()
        or manifest["split_seed"] != dataset["split_seed"]
        or splits["val"]["episodes"] != dataset["validation_episodes"]
        or sum(s["episodes"] for s in splits.values()) != info["total_episodes"]
        or sum(s["frames"] for s in splits.values()) != info["total_frames"]
    ):
        raise ValueError(f"Prepared data at {data} differs from the configured source or split; choose a new directory")
    episode_ids = []
    videos = set()
    for split in ("train", "val"):
        rows = json.loads((data / split / "episodes.json").read_text())
        if len(rows) != splits[split]["episodes"]:
            raise ValueError(f"Incomplete prepared {split} episode index at {data}")
        episode_ids.extend(row["episode_index"] for row in rows)
        for row in rows:
            videos.update(source / path for path, _ in row["cameras"].values())
        for filename in ("state.npy", "action.npy", "episode_ends.npy"):
            if not (data / split / filename).is_file():
                raise FileNotFoundError(data / split / filename)
    if sorted(episode_ids) != list(range(info["total_episodes"])):
        raise ValueError(f"Overlapping or missing episodes in the prepared dataset at {data}")
    if not (data / "prompt.txt").read_text().strip():
        raise ValueError(f"Empty instruction in {data / 'prompt.txt'}")
    for video in videos:
        if not video.is_file():
            raise FileNotFoundError(video)


def prepare_data(config: dict) -> Path:
    dataset = config["dataset"]
    source = (ROOT / dataset["source"]).resolve()
    data = (ROOT / dataset["prepared"]).resolve()
    if not (source / "meta/info.json").is_file():
        raise FileNotFoundError(f"Expected a local LeRobot v3 snapshot including {source / 'meta/info.json'}")
    if not data.exists():
        python, env = openpi_runtime(config)
        data.parent.mkdir(parents=True, exist_ok=True)
        with (data.parent / f".{data.name}.prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not data.exists():
                _run(
                    python,
                    "prepare.py",
                    env,
                    "--source",
                    source,
                    "--output",
                    data,
                    "--seed",
                    dataset["split_seed"],
                    "--val-episodes",
                    dataset["validation_episodes"],
                    *(["--source-repo", dataset["download"]["repo_id"]] if "download" in dataset else []),
                )
    _verify_prepared(data, source, dataset)
    return data


def _training_env(training: dict, python: Path, env: dict[str, str]) -> dict[str, str]:
    gpus = training.get("gpus", 1)
    selected = select_gpu_visibility(gpus, env)
    if gpus == 1 or training.get("runtime") == "system":
        return selected
    libs = ROOT / "artifacts/g1-driver-libs"
    nccl = libs / "nccl129/usr/lib/x86_64-linux-gnu/libnccl.so.2"
    kernel = Path("/proc/driver/nvidia/version")
    matching_host = kernel.is_file() and "580.178.04 " in kernel.read_text()
    mode = training.get("runtime", "auto")
    if mode == "local_driver" or (mode == "auto" and matching_host and libs.is_dir()):
        runtime = python.parents[1] / "lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
        for path in (nccl, libs / "libnvidia-ml.so.1", runtime):
            if not path.exists():
                raise FileNotFoundError(f"Missing local multi-GPU runtime component: {path}")
        selected.update(
            LD_PRELOAD=os.pathsep.join(filter(None, [str(nccl), env.get("LD_PRELOAD")])),
            LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(libs), str(runtime), env.get("LD_LIBRARY_PATH")])),
            NCCL_P2P_DISABLE="1",
            NCCL_SHM_DISABLE="1",
            NCCL_NET="Socket",
            NCCL_SOCKET_IFNAME="lo",
            NCCL_CUMEM_HOST_ENABLE="0",
        )
    return selected


def run_train(config: dict, data: Path, python: Path, env: dict[str, str], run: Path) -> None:
    training = config["training"]
    total = training["total_steps"]
    splits = json.loads((data / "manifest.json").read_text())["splits"]
    batch = training["batch_size"]
    if any(batch > splits[split]["frames"] for split in ("train", "val")):
        raise ValueError("Training and held-out splits must each have at least batch_size frames")
    base = (ROOT / config["model"]["base_checkpoint"]).resolve()
    if not (base / "params").is_dir():
        raise FileNotFoundError(f"Missing base checkpoint parameters at {base / 'params'}")
    openpi = (ROOT / config["model"]["openpi_src"]).resolve()
    _run(
        python,
        "train.py",
        _training_env(training, python, env),
        "--gpus",
        training.get("gpus", 1),
        "--data-dir",
        data,
        "--base-checkpoint",
        base,
        "--openpi-src",
        openpi,
        "--output-dir",
        run / f"run-{total}",
        "--steps",
        total,
        "--save-every",
        training["save_every"],
        "--batch-size",
        batch,
        "--seed",
        training["seed"],
        "--workers",
        training["workers"],
        "--warmup",
        min(total - 1, 100),
        *(["--save-step-zero"] if config.get("bench", {}).get("enabled", True) else []),
        *(["--tensorboard"] if training.get("tensorboard") else []),
    )


def run_offline(config: dict, data: Path, python: Path, env: dict[str, str], run: Path) -> None:
    step = config["training"]["total_steps"]
    offline = config["offline"]
    heldout = run / "heldout"
    heldout.mkdir(exist_ok=True)
    _run(
        python,
        "evaluate.py",
        select_gpu_visibility(1, env),
        "evaluate",
        "--checkpoint",
        run / f"run-{step}/checkpoints/{step}",
        "--data-dir",
        data,
        "--batch-size",
        offline["batch_size"],
        "--seed",
        offline["seed"],
        "--output",
        heldout / f"step-{step}.json",
    )
