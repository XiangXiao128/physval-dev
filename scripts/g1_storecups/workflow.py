# SPDX-License-Identifier: Apache-2.0
"""Run the configured G1 StoreCups training and final policy evaluation from the repository root."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any, Iterator

import jsonschema
import yaml

from examples.g1_storecups_arena.episode0.layouts import DEFAULT_LAYOUT, make_plan
from examples.g1_storecups_arena.fetch_robot import ROBOT
from scripts.g1_storecups.workflow_bench import ROOT, STORECUPS_EVALUATOR, evaluate_checkpoints
from scripts.g1_storecups.workflow_report import TENSORBOARD_URL, tensorboard_command, write_report
from scripts.g1_storecups.workflow_train import openpi_runtime, prepare_data, run_offline, run_train

DEFAULT_CONFIG = ROOT / "configs/experiments/g1_storecups_pi05.yaml"
# YAML integers feed Python range() and CUDA device selection without coercion.
Validator = jsonschema.validators.extend(
    jsonschema.Draft202012Validator,
    type_checker=jsonschema.Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, item: type(item) is int
    ),
)
TEXT = {"type": "string", "minLength": 1}
NATURAL = {"type": "integer", "minimum": 0}
POSITIVE = {"type": "integer", "minimum": 1}


def fields(properties: dict, *, optional: tuple[str, ...] = ()) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": [key for key in properties if key not in optional],
        "additionalProperties": False,
    }


XY_RANGE = {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 2, "maxItems": 2}
BENCH_SCHEMA = fields(
    {
        "name": TEXT,
        "image": TEXT,
        "robot": TEXT,
        "control_hz": POSITIVE,
        "evaluator": {"type": "string", "pattern": r"^[a-zA-Z_]\w*(\.[a-zA-Z_]\w*)+$"},
        "launcher": {"enum": ["auto", "docker", "local_driver"]},
        "policy_gpu": NATURAL,
        "gpu": NATURAL,
        "port": {"type": "integer", "minimum": 1, "maximum": 65535},
        "seed": NATURAL,
        "episodes": POSITIVE,
        "layout": fields(
            {"mode": {"enum": ["fixed", "random"]}, "cup_xy_range_m": XY_RANGE, "rack_xy_range_m": XY_RANGE},
            optional=("cup_xy_range_m", "rack_xy_range_m"),
        ),
        "seconds": POSITIVE,
        "replan": {"type": "integer", "minimum": 1, "maximum": 50},
    },
    optional=("gpu", "policy_gpu", "layout"),
)


CONFIG = fields(
    {
        "output_root": TEXT,
        "dataset": fields(
            {
                "source": TEXT,
                "prepared": TEXT,
                "split_seed": NATURAL,
                "validation_episodes": POSITIVE,
                "download": fields({"repo_id": TEXT, "revision": {"type": "string", "pattern": "^[0-9a-f]{40}$"}}),
            },
            optional=("download",),
        ),
        "model": fields(
            {
                "base_checkpoint": TEXT,
                "openpi_src": TEXT,
                "download_uri": {"type": "string", "pattern": "^gs://[^/]+/.+"},
            },
            optional=("download_uri",),
        ),
        "training": fields(
            {
                "total_steps": {"type": "integer", "minimum": 2},
                "batch_size": POSITIVE,
                "workers": NATURAL,
                "seed": NATURAL,
                "save_every": POSITIVE,
                "tensorboard": {"type": "boolean"},
                "gpus": {"oneOf": [{"const": "all"}, POSITIVE]},
                "runtime": {"enum": ["auto", "system", "local_driver"]},
            },
            optional=("gpus", "runtime", "tensorboard"),
        ),
        "offline": fields({"seed": NATURAL, "batch_size": POSITIVE}),
        "bench": {
            **BENCH_SCHEMA,
            "properties": {**BENCH_SCHEMA["properties"], "enabled": {"type": "boolean"}},
            "required": [],
            "anyOf": [
                {"required": BENCH_SCHEMA["required"]},
                {"required": ["enabled"], "properties": {"enabled": {"const": False}}},
            ],
        },
    }
)


def load_bench_yaml(path: Path, schema: dict) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    error = next(Validator(schema).iter_errors(config), None)
    if error:
        raise ValueError(f"{path}: {error.json_path}: {error.message}")
    bench = config["bench"]
    if not bench.get("enabled", True):
        return config
    robot = Path(bench["robot"]).resolve()
    if not robot.is_relative_to(ROOT):
        raise ValueError("bench.robot must be accessible inside the repository mount")
    if bench["evaluator"] == STORECUPS_EVALUATOR:
        if robot.name != ROBOT or bench["control_hz"] != 30:
            raise ValueError(f"The StoreCups evaluator expects {ROBOT} and 30 Hz control")
        layout = {**deepcopy(DEFAULT_LAYOUT), **bench.get("layout", {})}
        if not all(math.isfinite(v) for key in ("cup_xy_range_m", "rack_xy_range_m") for v in layout[key]):
            raise ValueError("bench.layout ranges must be finite")
        bench["layout"] = layout
    return config


def load_config(path: Path) -> dict[str, Any]:
    config = load_bench_yaml(path, CONFIG)
    training = config["training"]
    training.setdefault("gpus", 1)
    training.setdefault("runtime", "auto")
    if isinstance(training["gpus"], int) and training["batch_size"] % training["gpus"]:
        raise ValueError("training.batch_size must be divisible by training.gpus")
    return config


@contextmanager
def asset_lock(path: Path) -> Iterator[None]:
    """Serialize publishes to each shared asset path while allowing independent experiment outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / f".{path.name}.workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ensure_directory(path: Path, marker: str, command: list[str] | None, env: dict[str, str]) -> None:
    """Use a local input as-is, or atomically publish a freshly downloaded directory."""
    if not path.exists():
        if command is None:
            raise FileNotFoundError(f"Missing configured local input: {path}")
        with asset_lock(path):
            if not path.exists():
                with TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / "input"
                    subprocess.run([*command, str(staged)], env=env, check=True)
                    (staged / marker).stat()
                    staged.rename(path)
    (path / marker).stat()


def ensure_inputs(config: dict, python: Path, env: dict[str, str]) -> None:
    dataset, model = config["dataset"], config["model"]
    source = Path(dataset["source"]).resolve()
    remote = dataset.get("download")
    hf = None
    if remote:
        hf = [
            "hf",
            "download",
            remote["repo_id"],
            "--repo-type",
            "dataset",
            "--revision",
            remote["revision"],
            "--local-dir",
        ]
    ensure_directory(source, "meta/info.json", hf, env)
    metadata = source / ".cache/huggingface/download/meta/info.json.metadata"
    if remote and metadata.exists() and metadata.read_text().partition("\n")[0] != remote["revision"]:
        raise ValueError(f"Local HF revision differs from dataset.download.revision at {source}")

    checkpoint = Path(model["base_checkpoint"]).resolve()
    download = None
    if "download_uri" in model:
        download = [
            str(python),
            "-c",
            "import gcsfs, sys; fs = gcsfs.GCSFileSystem(token='anon'); fs.get(sys.argv[1], sys.argv[2], recursive=True)",
            model["download_uri"].removeprefix("gs://").rstrip("/"),
        ]
    ensure_directory(checkpoint, "params/_METADATA", download, env)

    if config["bench"].get("enabled", True):
        ensure_robot(Path(config["bench"]["robot"]).resolve())


def ensure_robot(robot: Path) -> None:
    if robot.is_file():
        return
    if robot.name != ROBOT:
        raise FileNotFoundError(f"Provide the configured bench.robot asset: {robot}")
    # fetch_robot verifies every official USD layer. Publish the root layer last on a partial install.
    with asset_lock(robot.parent):
        if not robot.exists():
            with TemporaryDirectory(dir=robot.parent.parent) as tmp:
                staged = Path(tmp) / "robot"
                subprocess.run(
                    [sys.executable, "-m", "examples.g1_storecups_arena.fetch_robot", str(staged)], check=True
                )
                robot.parent.mkdir(exist_ok=True)
                for layer in sorted(staged.rglob("*.usd"), key=lambda p: p.name == ROBOT):
                    target = robot.parent / layer.relative_to(staged)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    layer.replace(target)
                robot.stat()


def create_run(config: dict) -> Path:
    bench = config["bench"]
    plan = None
    if bench.get("enabled", True) and bench["evaluator"] == STORECUPS_EVALUATOR:
        plan = make_plan(bench.get("layout", DEFAULT_LAYOUT), bench["seed"], bench["episodes"])
    root = Path(config["output_root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(dir=root, prefix=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-")))
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    if plan is not None:
        (run / "layouts.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return run


def execute(config: dict) -> Path:
    python, env = openpi_runtime(config)
    if config["bench"].get("enabled", True):
        subprocess.run(["docker", "image", "inspect", config["bench"]["image"]], check=True, stdout=subprocess.DEVNULL)
    ensure_inputs(config, python, env)
    data = prepare_data(config)
    run = create_run(config)
    print(f"Training and evaluation directory: {run}", flush=True)
    if config["training"].get("tensorboard"):
        print(
            f"在训练机的另一个终端启动 TensorBoard：\n{tensorboard_command(config, run)}\n查看地址：{TENSORBOARD_URL}",
            flush=True,
        )
    run_train(config, data, python, env, run)
    run_offline(config, data, python, env, run)
    if config["bench"].get("enabled", True):
        from .train import ASSET_ID

        step = config["training"]["total_steps"]
        training = run / f"run-{step}"
        bench = {key: value for key, value in config["bench"].items() if key != "enabled"}
        entries = [
            {
                "name": "pi05_base",
                "path": str(Path(config["model"]["base_checkpoint"]).resolve()),
                "base_norm_stats": str(training / "assets" / ASSET_ID),
            },
            {"name": "step-0", "path": str(training / "snapshots/0")},
            {"name": f"step-{step}", "path": str(training / "checkpoints" / str(step))},
        ]
        replay = {
            "output_root": "outputs/g1_storecups-replay",
            "model": {"openpi_src": config["model"]["openpi_src"]},
            "bench": bench,
            "checkpoints": entries,
        }
        (run / "replay.yaml").write_text(yaml.safe_dump(replay, sort_keys=False, allow_unicode=True))
        evaluate_checkpoints(entries, bench, python, env, run)
    return write_report(config, run)


def run_config_cli(
    name: str, description: str, default: Path, load: Callable[[Path], dict], run: Callable[[dict], Path]
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=default, help=f"{name} YAML; paths use the repo root")
    path = parser.parse_args().config.resolve()
    os.chdir(ROOT)
    try:
        report = run(load(path))
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        parser.exit(1, f"{name} failed: {exc}\n")
    print(f"Evaluation reports:\n{report}\n{report.with_suffix('.html')}", flush=True)


def main() -> None:
    run_config_cli("Workflow", __doc__, DEFAULT_CONFIG, load_config, execute)


if __name__ == "__main__":
    main()
