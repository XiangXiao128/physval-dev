# SPDX-License-Identifier: Apache-2.0
"""Evaluate one or two existing StoreCups checkpoints on the same closed-loop simulation protocol."""

import argparse
import os
from pathlib import Path
import subprocess
from typing import Any

import yaml

from examples.g1_storecups_arena.serve import inference_checkpoint

from .replay_report import write_replay_report
from .workflow import BENCH_SCHEMA, ROOT, TEXT, create_run, ensure_robot, fields, load_bench_yaml
from .workflow_bench import run_bench
from .workflow_train import openpi_runtime

DEFAULT_CONFIG = ROOT / "configs/experiments/g1_storecups_replay.yaml"
SCHEMA = fields(
    {
        "output_root": TEXT,
        "model": fields({"openpi_src": TEXT}),
        "checkpoints": {
            "type": "array",
            "minItems": 1,
            "maxItems": 2,
            "items": fields({"name": TEXT, "path": TEXT}),
        },
        "bench": BENCH_SCHEMA,
    }
)


def load_config(path: Path) -> dict[str, Any]:
    config = load_bench_yaml(path, SCHEMA)
    names = [entry["name"].strip() for entry in config["checkpoints"]]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Each checkpoint needs a nonempty, distinct name for the evaluation report")
    return config


def execute(config: dict) -> Path:
    # Validate both inference bundles before starting a potentially long baseline rollout.
    checkpoints = [inference_checkpoint(Path(entry["path"])) for entry in config["checkpoints"]]
    bench = config["bench"]
    python, env = openpi_runtime(config, for_training=False)
    subprocess.run(["docker", "image", "inspect", bench["image"]], check=True, stdout=subprocess.DEVNULL)
    ensure_robot(Path(bench["robot"]).resolve())
    run = create_run(config)
    print(f"Evaluation directory: {run}", flush=True)
    for index, (entry, checkpoint) in enumerate(zip(config["checkpoints"], checkpoints, strict=True), start=1):
        print(f"Running checkpoint {index}/{len(checkpoints)}: {entry['name']} ({checkpoint})", flush=True)
        run_bench(bench, python, env, checkpoint, run / f"bench/checkpoint-{index}", layouts_path=run / "layouts.json")
    return write_replay_report(config, run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Replay YAML; paths use the repo root")
    args = parser.parse_args()
    path = args.config.resolve()
    os.chdir(ROOT)
    try:
        report = execute(load_config(path))
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    print(f"Evaluation report: {report}", flush=True)


if __name__ == "__main__":
    main()
