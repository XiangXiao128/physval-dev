# SPDX-License-Identifier: Apache-2.0
"""Evaluate one or more StoreCups checkpoints on the same closed-loop simulation protocol."""

import json
from pathlib import Path
import subprocess
from typing import Any

from examples.g1_storecups_arena.serve import inference_checkpoint

from .replay_report import write_replay_report
from .workflow import BENCH_SCHEMA, ROOT, TEXT, create_run, ensure_robot, fields, load_bench_yaml, run_config_cli
from .workflow_bench import evaluate_checkpoints
from .workflow_train import openpi_runtime

DEFAULT_CONFIG = ROOT / "configs/experiments/g1_storecups_replay.yaml"
SCHEMA = fields(
    {
        "output_root": TEXT,
        "model": fields({"openpi_src": TEXT}),
        "training_output_root": TEXT,
        "checkpoints": {
            "type": "array",
            "minItems": 1,
            "items": fields({"name": TEXT, "path": TEXT, "base_norm_stats": TEXT}, optional=("base_norm_stats",)),
        },
        "bench": BENCH_SCHEMA,
    },
    optional=("checkpoints", "training_output_root"),
)


def load_config(path: Path) -> dict[str, Any]:
    config = load_bench_yaml(path, SCHEMA)
    names = [entry["name"].strip() for entry in config.get("checkpoints", [])]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Each checkpoint needs a nonempty, distinct name for the evaluation report")
    return config


def latest_checkpoint(root: Path) -> dict:
    """timing.json is written after training restores and verifies its final checkpoint."""
    complete = []
    for timing in root.glob("*/run-*/timing.json"):
        try:
            record = json.loads(timing.read_text())
            step = record["checkpoint_restored_step"]
            if type(step) is not int or step < 1 or timing.parent.name != f"run-{step}":
                continue
            path = inference_checkpoint(timing.parent / "checkpoints" / str(step))
            finished = record.get("completed_at_ns", timing.stat().st_mtime_ns)
            if type(finished) is int:
                complete.append((finished, path, step))
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue
    if complete:
        _, path, step = max(complete)
        return {"name": f"step-{step}", "path": str(path)}
    raise FileNotFoundError(f"No completed training run with a final inference checkpoint under {root}")


def execute(config: dict) -> Path:
    if "checkpoints" not in config:
        root = Path(config.get("training_output_root", "outputs/g1_storecups-workflow"))
        config = dict(config, checkpoints=[latest_checkpoint(root)])
    bench = config["bench"]
    python, env = openpi_runtime(config, for_training=False)
    subprocess.run(["docker", "image", "inspect", bench["image"]], check=True, stdout=subprocess.DEVNULL)
    ensure_robot(Path(bench["robot"]).resolve())
    run = create_run(config)
    print(f"Evaluation directory: {run}", flush=True)
    evaluate_checkpoints(config["checkpoints"], bench, python, env, run)
    return write_replay_report(config, run)


def main() -> None:
    run_config_cli("Replay", __doc__, DEFAULT_CONFIG, load_config, execute)


if __name__ == "__main__":
    main()
