# SPDX-License-Identifier: Apache-2.0
"""Compare the recorded demonstration and a checkpoint in the calibrated episode-0 scene."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

from examples.g1_storecups_arena.serve import inference_checkpoint
from scripts.g1_storecups.episode0_report import write_comparison
from scripts.g1_storecups.workflow import ensure_robot
from scripts.g1_storecups.replay import DEFAULT_CONFIG, load_config
from scripts.g1_storecups.workflow_bench import ASSETS, ROOT, _docker_command, run_bench
from scripts.g1_storecups.workflow_train import openpi_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/unitree/G1_Dex1_StoreCups")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="Arena and OpenPI settings from replay YAML"
    )
    parser.add_argument("--output", type=Path, required=True, help="New diagnostic output directory")
    parser.add_argument("--demo-steps", type=int, default=400)
    parser.add_argument("--policy-steps", type=int, default=993)
    args = parser.parse_args()
    if not all(1 <= n <= 993 for n in (args.demo_steps, args.policy_steps)):
        parser.error("step counts must be between 1 and 993")
    source, output, path = args.source.resolve(), args.output.resolve(), args.config.resolve()
    checkpoint = inference_checkpoint(args.checkpoint)
    os.chdir(ROOT)
    config = load_config(path)
    runtime, env = openpi_runtime(config, for_training=False)
    gpu = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    bench = {"gpu": gpu, **config["bench"], "episodes": 1, "evaluator": "examples.g1_storecups_arena.episode0_replay"}
    ensure_robot(Path(bench["robot"]).resolve())
    ASSETS.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=ASSETS) as tmp:
        inputs = Path(tmp) / "inputs.npz"
        subprocess.run([runtime, "-m", "scripts.g1_storecups.episode0_inputs", source, inputs], env=env, check=True)
        shared = ["--inputs", str(Path("/benchmark") / inputs.relative_to(ROOT))]
        with tempfile.TemporaryDirectory(dir=output) as staging, (output / "demo-arena.log").open("w") as log:
            command = _docker_command(
                bench,
                Path(staging),
                f"storecups-ep0-{uuid.uuid4().hex}",
                [*shared, "--mode", "demo", "--steps", str(args.demo_steps)],
            )
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            (Path(staging) / "rollout").rename(output / "demo")
        run_bench(
            bench,
            runtime,
            env,
            checkpoint,
            output / "policy",
            evaluator_args=[*shared, "--mode", "policy", "--steps", str(args.policy_steps)],
        )
    print(write_comparison(output, checkpoint))


if __name__ == "__main__":
    main()
