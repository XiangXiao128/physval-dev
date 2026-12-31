# SPDX-License-Identifier: Apache-2.0
"""Record two checkpoints on one layout from a completed StoreCups replay and compare them side by side."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def compose(output: Path) -> Path:
    """Encode the recorded pre-action frames using the OpenPI environment's PyAV and Pillow."""
    import av
    from PIL import Image, ImageDraw, ImageFont

    comparison = json.loads((output / "comparison.json").read_text())
    seed, hz, policies = comparison["seed"], comparison["control_hz"], comparison["checkpoints"]
    steps = [p["recorded"]["steps"] for p in policies]
    for index, count in enumerate(steps, 1):
        frames = output / f"checkpoint-{index}/frames"
        expected = {f"{step:04}.jpg" for step in range(0, count, 2)}
        if {p.name for p in frames.glob("*.jpg")} != expected:
            raise ValueError(f"{frames}: expected one pre-action frame every two steps")
    font = ImageFont.load_default(size=20)
    path = output / f"seed-{seed}-checkpoints.mp4"
    partial = path.with_suffix(".partial.mp4")
    with av.open(str(partial), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=hz // 2)
        stream.width, stream.height, stream.pix_fmt = 1288, 796, "yuv420p"
        stream.options = {"crf": "24", "preset": "fast", "x264-params": "vbv-maxrate=3600:vbv-bufsize=7200"}
        for step in range(0, max(steps), 2):
            panel = Image.new("RGB", (stream.width, stream.height), "#101820")
            draw = ImageDraw.Draw(panel)
            for index, policy in enumerate(policies):
                x = index * 648
                last = steps[index] - 1
                frame_step = min(step, last - last % 2)
                frame = output / f"checkpoint-{index + 1}/frames/{frame_step:04}.jpg"
                with Image.open(frame) as image:
                    if image.size != (640, 720):
                        raise ValueError(f"{frame}: expected a 640 x 720 camera mosaic")
                    panel.paste(image, (x, 38))
                status = "success" if policy["recorded"]["success"] else "timeout"
                title = f"{policy['name']}  |  seed {seed}  |  {step / hz:.2f} s"
                if step >= steps[index]:
                    title += "  |  holding last frame"
                draw.text((x + 6, 6), title, font=font)
                draw.text(
                    (x + 6, 766), f"Head / left + right wrists   |   {status} at {steps[index] / hz:.2f} s", font=font
                )
            for packet in stream.encode(av.VideoFrame.from_image(panel)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    partial.replace(path)
    return path


def record(run: Path, seed: int, output: Path) -> Path:
    from examples.g1_storecups_arena.serve import inference_checkpoint
    from .replay_report import write_video_report
    from .replay import load_config
    from .report_common import read_scene_plan, read_policy_results
    from .workflow_bench import STORECUPS_EVALUATOR, run_bench
    from .workflow_train import openpi_runtime

    config = load_config(run / "config.yaml")
    bench, entries = config["bench"], config["checkpoints"]
    seeds = range(bench["seed"], bench["seed"] + bench["episodes"])
    if bench["evaluator"] != STORECUPS_EVALUATOR or len(entries) != 2 or seed not in seeds:
        raise ValueError("Choose a seed from a two-checkpoint StoreCups replay")
    plan = read_scene_plan(bench, run, seeds)
    if plan is None:
        raise ValueError(f"Missing layout manifest in {run}")
    position = seeds.index(seed)
    horizon = bench["seconds"] * bench["control_hz"]
    originals = [
        read_policy_results(run / f"bench/checkpoint-{i}/results.json", seeds, horizon, True, plan)[position]
        for i in (1, 2)
    ]
    checkpoints = [inference_checkpoint(Path(entry["path"])) for entry in entries]
    python, env = openpi_runtime(config, for_training=False)
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(plan, episodes=[plan["episodes"][position]])
    manifest = output / "layouts.json"
    manifest.write_text(json.dumps(plan, indent=2) + "\n")
    args = ["--record-frames", "--episodes", "1", "--seconds", str(bench["seconds"]), "--replan", str(bench["replan"])]
    policies = []
    for index, (entry, checkpoint, original) in enumerate(zip(entries, checkpoints, originals, strict=True), 1):
        target = output / f"checkpoint-{index}"
        run_bench(
            dict(bench, seed=seed, episodes=1),
            python,
            env,
            checkpoint,
            target,
            evaluator_args=args,
            layouts_path=manifest,
        )
        (recorded,) = read_policy_results(target / "results.json", range(seed, seed + 1), horizon, True, plan)
        policies.append({"name": entry["name"], "path": str(checkpoint), "original": original, "recorded": recorded})
        print(
            f"{entry['name']}: original success={original['success']} ({original['steps']} steps), "
            f"recorded success={recorded['success']} ({recorded['steps']} steps)",
            flush=True,
        )
    comparison = {"source_run": str(run), "seed": seed, "control_hz": bench["control_hz"], "checkpoints": policies}
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    subprocess.run(
        [
            str(python),
            "-c",
            "from pathlib import Path; import sys; from scripts.g1_storecups.replay_video import compose; "
            "compose(Path(sys.argv[1]))",
            str(output),
        ],
        env=env,
        check=True,
    )
    report = write_video_report(output, comparison)
    print(report, report.with_suffix(".html"), sep="\n")
    return output / f"seed-{seed}-checkpoints.mp4"


def main() -> None:
    from .workflow import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed two-checkpoint replay directory")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path, help="New directory for frames, outcomes and MP4")
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    os.chdir(ROOT)
    print(record(run, args.seed, output))


if __name__ == "__main__":
    main()
