# SPDX-License-Identifier: Apache-2.0
"""Write a Markdown assessment from the final StoreCups checkpoint and its validation and simulation outputs."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def read_policy_results(path: Path, seeds: range, horizon: int, storecups: bool) -> list[dict]:
    result = json.loads(path.read_text())
    rows = result["episodes"]
    if result["mode"] != "policy" or len(rows) != len(seeds):
        raise ValueError(f"{path}: expected {len(seeds)} policy episodes")
    for seed, row in zip(seeds, rows, strict=True):
        if type(row["seed"]) is not int or row["seed"] != seed:
            raise ValueError(f"{path}: expected seed {seed}")
        if type(row["success"]) is not bool or type(row["steps"]) is not int or not 0 < row["steps"] <= horizon:
            raise ValueError(f"{path}: invalid outcome or step count for seed {seed}")
        if not row["success"] and row["steps"] != horizon:
            raise ValueError(f"{path}: unsuccessful episode ended before timeout for seed {seed}")
        layout = row["start_xy"]
        if (
            not isinstance(layout, list)
            or not layout
            or (storecups and len(layout) != 3)
            or not all(isinstance(xy, list) and len(xy) == 2 and all(_number(x) for x in xy) for xy in layout)
        ):
            raise ValueError(f"{path}: expected finite initial XY positions for the scene objects")
    rate = result["success_rate"]
    if not _number(rate) or not math.isclose(rate, sum(row["success"] for row in rows) / len(rows)):
        raise ValueError(f"{path}: recorded success rate differs from episode outcomes")
    return rows


def write_report(config: dict, run: Path) -> Path:
    """Publish an assessment of the final checkpoint once both evaluations are complete."""
    step = config["training"]["total_steps"]
    training_dir = run / f"run-{step}"
    gpu_count = json.loads((training_dir / "run.json").read_text())["gpu_count"]
    bench = config["bench"]
    seeds = range(bench["seed"], bench["seed"] + bench["episodes"])
    if not seeds:
        raise ValueError("At least one policy episode is required")
    offline = json.loads((run / f"heldout/step-{step}.json").read_text())
    checkpoint = training_dir / "checkpoints" / str(step)
    if Path(offline["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"Offline checkpoint differs from {checkpoint}")
    episodes = offline["episodes"]
    frames = sum(row["frames"] for row in episodes)
    if not episodes or frames <= 0 or frames != offline["protocol"]["target_frames"]:
        raise ValueError("Incomplete offline evaluation")
    arm, grip = (offline["frame_weighted"][metric] for metric in ("arm_mae_rad", "gripper_mae_units"))
    if not all(_number(value) and value >= 0 for value in (arm, grip)):
        raise ValueError(f"Invalid offline metrics for {checkpoint}")

    rows = read_policy_results(
        run / f"bench/step-{step}/results.json",
        seeds,
        bench["seconds"] * bench["control_hz"],
        bench["evaluator"] == "examples.g1_storecups_arena.evaluate",
    )
    count = sum(row["success"] for row in rows)
    lines = [
        f"# {bench['name']} 评估报告",
        "",
        f"示范数据为 `{config['dataset']['source']}`。从 `{config['model']['base_checkpoint']}` 初始化 LoRA 微调，"
        f"全程使用 {gpu_count} 张 GPU，完成 {step} 步。",
        f"仿真布局种子 {seeds[0]}–{seeds[-1]}，每回合 {bench['seconds']} 秒，每执行 {bench['replan']} 个动作重新观测。",
        f"离线验证覆盖 {len(episodes)} 条示范、{frames} 帧。动作误差按帧加权。",
        "",
        "| 最终 checkpoint | 闭环成功/回合 | 成功率 | 手臂 MAE (rad) | 夹爪 MAE (数据单位) |",
        "|---|---:|---:|---:|---:|",
        f"| {step} | {count}/{len(rows)} | {count / len(rows):.1%} | {arm:.4f} | {grip:.4f} |",
        "",
        f"[运行配置](config.yaml) · [训练记录](run-{step}/run.json) · "
        f"[离线指标与协议](heldout/step-{step}.json) · [逐回合结果](bench/step-{step}/results.json)",
    ]
    report = run / "REPORT.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run, delete_on_close=False) as tmp:
        tmp.write("\n".join(lines) + "\n")
        tmp.close()
        Path(tmp.name).replace(report)
    return report
