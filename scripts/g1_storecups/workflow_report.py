# SPDX-License-Identifier: Apache-2.0
"""Combine training history, held-out metrics and closed-loop evaluation in Markdown and HTML reports."""

import json
from pathlib import Path
import shlex

import yaml

from .replay_report import report_checkpoints

from .loss_curve import write_loss_curve
from .report_common import closed_loop_sections, is_finite_number, publish_report
from .workflow_bench import ROOT

TENSORBOARD_URL = "http://127.0.0.1:6006/"


def tensorboard_command(config: dict, run: Path) -> str:
    executable = (ROOT / config["model"]["openpi_src"]).resolve() / ".venv/bin/tensorboard"
    logdir = run.resolve() / f"run-{config['training']['total_steps']}" / "tensorboard"
    return shlex.join([str(executable), "--logdir", str(logdir), "--host", "127.0.0.1", "--port", "6006"])


def write_report(config: dict, run: Path) -> Path:
    """Publish an assessment of the final checkpoint once both evaluations are complete."""
    step = config["training"]["total_steps"]
    training_dir = run / f"run-{step}"
    gpu_count = json.loads((training_dir / "run.json").read_text())["gpu_count"]
    offline = json.loads((run / f"heldout/step-{step}.json").read_text())
    checkpoint = training_dir / "checkpoints" / str(step)
    if Path(offline["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"Offline checkpoint differs from {checkpoint}")
    episodes = offline["episodes"]
    frames = sum(row["frames"] for row in episodes)
    if not episodes or frames <= 0 or frames != offline["protocol"]["target_frames"]:
        raise ValueError("Incomplete offline evaluation")
    arm, grip = (offline["frame_weighted"][metric] for metric in ("arm_mae_rad", "gripper_mae_units"))
    if not all(is_finite_number(value) and value >= 0 for value in (arm, grip)):
        raise ValueError(f"Invalid offline metrics for {checkpoint}")

    loss = offline["frame_weighted"].get("flow_loss")
    if loss is not None and (not is_finite_number(loss) or loss < 0):
        raise ValueError(f"Invalid offline flow loss for {checkpoint}")

    weights = checkpoint.resolve()
    weight_path = weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights
    checkpoints = [(f"step-{step}", str(weight_path), Path(f"bench/step-{step}/results.json"))]
    if not config["bench"].get("enabled", True):
        lines = ["# 策略评估报告", "", "闭环评测已按配置跳过。"]
    elif (run / "replay.yaml").is_file():
        entries = yaml.safe_load((run / "replay.yaml").read_text())["checkpoints"]
        lines = closed_loop_sections(config["bench"], run, report_checkpoints(entries), stage_deltas=True)
    else:
        # Historical workflow runs evaluated only the final checkpoint.
        lines = closed_loop_sections(config["bench"], run, checkpoints)
    lines.extend(
        [
            "",
            "## 微调",
            "",
            f"示范数据为 `{config['dataset']['source']}`。从 `{config['model']['base_checkpoint']}` 初始化 LoRA 微调，"
            f"全程使用 {gpu_count} 张 GPU，完成 {step} 步。[训练记录](run-{step}/run.json)",
            "",
            "### 训练 loss",
            "",
        ]
    )
    if (training_dir / "steps.jsonl").is_file():
        curve = write_loss_curve(training_dir)
        lines.extend(
            [
                f"![每次参数更新的训练 loss]({curve.relative_to(run).as_posix()})",
                "",
                f"[逐步训练日志](run-{step}/steps.jsonl)",
            ]
        )
    else:
        lines.append("本次运行未提供 `steps.jsonl`，训练 loss 曲线不可用。")

    if config["training"].get("tensorboard"):
        lines.extend(
            [
                "",
                "### TensorBoard",
                "",
                "在训练机的另一个终端运行以下命令，查看本次训练的指标。",
                "",
                "```bash",
                tensorboard_command(config, run),
                "```",
                "",
                f"[打开 TensorBoard]({TENSORBOARD_URL})",
            ]
        )

    loss_cell = "—" if loss is None else f"{loss:.4f}"
    lines.extend(
        [
            "",
            "## 离线验证",
            "",
            f"验证集覆盖 {len(episodes)} 条示范、{frames} 帧。指标按帧加权。",
            "",
            "| Flow loss | 手臂 MAE (rad) | 夹爪 MAE (数据单位) |",
            "|---:|---:|---:|",
            f"| {loss_cell} | {arm:.4f} | {grip:.4f} |",
            "",
            f"[离线指标与协议](heldout/step-{step}.json)",
        ]
    )
    return publish_report(run, lines)
