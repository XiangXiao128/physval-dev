# SPDX-License-Identifier: Apache-2.0
"""Report existing checkpoints evaluated on the same simulated scenes."""

from pathlib import Path

from .report_common import closed_loop_sections, markdown_literal, publish_report


def write_replay_report(config: dict, run: Path) -> Path:
    checkpoints = [
        (entry["name"], entry["path"], Path(f"bench/checkpoint-{index}/results.json"))
        for index, entry in enumerate(config["checkpoints"], start=1)
    ]
    lines = closed_loop_sections(config["bench"], run, checkpoints)
    return publish_report(run, lines, html_title="策略评估报告")


def write_video_report(output: Path, comparison: dict) -> Path:
    seed = comparison["seed"]
    video = f"seed-{seed}-checkpoints.mp4"
    title = f"种子 {seed} 双 checkpoint 回放"
    lines = [
        f"# {title}",
        "",
        f"控制频率 {comparison['control_hz']} Hz。每侧画面包含头部和左右腕相机。",
        "",
        "| 画面 | Checkpoint | 原评测 | 本次重录 |",
        "|---|---|---|---|",
    ]
    for side, entry in zip(("左", "右"), comparison["checkpoints"], strict=True):
        outcomes = []
        for row in (entry["original"], entry["recorded"]):
            outcomes.append(f"{'成功' if row['success'] else '超时'}（{row['steps']} 步）")
        lines.append(f"| {side} | {markdown_literal(entry['name'])} | {outcomes[0]} | {outcomes[1]} |")
    lines.extend(["", f"[并排回放视频]({video}) · [原评测与重录记录](comparison.json)"])
    return publish_report(output, lines, html_title=title, video=video)
