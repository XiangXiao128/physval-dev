# SPDX-License-Identifier: Apache-2.0
"""Validate StoreCups rollouts and render the shared closed-loop tables."""

import json
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .workflow_bench import STORECUPS_EVALUATOR


def is_finite_number(value: object) -> bool:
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
            or not all(isinstance(xy, list) and len(xy) == 2 and all(is_finite_number(x) for x in xy) for xy in layout)
        ):
            raise ValueError(f"{path}: expected finite initial XY positions for the scene objects")
    rate = result["success_rate"]
    if not is_finite_number(rate) or not math.isclose(rate, sum(row["success"] for row in rows) / len(rows)):
        raise ValueError(f"{path}: recorded success rate differs from episode outcomes")
    return rows


def _literal(text: str) -> str:
    """Render configured names and paths as literal Markdown table cells."""
    text = " ".join(text.splitlines()).replace("|", r"\|")
    ticks = "`" * (1 + max((len(match) for match in re.findall(r"`+", text)), default=0))
    return f"{ticks} {text} {ticks}"


def closed_loop_sections(bench: dict, run: Path, checkpoints: list[tuple[str, str, Path]]) -> list[str]:
    """Render each checkpoint's display name, weights path and run-relative results file."""
    seeds = range(bench["seed"], bench["seed"] + bench["episodes"])
    if not seeds or len(checkpoints) not in (1, 2):
        raise ValueError("Expected one or two checkpoints and at least one episode")
    labels = []
    results = []
    counts = []
    lines = [
        "# 策略评估报告",
        "",
        "## 闭环评测",
        "",
        f"任务 {_literal(bench['name'])}，每份权重运行 {len(seeds)} 个回合，"
        f"种子 {seeds[0]}–{seeds[-1]}。每回合限时 {bench['seconds']} 秒，控制频率 {bench['control_hz']} Hz，"
        f"每执行 {bench['replan']} 个动作重新观测。[运行配置](config.yaml)",
        "",
        "| 模型 | 权重路径 | 成功回合 / 总回合 | 成功率 | 原始结果 |",
        "|---|---|---:|---:|---|",
    ]
    for name, weight_path, source in checkpoints:
        label = _literal(name)
        labels.append(label)
        episodes = read_policy_results(
            run / source, seeds, bench["seconds"] * bench["control_hz"], bench["evaluator"] == STORECUPS_EVALUATOR
        )
        count = sum(row["success"] for row in episodes)
        counts.append(count)
        results.append(episodes)
        lines.append(
            f"| {label} | {_literal(weight_path)} | {count}/{len(seeds)} | {count / len(seeds):.1%} | "
            f"[回合记录]({source.as_posix()}) |"
        )

    if len(results) == 2:
        pairs = list(zip(*results, strict=True))
        if any(first["start_xy"] != second["start_xy"] for first, second in pairs):
            raise ValueError("Checkpoints were evaluated with different initial layouts")
        delta = 100 * (counts[1] - counts[0]) / len(seeds)
        wins = sum(second["success"] and not first["success"] for first, second in pairs)
        losses = sum(first["success"] and not second["success"] for first, second in pairs)
        lines.extend(
            [
                "",
                f"{labels[1]} 相对 {labels[0]} 的闭环成功率差为 **{delta:+.1f} 个百分点**。",
                f"仅 {labels[1]} 成功的场景有 {wins} 个，仅 {labels[0]} 成功的场景有 {losses} 个。",
            ]
        )

    lines.extend(["", "## 逐场景结果", "", "| 种子 | " + " | ".join(labels) + " |", "|---:|" + "---|" * len(labels)])
    for seed, outcomes in zip(seeds, zip(*results, strict=True), strict=True):
        cells = [f"{'成功' if row['success'] else '超时'}（{row['steps']} 步）" for row in outcomes]
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")

    return lines


def publish_report(run: Path, lines: list[str]) -> Path:
    report = run / "REPORT.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run, delete_on_close=False) as tmp:
        tmp.write("\n".join(lines) + "\n")
        tmp.close()
        Path(tmp.name).replace(report)
    return report
