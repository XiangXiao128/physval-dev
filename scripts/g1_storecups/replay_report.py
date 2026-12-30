# SPDX-License-Identifier: Apache-2.0
"""Report successes and paired outcomes for existing checkpoints evaluated in simulation."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .workflow_bench import STORECUPS_EVALUATOR
from .workflow_report import read_policy_results


def _literal(text: str) -> str:
    """Render configured names and paths as literal Markdown table cells."""
    text = " ".join(text.splitlines()).replace("|", r"\|")
    ticks = "`" * (1 + max((len(match) for match in re.findall(r"`+", text)), default=0))
    return f"{ticks} {text} {ticks}"


def write_replay_report(config: dict, run: Path) -> Path:
    """Check policy outcomes and paired layouts before publishing the Markdown report."""
    bench = config["bench"]
    checkpoints = config["checkpoints"]
    seeds = range(bench["seed"], bench["seed"] + bench["episodes"])
    if not seeds or len(checkpoints) not in (1, 2):
        raise ValueError("Expected one or two checkpoints and at least one episode")
    labels = [_literal(checkpoint["name"]) for checkpoint in checkpoints]
    results = []
    counts = []
    lines = [
        "# 闭环仿真评估报告",
        "",
        f"任务 {_literal(bench['name'])}，每份权重运行 {len(seeds)} 个回合，"
        f"种子 {seeds[0]}–{seeds[-1]}。每回合限时 {bench['seconds']} 秒，控制频率 {bench['control_hz']} Hz，"
        f"每执行 {bench['replan']} 个动作重新观测。[运行配置](config.yaml)",
        "",
        "| 模型 | 权重路径 | 成功回合 / 总回合 | 成功率 | 原始结果 |",
        "|---|---|---:|---:|---|",
    ]
    for index, (checkpoint, label) in enumerate(zip(checkpoints, labels, strict=True), start=1):
        source = Path("bench") / f"checkpoint-{index}" / "results.json"
        episodes = read_policy_results(
            run / source, seeds, bench["seconds"] * bench["control_hz"], bench["evaluator"] == STORECUPS_EVALUATOR
        )
        count = sum(row["success"] for row in episodes)
        counts.append(count)
        results.append(episodes)
        lines.append(
            f"| {label} | {_literal(checkpoint['path'])} | {count}/{len(seeds)} | {count / len(seeds):.1%} | "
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

    report = run / "REPORT.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run, delete_on_close=False) as tmp:
        tmp.write("\n".join(lines) + "\n")
        tmp.close()
        Path(tmp.name).replace(report)
    return report
