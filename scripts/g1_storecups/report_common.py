# SPDX-License-Identifier: Apache-2.0
"""Validate StoreCups rollouts and render the shared closed-loop tables."""

import json
import math
import re
from operator import eq
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.g1_storecups_arena.episode0.layouts import DEFAULT_LAYOUT, OBJECTS, SCENE, validate_plan

from .workflow_bench import STORECUPS_EVALUATOR


def is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _matching_xy(observed: list, planned: list) -> bool:
    # Isaac reports the reset tensor in float32 world coordinates.
    return len(observed) == len(planned) and all(
        math.isclose(value, expected, rel_tol=0, abs_tol=1e-6)
        for pair, target in zip(observed, planned, strict=True)
        for value, expected in zip(pair, target, strict=True)
    )


def read_scene_plan(bench: dict, run: Path, seeds: range) -> dict | None:
    manifest = run / "layouts.json"
    if "layout" not in bench and not manifest.exists():
        return None
    if not manifest.is_file():
        raise ValueError(f"{manifest}: missing shared layout manifest for StoreCups")
    plan = json.loads(manifest.read_text())
    validate_plan(plan)
    if (DEFAULT_LAYOUT | plan["layout"]) != (DEFAULT_LAYOUT | bench.get("layout", {})):
        raise ValueError(f"{manifest}: layout parameters differ from the benchmark configuration")
    manifest_seeds = [row["seed"] for row in plan["episodes"]]
    if any(type(value) is not int for value in manifest_seeds) or manifest_seeds != list(seeds):
        raise ValueError(f"{manifest}: episode seeds differ from the benchmark configuration")
    return plan


def read_policy_results(
    path: Path, seeds: range, horizon: int, storecups: bool, plan: dict | None = None
) -> list[dict]:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"{path}: expected a policy results object")
    if storecups:
        if plan is not None:
            if result.get("scene") != SCENE or result.get("object_order") != list(OBJECTS):
                raise ValueError(f"{path}: scene or object_order differs from the shared StoreCups protocol")
        elif "scene" in result or "object_order" in result:
            raise ValueError(f"{path}: versioned StoreCups results require the shared layouts.json")
    rows = result.get("episodes")
    if result.get("mode") != "policy" or not isinstance(rows, list) or len(rows) != len(seeds):
        raise ValueError(f"{path}: expected {len(seeds)} policy episodes")
    for index, (seed, row) in enumerate(zip(seeds, rows, strict=True)):
        if not isinstance(row, dict) or type(row.get("seed")) is not int or row["seed"] != seed:
            raise ValueError(f"{path}: expected seed {seed}")
        if type(row.get("success")) is not bool or type(row.get("steps")) is not int or not 0 < row["steps"] <= horizon:
            raise ValueError(f"{path}: invalid outcome or step count for seed {seed}")
        if not row["success"] and row["steps"] != horizon:
            raise ValueError(f"{path}: unsuccessful episode ended before timeout for seed {seed}")
        layout = row.get("start_xy")
        if (
            not isinstance(layout, list)
            or not layout
            or (storecups and len(layout) != (len(OBJECTS) if plan is not None else 3))
            or not all(isinstance(xy, list) and len(xy) == 2 and all(is_finite_number(x) for x in xy) for xy in layout)
        ):
            raise ValueError(f"{path}: expected finite initial XY positions for the scene objects")
        if plan is not None and not _matching_xy(layout, plan["episodes"][index]["start_xy"]):
            raise ValueError(f"{path}: seed {seed} reset coordinates differ from layouts.json")
    rate = result.get("success_rate")
    if not is_finite_number(rate) or not math.isclose(rate, sum(row["success"] for row in rows) / len(rows)):
        raise ValueError(f"{path}: recorded success rate differs from episode outcomes")
    return rows


def markdown_literal(text: str) -> str:
    """Render configured names and paths as literal Markdown table cells."""
    text = " ".join(text.splitlines()).replace("|", r"\|")
    ticks = "`" * (1 + max((len(match) for match in re.findall(r"`+", text)), default=0))
    return f"{ticks} {text} {ticks}"


def closed_loop_sections(
    bench: dict, run: Path, checkpoints: list[tuple[str, str, Path]], *, stage_deltas: bool = False
) -> list[str]:
    """Render each checkpoint's display name, weights path and run-relative results file."""
    seeds = range(bench["seed"], bench["seed"] + bench["episodes"])
    if not seeds or not checkpoints:
        raise ValueError("Expected at least one checkpoint and episode")
    storecups = bench["evaluator"] == STORECUPS_EVALUATOR
    plan = read_scene_plan(bench, run, seeds) if storecups else None
    labels = []
    results = []
    counts = []
    lines = [
        "# 策略评估报告",
        "",
        "## 闭环评测",
        "",
        f"任务 {markdown_literal(bench['name'])}，每份权重运行 {len(seeds)} 个回合，"
        f"种子 {seeds[0]}–{seeds[-1]}。每回合限时 {bench['seconds']} 秒，控制频率 {bench['control_hz']} Hz，"
        f"每执行 {bench['replan']} 个动作重新观测。[运行配置](config.yaml)",
    ]
    if plan:
        layout = DEFAULT_LAYOUT | plan["layout"]
        mode = "固定布局" if layout["mode"] == "fixed" else "随机布局"
        lines.extend(["", f"三杯一架，{mode}。场景 `{SCENE}`。[逐种子布局清单](layouts.json)"])
        if layout["mode"] == "random":
            cup_x, cup_y = layout["cup_xy_range_m"]
            rack_x, rack_y = layout["rack_xy_range_m"]
            lines.append(f"杯子 x/y 偏移上限为 {cup_x:g}/{cup_y:g} m，杯架为 {rack_x:g}/{rack_y:g} m。")
    elif storecups:
        lines.extend(["", "历史两杯一架评测（旧版场景）。"])
    lines.extend(["", "| 模型 | 权重路径 | 成功回合 / 总回合 | 成功率 | 原始结果 |", "|---|---|---:|---:|---|"])
    for name, weight_path, source in checkpoints:
        label = markdown_literal(name)
        labels.append(label)
        episodes = read_policy_results(run / source, seeds, bench["seconds"] * bench["control_hz"], storecups, plan)
        count = sum(row["success"] for row in episodes)
        counts.append(count)
        results.append(episodes)
        lines.append(
            f"| {label} | {markdown_literal(weight_path)} | {count}/{len(seeds)} | {count / len(seeds):.1%} | "
            f"[回合记录]({source.as_posix()}) |"
        )

    if stage_deltas:
        if len(results) != 3:
            raise ValueError("Workflow comparison requires base, step 0, and final checkpoints")
        comparisons = [(0, 1, "初始化差值"), (1, 2, "训练差值"), (0, 2, "总差值")]
    else:
        comparisons = [(0, index, "") for index in range(1, len(results))]
    for left, right, stage in comparisons:
        pairs = list(zip(results[left], results[right], strict=True))
        same_xy = _matching_xy if plan else eq
        if any(not same_xy(first["start_xy"], second["start_xy"]) for first, second in pairs):
            raise ValueError("Checkpoints were evaluated with different initial layouts")
        delta = 100 * (counts[right] - counts[left]) / len(seeds)
        wins = sum(second["success"] and not first["success"] for first, second in pairs)
        losses = sum(first["success"] and not second["success"] for first, second in pairs)
        lines.extend(
            [
                "",
                *([f"**{stage}**", ""] if stage else []),
                f"{labels[right]} 相对 {labels[left]} 的闭环成功率差为 **{delta:+.1f} 个百分点**。",
                f"仅 {labels[right]} 成功的场景有 {wins} 个，仅 {labels[left]} 成功的场景有 {losses} 个。",
            ]
        )

    positions = ["杯 A", "杯 B", "杯 C", "杯架"] if plan else []
    headings = ["种子", *positions, *labels]
    lines.extend(["", "## 逐场景结果", ""])
    if plan:
        lines.extend(["初始位置为仿真复位时的世界坐标 (x, y)，单位为米。", ""])
    lines.extend(["| " + " | ".join(headings) + " |", "|---:|" + "---|" * (len(headings) - 1)])
    for seed, outcomes in zip(seeds, zip(*results, strict=True), strict=True):
        cells = [f"{'成功' if row['success'] else '超时'}（{row['steps']} 步）" for row in outcomes]
        if plan:
            cells = [f"({x:.4f}, {y:.4f})" for x, y in outcomes[0]["start_xy"]] + cells
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")

    return lines


def _write_report_file(path: Path, content: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(content)
        tmp.close()
        Path(tmp.name).replace(path)


def publish_report(run: Path, lines: list[str]) -> Path:
    from markdown_it import MarkdownIt

    markdown = "\n".join(lines) + "\n"
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(markdown)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>策略评估报告</title>
<style>
body {{ font: 1rem/1.65 system-ui, sans-serif; color: #172329; margin: auto; max-width: 78rem; padding: 1.5rem; }}
table {{ display: block; overflow-x: auto; border-collapse: collapse; margin: 1rem 0; }}
th, td {{ border: 1px solid #becbd0; padding: .4rem .7rem; }} th {{ background: #eff4f5; }}
img {{ max-width: 100%; height: auto; }} pre {{ overflow-x: auto; }} a {{ color: #075985; }} code {{ overflow-wrap: anywhere; }}
</style></head><body><main>
{body}
</main></body></html>
"""
    _write_report_file(run / "REPORT.html", html)
    report = run / "REPORT.md"
    _write_report_file(report, markdown)
    return report
