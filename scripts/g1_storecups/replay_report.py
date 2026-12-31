# SPDX-License-Identifier: Apache-2.0
"""Report existing checkpoints evaluated on the same simulated scenes."""

from pathlib import Path

from .report_common import closed_loop_sections, publish_report


def report_checkpoints(entries: list[dict]) -> list[tuple[str, str, Path]]:
    return [
        (entry["name"], entry["path"], Path(f"bench/checkpoint-{index}/results.json"))
        for index, entry in enumerate(entries, start=1)
    ]


def write_replay_report(config: dict, run: Path) -> Path:
    checkpoints = report_checkpoints(config["checkpoints"])
    return publish_report(run, closed_loop_sections(config["bench"], run, checkpoints))
