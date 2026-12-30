# SPDX-License-Identifier: Apache-2.0
"""Report existing checkpoints evaluated on the same simulated scenes."""

from pathlib import Path

from .report_common import closed_loop_sections, publish_report


def write_replay_report(config: dict, run: Path) -> Path:
    checkpoints = [
        (entry["name"], entry["path"], Path(f"bench/checkpoint-{index}/results.json"))
        for index, entry in enumerate(config["checkpoints"], start=1)
    ]
    return publish_report(run, closed_loop_sections(config["bench"], run, checkpoints))
