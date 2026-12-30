# SPDX-License-Identifier: Apache-2.0
"""A reset image change invalidates the paired episode-0 result."""

import json
from pathlib import Path

import pytest

from examples.g1_storecups_arena.task import CAMERAS
from scripts.g1_storecups.episode0_report import write_comparison


def test_matched_reset_and_stationary_rack(tmp_path: Path) -> None:
    pose = [0.568, -0.096, 0.8, 0.0, 0.0, 0.0, 1.0]
    for mode in ("demo", "policy"):
        directory = tmp_path / mode
        directory.mkdir()
        (directory / "results.json").write_text(json.dumps({"mode": mode, "control_steps": 210}))
        rows = [{"step": i, "state": [0] * 16, "object_poses_xyzw": {"rack": pose}} for i in range(211)]
        (directory / "trace.jsonl").write_text("\n".join(map(json.dumps, rows)))
        for name in CAMERAS:
            (directory / f"0000-{name}.png").write_bytes(b"identical camera output")
    output = write_comparison(tmp_path, Path("checkpoint"))
    assert json.loads(output.read_text())["policy"]["rack_f210"]["displacement_error_mm"] == pytest.approx(
        148, abs=0.01
    )
    (tmp_path / "policy" / f"0000-{CAMERAS[1]}.png").write_bytes(b"different camera output")
    with pytest.raises(RuntimeError, match="Initial conditions differ"):
        write_comparison(tmp_path, Path("checkpoint"))
