# SPDX-License-Identifier: Apache-2.0
"""Score the frozen episode's rack trajectory against landmarks measured in the real demonstration."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from examples.g1_storecups_arena.task import CAMERAS

# Robot-base XY, held-out stationary video frames near reset and after release.
REAL_SHIFT_MM = np.array([-115.9344, 91.9973])
REAL_F210_MM = np.array([455.0303, -15.1829])
REAL_YAW_CHANGE_DEG = 36.5227


def _heading(pose: list[float]) -> float:
    x, y, z, w = pose[3:]
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def score(directory: Path) -> tuple[dict, dict]:
    result = json.loads((directory / "results.json").read_text())
    rows = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
    if [r["step"] for r in rows] != list(range(result["control_steps"] + 1)):
        raise ValueError(f"Incomplete trajectory at {directory}")
    initial = rows[0]
    reset = {key: initial[key] for key in ("state", "object_poses_xyzw")}
    reset["camera_sha256"] = {
        name: hashlib.sha256((directory / f"0000-{name}.png").read_bytes()).hexdigest() for name in CAMERAS
    }
    result["rack_f210"] = None
    if len(rows) > 210:
        start = initial["object_poses_xyzw"]["rack"]
        end = rows[210]["object_poses_xyzw"]["rack"]
        xy = np.array(end[:2]) * 1000
        shift = xy - np.array(start[:2]) * 1000
        yaw = (_heading(end) - _heading(start) + 90) % 180 - 90
        result["rack_f210"] = {
            "center_xy_mm": xy.tolist(),
            "displacement_xy_mm": shift.tolist(),
            "yaw_change_deg": yaw,
            "yaw_error_deg": abs((yaw - REAL_YAW_CHANGE_DEG + 90) % 180 - 90),
            "absolute_land_error_mm": float(np.linalg.norm(xy - REAL_F210_MM)),
            "displacement_error_mm": float(np.linalg.norm(shift - REAL_SHIFT_MM)),
        }
    return result, reset


def write_comparison(output: Path, checkpoint: Path) -> Path:
    demo, demo_reset = score(output / "demo")
    policy, policy_reset = score(output / "policy")
    same = {key: value == policy_reset[key] for key, value in demo_reset.items()}
    result = {"checkpoint": str(checkpoint), "identical_reset": same, "demo": demo, "policy": policy}
    path = output / "comparison.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not all(same.values()):
        raise RuntimeError(f"Initial conditions differ between runs; see {path}")
    return path
