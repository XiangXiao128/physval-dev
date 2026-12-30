# SPDX-License-Identifier: Apache-2.0
"""StoreCups policy coordinates and two-cup evaluation geometry (metres, XYZW)."""

from __future__ import annotations

import numpy as np

PROMPT = "Place the paper cups on the table into the cup rack one by one."
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = tuple(
    name
    for side in ("left", "right")
    for name in [*(f"{side}_{axis}_joint" for axis in ARM), *(f"{side}_hand_Joint{i}_1" for i in (1, 2))]
)
START = np.array(
    [
        -0.7653,
        0.7724,
        0.1039,
        0.2032,
        -0.3239,
        0.2692,
        -0.9770,
        4.4853,
        -0.6818,
        -0.4808,
        0.0835,
        0.1285,
        0.1203,
        0.5543,
        0.6132,
        1.2856,
    ],
    dtype=np.float32,
)
# Episode 0 measured lower body, held at reset throughout each fixed-base rollout.
BODY_START = dict(
    zip(
        [
            f"{side}_{axis}_joint"
            for side in ("left", "right")
            for axis in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
        [
            -0.4357,
            -0.0128,
            -0.1352,
            0.6451,
            -0.1984,
            -0.0312,
            -0.4682,
            -0.0411,
            0.0008,
            0.5929,
            -0.1036,
            0.0056,
            0.0285,
            -0.0013,
            0.1343,
        ],
        strict=True,
    )
)
TABLE_Z = 0.82
CUP_HEIGHT = 0.085
RACK_FLOOR = 0.008
SETTLE_STEPS = 15


def to_robot(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (16,) or not np.isfinite(action).all():
        raise ValueError("Expected 16 finite absolute joint targets")
    fingers = 0.024 - 0.044 * np.clip(action[[7, 15]], 0, 5.5) / 5.5
    return np.concatenate((action[:7], fingers[[0, 0]], action[8:15], fingers[[1, 1]]))


def to_policy(joints: np.ndarray) -> np.ndarray:
    joints = np.asarray(joints, dtype=np.float32)
    if joints.shape != (18,) or not np.isfinite(joints).all():
        raise ValueError("Expected 18 measured joints in JOINTS order")
    gaps = np.array([joints[7:9].mean(), joints[16:18].mean()])
    grips = np.clip((0.024 - gaps) * (5.5 / 0.044), 0, 5.5)
    return np.concatenate((joints[:7], grips[:1], joints[9:16], grips[1:]))


def layout(seed: int) -> np.ndarray:
    # Approximate episode-0 landmarks back-projected onto the tabletop from the head image.
    xy = np.array([[0.296, 0.208], [0.384, 0.159], [0.416, -0.075]])
    rng = np.random.default_rng(seed)
    xy[:2] += rng.uniform(-0.018, 0.018, 2) + rng.uniform(-0.004, 0.004, (2, 2))
    xy[2] += rng.uniform(-0.022, 0.022, 2)
    return xy


def stable_stack(poses: np.ndarray, velocities: np.ndarray, fingertips: np.ndarray) -> bool:
    """Rows are cup A, cup B, movable rack; origins are at each object's bottom."""
    if not all(np.isfinite(a).all() for a in (poses, velocities, fingertips)):
        return False
    cups, rack = poses[:2], poses[2]
    heights = np.sort(cups[:, 2] - rack[2])
    upright = 1 - 2 * (poses[:, 3:5] ** 2).sum(axis=1)
    cup_centres = cups[:, :3].copy()
    cup_centres[:, 2] += CUP_HEIGHT / 2
    distances = np.linalg.norm(fingertips[:, None, :] - cup_centres[None, :, :], axis=2)
    return bool(
        np.all(upright > 0.97)
        and abs(rack[2] - TABLE_Z) < 0.006
        and np.all(np.linalg.norm(cups[:, :2] - rack[:2], axis=1) < 0.017)
        and np.linalg.norm(cups[0, :2] - cups[1, :2]) < 0.009
        and abs(heights[0] - RACK_FLOOR) < 0.006
        and 0.006 < heights[1] - heights[0] < 0.035
        and np.all(np.linalg.norm(velocities[:, :3], axis=1) < 0.023)
        and np.all(np.linalg.norm(velocities[:, 3:], axis=1) < 0.22)
        and distances.min() > 0.077
    )
