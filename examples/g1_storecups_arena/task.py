# SPDX-License-Identifier: Apache-2.0
"""StoreCups policy coordinates and stack success predicates (metres, XYZW)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

PROMPT = "Place the paper cups on the table into the cup rack one by one."
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = tuple(
    name
    for side in ("left", "right")
    for name in [*(f"{side}_{axis}_joint" for axis in ARM), *(f"{side}_hand_Joint{i}_1" for i in (1, 2))]
)
# Measured episode-0 reset in policy coordinates and BODY_START order.
START_STATE = (
    -0.7652886509895325,
    0.7723953127861023,
    0.10389124602079391,
    0.20319253206253052,
    -0.32393360137939453,
    0.2692256271839142,
    -0.9770259261131287,
    4.485321521759033,
    -0.6818305253982544,
    -0.4807591736316681,
    0.08347012847661972,
    0.1285068541765213,
    0.1203455924987793,
    0.5542704463005066,
    0.6132327914237976,
    1.2855526208877563,
)
START_LOWER = (
    -0.43567609786987305,
    -0.012774650938808918,
    -0.13520458340644836,
    0.6451156139373779,
    -0.19843974709510803,
    -0.03123295307159424,
    -0.4681692123413086,
    -0.04111068323254585,
    0.0007633380591869354,
    0.5929262042045593,
    -0.10361363738775253,
    0.005562756210565567,
    0.028511345386505127,
    -0.0013146578567102551,
    0.1342664211988449,
)

# Historical two-cup diagnostics used joint targets rounded to four decimals.
START = np.round(START_STATE, decimals=4).astype(np.float32)
BODY_START = dict(
    zip(
        [
            f"{side}_{axis}_joint"
            for side in ("left", "right")
            for axis in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
        (round(value, 4) for value in START_LOWER),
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


@lru_cache
def _calibrated_table_height() -> float:
    from examples.g1_storecups_arena.episode0.profile import load_layout

    return load_layout()["table_z"]


def three_cup_stack(
    poses: np.ndarray, previous_poses: np.ndarray | None, fingertips: np.ndarray, dt: float = 1 / 30
) -> bool:
    """One settled frame in the calibrated scene; the caller counts SETTLE_STEPS consecutive frames.

    Rows are cup A, B, C and rack. Each pose is a bottom origin and a world XYZW orientation.
    Velocity is measured over the previous control interval in seconds. The first frame has no velocity estimate.
    All three cups must telescope into their neighbour and the bottom cup must rest on the disk.
    """
    from examples.g1_storecups_arena.episode0.calibrated_props import CUP_BOTTOM_RADIUS, CUP_RIM_RADIUS
    from examples.g1_storecups_arena.episode0.calibrated_props import CUP_HEIGHT as calibrated_height
    from examples.g1_storecups_arena.episode0.layouts import rack_on_table

    if previous_poses is None or not np.isfinite(dt) or dt <= 0:
        return False
    poses = np.asarray(poses, dtype=float)
    previous_poses = np.asarray(previous_poses, dtype=float)
    fingertips = np.asarray(fingertips)
    if poses.shape != (4, 7) or previous_poses.shape != poses.shape or fingertips.shape != (4, 3):
        return False
    if not all(np.isfinite(a).all() for a in (poses, previous_poses, fingertips)):
        return False
    if np.any(np.linalg.norm(poses[:, :3] - previous_poses[:, :3], axis=1) >= 0.023 * dt):
        return False
    quats, previous_quats = poses[:, 3:], previous_poses[:, 3:]
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    previous_norms = np.linalg.norm(previous_quats, axis=1, keepdims=True)
    if not np.allclose(norms, 1, atol=0.001) or not np.allclose(previous_norms, 1, atol=0.001):
        return False
    quats, previous_quats = quats / norms, previous_quats / previous_norms
    # q and -q encode the same orientation; the absolute dot gives the shortest rotation angle.
    cos_half_angle = np.abs(np.sum(quats * previous_quats, axis=1))
    angular_travel = 2 * np.arccos(np.clip(cos_half_angle, 0, 1))
    if np.any(angular_travel >= 0.22 * dt):
        return False
    qx, qy, qz, qw = quats.T
    axes = np.column_stack((2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx**2 + qy**2)))
    if np.any(axes[:, 2] < 0.97):
        return False
    rack = poses[-1, :3]
    if abs(rack[2] - _calibrated_table_height()) >= 0.006 or not rack_on_table(rack[:2]):
        return False
    order = np.argsort(poses[:3, 2])
    cups = poses[order, :3]
    bottom = cups[0]
    cup_axes = axes[order]
    if abs(bottom[2] - rack[2] - RACK_FLOOR) >= 0.006 or np.any(
        np.linalg.norm(cups[:, :2] - rack[:2], axis=1) >= 0.017
    ):
        return False
    for lower, higher, lower_axis, higher_axis in zip(cups[:-1], cups[1:], cup_axes[:-1], cup_axes[1:], strict=True):
        displacement = higher - lower
        rise = displacement @ lower_axis
        if not 0.006 < rise < 0.035:
            return False
        # Compare the upper cup's bottom and its axis at the lower rim, allowing 2 mm for contact geometry.
        clearance = rise * (CUP_RIM_RADIUS - CUP_BOTTOM_RADIUS) / calibrated_height + 0.002
        lateral_at_bottom = displacement - rise * lower_axis
        axis_dot = higher_axis @ lower_axis
        lateral_at_rim = lateral_at_bottom + (calibrated_height - rise) * (higher_axis / axis_dot - lower_axis)
        if max(np.linalg.norm(lateral_at_bottom), np.linalg.norm(lateral_at_rim)) >= clearance:
            return False
    centres = cups + cup_axes * calibrated_height / 2
    distances = np.linalg.norm(fingertips[:, None, :] - centres[None, :, :], axis=2)
    return bool(distances.min() > 0.077)
