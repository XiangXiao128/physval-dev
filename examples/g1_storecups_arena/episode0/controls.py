# SPDX-License-Identifier: Apache-2.0
"""Body and arm servo parameters identified before the first prop contact."""

from typing import Any


def configure(cfg: Any, controller_name: str = "identified_pd") -> None:
    if controller_name != "identified_pd":
        raise ValueError(f"Unknown episode 0 controller {controller_name!r}")
    body = cfg.scene.robot.actuators["body"]
    body.stiffness = {".*_(hip|ankle)_.*_joint": 300, ".*_knee_joint": 300, "waist_.*_joint": 10000}
    body.damping = {".*_(hip|ankle)_.*_joint": 12, ".*_knee_joint": 12, "waist_.*_joint": 70}
    arms = cfg.scene.robot.actuators["arms"]
    arms.stiffness = {
        ".*_shoulder_pitch_joint": 130,
        ".*_shoulder_roll_joint": 300,
        ".*_shoulder_yaw_joint": 70,
        ".*_elbow_joint": 145,
        ".*_wrist_.*": 40,
    }
    reference = {"shoulder": 25, "elbow": 50, "wrist": 40}
    arms.damping = {
        expr: 2 * (stiffness / next(value for joint, value in reference.items() if joint in expr)) ** 0.5
        for expr, stiffness in arms.stiffness.items()
    }
