# SPDX-License-Identifier: Apache-2.0
"""Fixed StoreCups scene used for the paired demonstration and policy replay."""

import copy
import json
import math
from pathlib import Path
from typing import Any

from ..task import START_LOWER, START_STATE
from . import adapter, calibrated_props, controls, materials
from .adapter import transform_rgb

__all__ = ["START_STATE", "START_LOWER", "load_layout", "build_props", "configure", "transform_rgb"]


def load_layout() -> dict:
    return json.loads(Path(__file__).with_name("layout.json").read_text())


def _settings() -> dict:
    return json.loads(Path(__file__).with_name("scene.json").read_text())


def build_props(directory: Path) -> tuple[Path, Path]:
    cup, rack = calibrated_props.build_props(directory)
    scene = _settings()
    materials.apply(rack, scene["material"], scene["mass"], scene["patch_mm"])
    return cup, rack


def _yaw_xyzw(degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2
    return (0.0, 0.0, math.sin(half), math.cos(half))


def configure(cfg: Any) -> Any:
    """Apply once to the freshly built pinned Arena configuration before spawning."""
    layout = load_layout()
    scene = _settings()
    adapter.configure_cameras(cfg)
    for camera in adapter.settings():
        getattr(cfg.scene, camera).update_latest_camera_pose = True
    controls.configure(cfg, scene["controller"])
    hand = cfg.scene.robot.actuators["hands"]
    hand.stiffness *= scene["hand_gain"]
    hand.damping *= math.sqrt(scene["hand_gain"])
    table = cfg.scene.table
    table.init_state.pos = (*layout["table_xy"], layout["table_z"] - 0.0225)
    table.init_state.rot = _yaw_xyzw(layout["table_yaw_deg"])
    table.spawn.size = (*layout["table_size_xy"], 0.045)
    cfg.scene.rack.init_state.rot = _yaw_xyzw(layout["rack_yaw_deg"])
    cfg.scene.cup_c = copy.deepcopy(cfg.scene.cup_a)
    cfg.scene.cup_c.prim_path = "{ENV_REGEX_NS}/cup_c"
    cfg.scene.cup_c.init_state.pos = (*layout["cup_c_xy"], layout["table_z"] + 0.001)
    return cfg
