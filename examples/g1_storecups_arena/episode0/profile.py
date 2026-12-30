# SPDX-License-Identifier: Apache-2.0
"""Fixed StoreCups scene used for the paired demonstration and policy replay."""

import copy
import json
import math
from pathlib import Path
from typing import Any

from . import adapter, calibrated_props, controls, materials
from .adapter import transform_rgb

__all__ = ["load_layout", "build_props", "configure", "transform_rgb"]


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
