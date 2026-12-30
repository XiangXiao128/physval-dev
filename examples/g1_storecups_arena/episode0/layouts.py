# SPDX-License-Identifier: Apache-2.0
"""Build and validate paired, seed-reproducible initial layouts in metres."""

from copy import deepcopy
from functools import lru_cache
from itertools import combinations
from numbers import Real

import numpy as np

from . import calibrated_props, profile
from .calibrated_props import CUP_RIM_RADIUS, RACK_BASE_RADIUS

SCENE = "episode0_three_cups_v1"
OBJECTS = ("cup_a", "cup_b", "cup_c", "rack")
DEFAULT_LAYOUT = {"mode": "random", "cup_xy_range_m": [0.02, 0.02], "rack_xy_range_m": [0.02, 0.02]}


@lru_cache
def _geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g = profile.load_layout()
    a, b, rack = g["xy"]
    anchor = np.array([a, b, g["cup_c_xy"], rack])
    yaw = np.deg2rad(g["table_yaw_deg"])
    axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    # The curved wires can project beyond the wood disk. Enclose the entire upright rack.
    wires = np.concatenate(list(calibrated_props.WIRE_CENTERLINES.values()))
    rack_radius = max(RACK_BASE_RADIUS, np.linalg.norm(wires[:, :2], axis=1).max() + calibrated_props.WIRE_RADIUS)
    radii = np.array([CUP_RIM_RADIUS] * 3 + [rack_radius])
    return anchor, np.array(g["table_xy"]), np.array(g["table_size_xy"]) / 2, axes, radii


def rack_on_table(xy: np.ndarray) -> bool:
    """The supporting wood disk must fit on the measured tabletop."""
    _, center, half_size, axes, _ = _geometry()
    return bool(np.all(np.abs((xy - center) @ axes) + RACK_BASE_RADIUS <= half_size))


def _on_table_and_separate(xy: np.ndarray) -> bool:
    _, center, half_size, axes, radii = _geometry()
    local = (xy - center) @ axes
    return bool(
        np.all(np.abs(local) + radii[:, None] <= half_size)
        and all(np.linalg.norm(xy[i] - xy[j]) > radii[i] + radii[j] for i, j in combinations(range(len(OBJECTS)), 2))
    )


def _range(layout: dict, key: str) -> np.ndarray:
    value = layout.get(key, DEFAULT_LAYOUT[key])
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(n, Real) and not isinstance(n, bool) and np.isfinite(n) and n >= 0 for n in value)
    ):
        raise ValueError(f"layout.{key} must contain two finite nonnegative distances in metres")
    return np.array(value, dtype=float)


def make_plan(layout: dict, seed: int, episodes: int) -> dict:
    """Each episode samples its own seed; the plan preserves A, B, C, rack order throughout."""
    if (
        not isinstance(layout, dict)
        or layout.keys() - DEFAULT_LAYOUT.keys()
        or layout.get("mode") not in ("fixed", "random")
    ):
        raise ValueError("Expected layout.mode fixed or random with optional cup_xy_range_m and rack_xy_range_m")
    if type(seed) is not int or seed < 0 or type(episodes) is not int or episodes < 1:
        raise ValueError("Expected a nonnegative integer seed and a positive integer episode count")
    cup, rack = _range(layout, "cup_xy_range_m"), _range(layout, "rack_xy_range_m")
    bounds = np.stack((cup, cup, cup, rack))
    anchor, _, half_size, _, _ = _geometry()
    if not _on_table_and_separate(anchor):
        raise ValueError("The calibrated initial geometry is off-table or overlapping")
    if layout["mode"] == "random" and np.any(bounds > 2 * np.linalg.norm(half_size)):
        raise ValueError("Layout offsets exceed the table diagonal")
    rows = []
    for episode_seed in range(seed, seed + episodes):
        xy = anchor
        if layout["mode"] == "random":
            rng = np.random.default_rng(episode_seed)
            for _ in range(1024):
                xy = anchor + rng.uniform(-bounds, bounds)
                if _on_table_and_separate(xy):
                    break
            else:
                raise ValueError(f"No feasible four-object layout for seed {episode_seed} within 1024 draws")
        rows.append({"seed": episode_seed, "start_xy": xy.tolist()})
    return {"scene": SCENE, "object_order": list(OBJECTS), "layout": deepcopy(layout), "episodes": rows}


def validate_plan(plan: dict) -> None:
    """Reject malformed, edited or mislabelled manifests before either policy consumes them."""
    if not isinstance(plan, dict) or plan.get("scene") != SCENE or plan.get("object_order") != list(OBJECTS):
        raise ValueError("Unknown scene or object order in the layout plan")
    rows = plan.get("episodes")
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("The layout plan must contain episodes")
    expected = make_plan(plan.get("layout"), rows[0].get("seed"), len(rows))
    if plan != expected:
        raise ValueError("The layout plan does not match the configured seed, offsets or scene geometry")
