# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import itertools

import numpy as np
import pytest

from examples.g1_storecups_arena import task
from examples.g1_storecups_arena.episode0 import layouts, profile


def test_fixed_and_random_reproduce_independently() -> None:
    anchor = profile.load_layout()
    a, b, rack = anchor["xy"]
    centre = np.array([a, b, anchor["cup_c_xy"], rack])
    fixed = layouts.make_plan({"mode": "fixed"}, 17, 4)
    assert fixed["object_order"] == ["cup_a", "cup_b", "cup_c", "rack"]
    for row in fixed["episodes"]:
        np.testing.assert_array_equal(row["start_xy"], centre)
    for plan in [fixed, layouts.make_plan(layouts.DEFAULT_LAYOUT, 17, 4)]:
        layouts.validate_plan(plan)
        for i, row in enumerate(plan["episodes"]):
            assert row["seed"] == 17 + i
            assert layouts.make_plan(plan["layout"], 17 + i, 1)["episodes"][0] == row
    cfg = {"mode": "random", "cup_xy_range_m": [0, 0.012], "rack_xy_range_m": [0.009, 0]}
    for row in layouts.make_plan(cfg, 0, 48)["episodes"]:
        offset = np.asarray(row["start_xy"]) - centre
        np.testing.assert_array_equal(offset[:3, 0], 0)
        assert 0 < abs(offset[3, 0]) <= 0.009 and offset[3, 1] == 0
        assert np.max(abs(offset[:3, 1])) <= 0.012 and len(set(offset[:3, 1])) == 3


def test_large_ranges_only_emit_feasible_layouts_and_edits_are_rejected() -> None:
    cfg = {"mode": "random", "cup_xy_range_m": [0.28, 0.18], "rack_xy_range_m": [0.23, 0.25]}
    plan = layouts.make_plan(cfg, 12, 100)
    geom = profile.load_layout()
    theta = np.deg2rad(geom["table_yaw_deg"])
    orientation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    radii = [layouts.CUP_RIM_RADIUS] * 3 + [layouts.RACK_BASE_RADIUS]
    for row in plan["episodes"]:
        pts = np.asarray(row["start_xy"])
        local = (pts - geom["table_xy"]) @ orientation
        assert np.all(np.abs(local) + np.array(radii)[:, None] <= np.array(geom["table_size_xy"]) / 2)
        for i, j in itertools.combinations(range(4), 2):
            assert np.linalg.norm(pts[i] - pts[j]) > radii[i] + radii[j]
    changed = deepcopy(plan)
    changed["episodes"][2]["start_xy"][0][0] += 0.001
    with pytest.raises(ValueError, match="does not match"):
        layouts.validate_plan(changed)


@pytest.mark.parametrize("value", [[-1, 0], [0, float("nan")], [0, float("inf")], [1000, 1], [1], [True, 0], "0"])
def test_invalid_ranges(value: object) -> None:
    with pytest.raises(ValueError):
        layouts.make_plan({"mode": "random", "cup_xy_range_m": value}, 0, 2)


def test_three_cups_must_be_nested_released_upright_and_at_rest_on_table() -> None:
    scene = profile.load_layout()
    poses = np.tile([0.48, -0.02, scene["table_z"], 0, 0, 0, 1], (4, 1))
    poses[:3, 2] += task.RACK_FLOOR + np.array([0, 0.017, 0.034])
    tips = np.ones((4, 3))
    for order in itertools.permutations(range(3)):
        sorted_poses = poses[[*order, 3]]
        assert task.three_cup_stack(sorted_poses, sorted_poses, tips)
    for row, dim, delta in [(1, 2, -0.017), (2, 0, 0.008), (0, 0, 0.09), (3, 2, -0.02), (2, 3, 0.4)]:
        invalid = poses.copy()
        invalid[row, dim] += delta
        assert not task.three_cup_stack(invalid, invalid, tips)
    off_table = poses.copy()
    off_table[:, 0] += 1
    assert not task.three_cup_stack(off_table, off_table, tips)
    tips[0] = poses[2, :3] + [0.042, 0, 0.066]
    assert not task.three_cup_stack(poses, poses, tips)
    assert not task.three_cup_stack(poses[:3], poses[:3], tips)


def test_control_frame_motion_handles_translation_rotation_and_quaternion_sign() -> None:
    poses = np.tile([0.48, -0.02, profile.load_layout()["table_z"], 0, 0, 0, 1], (4, 1))
    poses[:3, 2] += task.RACK_FLOOR + np.array([0, 0.017, 0.034])
    tips = np.ones((4, 3))
    assert not task.three_cup_stack(poses, None, tips)
    assert not task.three_cup_stack(poses, poses, tips, dt=0)
    prior = poses.copy()
    prior[:2, 3:] *= -1
    assert task.three_cup_stack(poses, prior, tips)
    prior[0, 0] += 0.0008
    assert not task.three_cup_stack(poses, prior, tips)
    assert task.three_cup_stack(poses, prior, tips, dt=0.04)
    prior = poses.copy()
    for angle, stationary in [(0.007, True), (0.008, False)]:
        prior[3, 5:] = -np.array([np.sin(angle / 2), np.cos(angle / 2)])
        assert task.three_cup_stack(poses, prior, tips) is stationary
