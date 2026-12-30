# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
spec = importlib.util.spec_from_file_location(
    "storecups_task", Path(__file__).resolve().parents[2] / "examples/g1_storecups_arena/task.py"
)
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


def test_joint_order_and_gripper_units() -> None:
    assert task.JOINTS[4:9] == (
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "left_hand_Joint1_1",
        "left_hand_Joint2_1",
    )
    command = task.START.copy()
    command[[7, 15]] = [0, 5.5]
    targets = task.to_robot(command)
    np.testing.assert_allclose(targets[[7, 8, 16, 17]], [0.024, 0.024, -0.020, -0.020], atol=1e-6)
    np.testing.assert_allclose(task.to_policy(targets), command, atol=1e-6)
    np.testing.assert_allclose(task.to_policy(task.to_robot(task.START)), task.START, atol=1e-6)


def test_layout_seeds_and_clearance() -> None:
    np.testing.assert_array_equal(task.layout(10), task.layout(10))
    assert not np.array_equal(task.layout(10), task.layout(11))
    for seed in range(48):
        a, b, rack = task.layout(seed)
        assert np.linalg.norm(a - b) > 0.08
        assert min(np.linalg.norm(a - rack), np.linalg.norm(b - rack)) > 0.14


def test_only_released_upright_nested_cups_count() -> None:
    poses = np.tile([0.0, 0.0, task.TABLE_Z, 0.0, 0.0, 0.0, 1.0], (3, 1))
    poses[:2, 2] += [task.RACK_FLOOR, task.RACK_FLOOR + 0.014]
    velocity = np.zeros((3, 6))
    tips = np.ones((4, 3))
    assert task.stable_stack(poses, velocity, tips)
    assert task.stable_stack(poses[[1, 0, 2]], velocity, tips)
    tips[0] = poses[1, :3]
    assert not task.stable_stack(poses, velocity, tips)
    tips[0] = 1
    for row, column, delta in [(1, 0, 0.1), (1, 2, 0.08), (0, 3, 0.5), (2, 2, -0.1)]:
        invalid = poses.copy()
        invalid[row, column] += delta
        assert not task.stable_stack(invalid, velocity, tips)
    velocity[1, 2] = 0.05
    assert not task.stable_stack(poses, velocity, tips)


@pytest.mark.parametrize(
    "calibrated, height, bottom_radius, wire_segments",
    [(False, 0.085, 0.025, 20), (True, 0.072824880, 0.033718520, 48)],
)
def test_generated_prop_geometry(
    tmp_path: Path, calibrated: bool, height: float, bottom_radius: float, wire_segments: int
) -> None:
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom

    from examples.g1_storecups_arena import props
    from examples.g1_storecups_arena.episode0 import calibrated_props

    build = calibrated_props.build_props if calibrated else props.build_props
    cup_path, rack_path = build(tmp_path)
    cup = Usd.Stage.Open(str(cup_path))
    assert UsdGeom.Cylinder(cup.GetPrimAtPath("/Prop/Bottom")).GetRadiusAttr().Get() == pytest.approx(bottom_radius)
    wall = UsdGeom.Mesh(cup.GetPrimAtPath("/Prop/Wall_0"))
    assert max(point[2] for point in wall.GetPointsAttr().Get()) == pytest.approx(height)
    rack = Usd.Stage.Open(str(rack_path))
    assert sum(p.GetName().startswith("Wire_") for p in rack.GetDefaultPrim().GetChildren()) == wire_segments
