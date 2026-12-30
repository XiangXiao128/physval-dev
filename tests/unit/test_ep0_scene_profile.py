# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from examples.g1_storecups_arena.episode0 import adapter, profile
from examples.g1_storecups_arena.task import CAMERAS


def test_scene_settings() -> None:
    layout = profile.load_layout()
    robot = SimpleNamespace(actuators={name: SimpleNamespace() for name in ("hands", "body", "arms")})
    robot.actuators["hands"].stiffness = 800
    robot.actuators["hands"].damping = 3
    scene = SimpleNamespace(robot=robot)
    for name in ("cup_a", "rack", "table"):
        setattr(scene, name, SimpleNamespace(init_state=SimpleNamespace(), spawn=SimpleNamespace()))
    for name in CAMERAS:
        mount = adapter.settings()[name]["parent"]
        camera = SimpleNamespace(prim_path=f"/Robot/{mount}/{name}", offset=SimpleNamespace(), spawn=SimpleNamespace())
        setattr(scene, name, camera)
    cfg = SimpleNamespace(scene=scene)
    assert profile.configure(cfg) is cfg
    np.testing.assert_allclose(scene.cup_c.init_state.pos, [*layout["cup_c_xy"], layout["table_z"] + 0.001])
    assert scene.cup_c is not scene.cup_a
    np.testing.assert_allclose(scene.table.spawn.size[:2], layout["table_size_xy"])
    np.testing.assert_allclose(layout["xy"][2], [0.5682482877506846, -0.0962179127131752])
    assert robot.actuators["hands"].stiffness == 9600
    assert robot.actuators["hands"].damping == pytest.approx(3 * np.sqrt(12))
    assert robot.actuators["arms"].stiffness[".*_shoulder_pitch_joint"] == 130
    assert all(getattr(scene, name).update_latest_camera_pose for name in CAMERAS)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("base_0_rgb", [197, 105, 96]), ("left_wrist_0_rgb", [207, 130, 189]), ("right_wrist_0_rgb", [209, 127, 164])],
)
def test_calibrated_camera_remap(name: str, expected: list[int]) -> None:
    y, x = np.indices((480, 640))
    frame = np.stack([x % 251, y % 233, (x * 7 + y * 11) % 247], axis=-1).astype(np.uint8)
    image = profile.transform_rgb(name, frame)
    assert image.dtype == frame.dtype and image.shape == frame.shape
    np.testing.assert_array_equal(image[100, 500], expected)
    with pytest.raises(ValueError):
        profile.transform_rgb(name, frame[:240])


def test_generated_rack_contacts(tmp_path: Path) -> None:
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdPhysics, UsdShade

    cup_path, rack_path = profile.build_props(tmp_path)
    cup_stage = Usd.Stage.Open(str(cup_path))
    assert sum(prim.GetName().startswith("Wall_") for prim in cup_stage.GetDefaultPrim().GetChildren()) == 24
    rack_stage = Usd.Stage.Open(str(rack_path))
    root = rack_stage.GetDefaultPrim()
    assert UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(0.16708618024324295, abs=1e-7)
    wires = [prim for prim in root.GetChildren() if prim.GetName().startswith("Wire_")]
    assert len(wires) == 48
    for shape in [root.GetChild("Foot"), *wires]:
        is_wire = shape.GetName().startswith("Wire_")
        material, _ = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial("physics")
        friction = UsdPhysics.MaterialAPI(material.GetPrim())
        assert friction.GetStaticFrictionAttr().Get() == pytest.approx(1.2 if is_wire else 0.16)
        assert friction.GetDynamicFrictionAttr().Get() == pytest.approx(1.0 if is_wire else 0.12)
        if is_wire:
            assert shape.GetAttribute("physxCollision:torsionalPatchRadius").Get() == pytest.approx(0.002)
