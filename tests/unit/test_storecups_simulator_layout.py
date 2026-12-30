# SPDX-License-Identifier: Apache-2.0
"""Check manifest selection and all four reset readbacks without a simulator."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.g1_storecups_arena import evaluate
from examples.g1_storecups_arena.episode0 import layouts


class _Readback(np.ndarray):
    def cpu(self) -> "_Readback":
        return self

    def numpy(self) -> np.ndarray:
        return np.asarray(self)


def test_cli_loads_manifest_without_replacing_manifest_seed_or_count(tmp_path: Path) -> None:
    expected = layouts.make_plan({"mode": "fixed"}, 7, 2)
    file = tmp_path / "layouts.json"
    file.write_text(json.dumps(expected))
    assert evaluate.load_plan(file, None, None) == expected
    assert evaluate.load_plan(file, 7, 2) == expected
    with pytest.raises(ValueError, match="seed"):
        evaluate.load_plan(file, 8, None)
    with pytest.raises(ValueError, match="number of episodes"):
        evaluate.load_plan(file, None, 1)
    assert evaluate.load_plan(None, None, 2) == layouts.make_plan(layouts.DEFAULT_LAYOUT, 42, 2)


def test_results_use_actual_four_object_rows_and_reject_wrong_third_cup_reset() -> None:
    expected = layouts.make_plan(layouts.DEFAULT_LAYOUT, 0, 1)["episodes"][0]["start_xy"]
    xyz = np.asarray(expected, dtype=np.float32)
    scene = {}
    for name, point in zip(layouts.OBJECTS, xyz, strict=True):
        pose = np.array([[*point, 0.8, 0, 0, 0, 1]], dtype=np.float32).view(_Readback)
        scene[name] = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose)))
    pose_c = scene["cup_c"].data.root_link_pose_w.torch
    pose_c[0, 0] += 3e-7
    actual = evaluate.measured_start_xy(scene, expected)
    assert actual[2][0] == float(pose_c[0, 0]) and actual[2] != expected[2]
    pose_c[0, 0] += 0.003
    with pytest.raises(RuntimeError, match="Reset positions"):
        evaluate.measured_start_xy(scene, expected)


def test_legacy_three_row_layout_adds_only_c_and_four_rows_preserve_c() -> None:
    from examples.g1_storecups_arena import environment
    from examples.g1_storecups_arena.episode0 import profile

    frozen = profile.load_layout()
    a, b, rack = frozen["xy"]
    assert environment._four_object_xy([a, b, rack], frozen["cup_c_xy"]) == [a, b, frozen["cup_c_xy"], rack]
    other = [a, b, [0.37, -0.27], rack]
    assert environment._four_object_xy(other, frozen["cup_c_xy"]) == other
    with pytest.raises(ValueError, match="finite XY"):
        environment._four_object_xy([a, b], frozen["cup_c_xy"])


def test_custom_scene_callback_runs_once_and_uses_selected_cup_and_table_height() -> None:
    from examples.g1_storecups_arena import environment

    def prop() -> SimpleNamespace:
        return SimpleNamespace(prim_path="/cup", init_state=SimpleNamespace(pos=(0, 0, 0)), spawn=SimpleNamespace())

    table = SimpleNamespace(init_state=SimpleNamespace(pos=(0.6, 0, 0.8)), spawn=SimpleNamespace(size=(1, 1, 0.04)))
    cfg = SimpleNamespace(scene=SimpleNamespace(cup_a=prop(), cup_b=prop(), rack=prop(), table=table))
    calls = []

    def configure(scene: SimpleNamespace) -> SimpleNamespace:
        calls.append(scene)
        return scene

    result = environment._finish_scene(cfg, configure, [0.47, -0.17], 0.85, True, True)
    assert calls == [cfg] and result is cfg
    assert cfg.scene.cup_c.prim_path == "{ENV_REGEX_NS}/cup_c"
    assert cfg.scene.cup_c.init_state.pos == pytest.approx((0.47, -0.17, 0.851))
    assert cfg.scene.table.init_state.pos == pytest.approx((0.6, 0, 0.83))
    assert cfg.scene.cup_a.init_state.pos == (0, 0, 0)


def test_settling_counts_adjacent_control_intervals_and_copies_poses(monkeypatch: pytest.MonkeyPatch) -> None:
    from examples.g1_storecups_arena import environment

    dt = 0.04
    tips = np.zeros((4, 3))

    def stationary(poses: np.ndarray, previous: np.ndarray | None, observed_tips: np.ndarray, **kwargs: float) -> bool:
        assert observed_tips is tips and kwargs == {"dt": dt}
        return previous is not None and np.array_equal(poses, previous)

    monkeypatch.setattr(environment.task, "three_cup_stack", stationary)
    history = environment._StackHistory()
    frame = np.zeros((4, 7))
    assert not history.observe(frame, tips, dt)
    for _ in range(environment.SETTLE_STEPS - 1):
        assert not history.observe(frame, tips, dt)
    frame[3, 0] += 0.1
    assert not history.observe(frame, tips, dt)
    for _ in range(environment.SETTLE_STEPS - 1):
        assert not history.observe(frame, tips, dt)
    assert history.observe(frame, tips, dt)
    new_episode = environment._StackHistory()
    assert not new_episode.observe(frame, tips, dt)
    assert new_episode.count == 0
