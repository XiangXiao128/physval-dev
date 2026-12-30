# SPDX-License-Identifier: Apache-2.0
"""Exercise optional frame recording through the ordinary multi-action rollout loop."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from examples.g1_storecups_arena import evaluate


@pytest.mark.parametrize("record", [True, False])
def test_frames_follow_control_steps_across_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: bool
) -> None:
    step = 0
    reads = []
    robot = SimpleNamespace(find_joints=lambda *args, **kwargs: ([], evaluate.JOINTS))
    base = SimpleNamespace(scene={"robot": robot}, device="cpu")

    def advance(_target: object) -> tuple:
        nonlocal step
        step += 1
        return None, None, np.bool_(False), np.bool_(step == 7), None

    def cameras(_scene: object, transform: object) -> dict[str, np.ndarray]:
        assert transform is evaluate.profile.transform_rgb
        reads.append(step)
        return {cam: np.full((480, 640, 3), 32 * i + step, np.uint8) for i, cam in enumerate(evaluate.CAMERAS)}

    env = SimpleNamespace(unwrapped=base, step=advance)
    client = SimpleNamespace(infer=lambda obs: {"actions": np.zeros((3, 16))})
    websocket = SimpleNamespace(WebsocketClientPolicy=lambda **kwargs: client)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", websocket)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(as_tensor=lambda target, device: target))
    monkeypatch.setattr(evaluate, "reset_and_refresh", lambda *args: None)
    monkeypatch.setattr(evaluate, "measured_start_xy", lambda scene, expected: expected)
    monkeypatch.setattr(evaluate, "camera_images", cameras)
    monkeypatch.setattr(evaluate, "observation", lambda env, ids, rgb_images: {"image": rgb_images})
    args = argparse.Namespace(
        output=tmp_path, smoke=False, host="localhost", port=12345, replan=3, record_frames=record
    )
    evaluate.rollout(args, env, {"episodes": [{"seed": 42, "start_xy": []}]})

    frames = sorted((tmp_path / "frames").glob("*.jpg"))
    if not record:
        assert reads == [0, 3, 6]
        assert not (tmp_path / "frames").exists()
        return
    assert reads == [0, 2, 3, 4, 6]
    assert [p.name for p in frames] == ["0000.jpg", "0002.jpg", "0004.jpg", "0006.jpg"]
    for file in frames:
        with Image.open(file) as panel:
            assert panel.size == (640, 720)
            for camera, point in enumerate(((320, 240), (160, 600), (480, 600))):
                assert panel.getpixel(point) == (32 * camera + int(file.stem),) * 3
