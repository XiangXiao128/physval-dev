# SPDX-License-Identifier: Apache-2.0
"""Attach the measured cameras and map a pinhole render to the recorded raw RGB pixels."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

WIDTH, HEIGHT = 640, 480


@lru_cache
def settings() -> dict[str, dict]:
    return json.loads(Path(__file__).with_name("calibration.json").read_text())


def canvas_focal(cam: dict) -> float:
    return 0.80 * min(cam["K"][0][0], cam["K"][1][1])


def configure_cameras(cfg: Any) -> None:
    for name, cam in settings().items():
        sensor = getattr(cfg.scene, name)
        if not sensor.prim_path.endswith(f"/{cam['parent']}/{name}"):
            raise ValueError(f"Unexpected camera mount for {name}: {sensor.prim_path}")
        sensor.update_latest_camera_pose = True
        sensor.offset.pos = tuple(cam["pos"])
        sensor.offset.rot = tuple(cam["rot_xyzw"])
        sensor.offset.convention = "ros"
        sensor.spawn.horizontal_aperture = 20.0
        sensor.spawn.vertical_aperture = 15.0
        sensor.spawn.focal_length = canvas_focal(cam) * 20 / WIDTH


def brown(x: np.ndarray, y: np.ndarray, distortion: list[float]) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3 = distortion
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + k3 * r2))
    return x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


@lru_cache
def mapping(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cam = settings()[name]
    k = np.asarray(cam["K"])
    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    xd, yd = (u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]
    if cam["dist_model"] == "inverse_brown":
        x, y = brown(xd, yd, cam["D"])
    else:
        x, y = xd.copy(), yd.copy()
        for _ in range(18):
            a, b = brown(x, y, cam["D"])
            x += xd - a
            y += yd - b
    f = canvas_focal(cam)
    um, vm = x * f + WIDTH / 2, y * f + HEIGHT / 2
    if not (np.isfinite(um).all() and np.isfinite(vm).all()):
        raise ValueError(f"Non-finite pixel map for {name}")
    a, b = np.clip(um, 0, WIDTH - 1), np.clip(vm, 0, HEIGHT - 1)
    i, j = np.floor(a).astype(int), np.floor(b).astype(int)
    return i, j, (a - i)[:, :, None].astype(np.float32), (b - j)[:, :, None].astype(np.float32)


def transform_rgb(name: str, rgb: np.ndarray) -> np.ndarray:
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB at 640x480")
    i, j, dx, dy = mapping(name)
    ii, jj = np.minimum(i + 1, WIDTH - 1), np.minimum(j + 1, HEIGHT - 1)
    top = rgb[j, i] * (1 - dx) + rgb[j, ii] * dx
    bottom = rgb[jj, i] * (1 - dx) + rgb[jj, ii] * dx
    return np.clip(np.rint(top * (1 - dy) + bottom * dy), 0, 255).astype(np.uint8)
