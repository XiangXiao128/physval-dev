# SPDX-License-Identifier: Apache-2.0
"""Replay the fixed episode-0 StoreCups scene with recorded actions or an OpenPI WebSocket policy."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from typing import Any

import numpy as np

from . import task
from .evaluate import camera_rgb, observation
from .fetch_robot import ROBOT

OBJECTS = ("cup_a", "cup_b", "cup_c", "rack")
REPLAN = 5


def load_inputs(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the host-prepared episode in original frame and policy joint order."""
    with np.load(path, allow_pickle=False) as data:
        states, actions, lower = (np.asarray(data[name]) for name in ("states", "actions", "lower"))
    if states.ndim != 2 or states.shape[1] != 16 or not len(states) or actions.shape != states.shape:
        raise ValueError("Expected non-empty per-frame states and actions with 16 columns")
    if lower.shape != (len(states), len(task.BODY_START)):
        raise ValueError("Expected per-frame lower body state in BODY_START order")
    if not all(np.isfinite(values).all() for values in (states, actions, lower)):
        raise ValueError("Episode contains non-finite values")
    return states, actions, lower


def policy_actions(policy: Any, env: Any, ids: list[int]) -> Iterator[np.ndarray]:
    from .episode0.profile import transform_rgb

    while True:
        obs = observation(env, ids, rgb_transform=transform_rgb)
        chunk = np.asarray(policy.infer(obs)["actions"])
        if chunk.ndim != 2 or chunk.shape[1] != 16 or len(chunk) < REPLAN or not np.isfinite(chunk).all():
            raise ValueError(
                f"Expected a finite policy chunk with at least {REPLAN} rows and 16 columns, got {chunk.shape}"
            )
        yield from chunk[:REPLAN]


def reset_and_refresh(env: Any, ids: list[int], state: np.ndarray, seed: int) -> None:
    import torch

    base = env.unwrapped
    scene = base.scene
    robot = scene["robot"]

    def physical_state() -> tuple:
        return (
            robot.data.joint_pos.torch[0, ids].clone(),
            *(scene[name].data.root_link_pose_w.torch[0].clone() for name in OBJECTS),
        )

    base.storecups_seed = seed
    env.reset(seed=seed)
    initial = physical_state()
    hold = torch.as_tensor(task.to_robot(state)[None], device=base.device)
    _, _, terminated, truncated, _ = env.step(hold)
    if terminated.item() or truncated.item():
        raise RuntimeError("Unexpected termination during camera warmup")
    env.reset(seed=seed)
    tick = base.sim.get_physics_step_count()
    scene.write_data_to_sim()
    base.sim.forward()
    for _ in range(4):
        base.sim.render()
        for name in task.CAMERAS:
            scene[name].update(0.0, force_recompute=True)
    if base.sim.get_physics_step_count() != tick or not all(
        torch.equal(a, b) for a, b in zip(initial, physical_state(), strict=True)
    ):
        raise RuntimeError("Camera warmup changed the reset state")


def rollout(args: argparse.Namespace, env: Any, states: np.ndarray, actions: np.ndarray) -> None:
    import torch
    from PIL import Image

    from .episode0.profile import transform_rgb

    base = env.unwrapped
    scene = base.scene
    robot = scene["robot"]
    ids, names = robot.find_joints(list(task.JOINTS), preserve_order=True)
    if tuple(names) != task.JOINTS:
        raise RuntimeError(f"Unexpected joint order {names}")
    commands = iter(actions)
    if args.mode == "policy":
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        commands = policy_actions(WebsocketClientPolicy(host=args.host, port=args.port), env, ids)
    reset_and_refresh(env, ids, states[0], args.seed)
    with (args.output / "trace.jsonl").open("x", buffering=1) as fp:

        def record(step: int, command: np.ndarray | None) -> None:
            state = task.to_policy(robot.data.joint_pos.torch[0, ids].cpu().numpy())
            poses = {name: scene[name].data.root_link_pose_w.torch[0].cpu().tolist() for name in OBJECTS}
            row = {
                "step": step,
                "time_s": step / 30,
                "command": None if command is None else command.tolist(),
                "state": state.tolist(),
                "object_poses_xyzw": poses,
            }
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            if step in (0, 75, 210):
                for name in task.CAMERAS:
                    Image.fromarray(camera_rgb(scene, name, transform_rgb)).save(args.output / f"{step:04d}-{name}.png")

        record(0, None)
        for step in range(1, args.steps + 1):
            command = next(commands)
            target = torch.as_tensor(task.to_robot(command)[None], device=base.device)
            _, _, terminated, truncated, _ = env.step(target)
            if terminated.item() or truncated.item():
                raise RuntimeError(f"Unexpected reset at step {step}")
            record(step, command)
    summary = {
        "mode": args.mode,
        "episodes": [{"episode": 0, "seed": args.seed, "steps": args.steps}],
        "control_steps": args.steps,
        "control_hz": 30,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Host-prepared episode-0 states/actions/lower NPZ")
    parser.add_argument("--mode", required=True, choices=("demo", "policy"))
    parser.add_argument("--robot", type=Path, default=Path("artifacts/storecups-arena/robot") / ROBOT)
    parser.add_argument("--steps", type=int, help="Control steps at 30 Hz (default: full demonstration)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    states, actions, lower = load_inputs(args.inputs)
    if args.steps is None:
        args.steps = len(actions)
    if not 0 < args.steps <= len(actions) or args.seed < 0 or not 0 < args.port < 65536:
        parser.error("steps must be in the episode range, seed nonnegative and port valid")
    if args.output.exists():
        raise FileExistsError(args.output)

    from isaaclab.app import AppLauncher

    from .environment import build_env
    from .episode0 import profile

    launcher = AppLauncher(headless=True, enable_cameras=True, device=args.device)
    try:
        layout = profile.load_layout()
        body = dict(zip(task.BODY_START, map(float, lower[0]), strict=True))

        def configure(cfg: Any) -> Any:
            cfg = profile.configure(cfg)
            cfg.terminations.success = None
            for name in OBJECTS:
                getattr(cfg.scene, name).spawn.activate_contact_sensors = True
            return cfg

        with TemporaryDirectory(prefix="storecups-ep0-") as directory:
            env = build_env(
                args.robot,
                Path(directory),
                args.seed,
                args.device,
                (args.steps + 60) / 30,
                props_builder=profile.build_props,
                layout_for_seed=lambda _: layout["xy"],
                start=states[0],
                body_start=body,
                table_z=layout["table_z"],
                configure_scene=configure,
            )
            try:
                args.output.mkdir(parents=True, exist_ok=False)
                rollout(args, env, states, actions)
            finally:
                env.close()
    except BaseException:
        traceback.print_exc()
        launcher.app.close(exit_code=1)
        raise
    else:
        launcher.app.close()


if __name__ == "__main__":
    main()
