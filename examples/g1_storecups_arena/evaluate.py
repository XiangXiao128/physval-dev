# SPDX-License-Identifier: Apache-2.0
"""Evaluate the G1 StoreCups checkpoint through OpenPI WebSocket, or run a hold-position smoke episode."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import traceback

import numpy as np

from .fetch_robot import ROBOT
from .task import CAMERAS, JOINTS, PROMPT, START, layout, to_policy, to_robot


def camera_rgb(
    scene: Any, name: str, rgb_transform: Callable[[str, np.ndarray], np.ndarray] | None = None
) -> np.ndarray:
    rgb = scene[name].data.output["rgb"].torch[0, :, :, :3].cpu().numpy()
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"{name}: unexpected image {rgb.shape} {rgb.dtype}")
    return rgb if rgb_transform is None else rgb_transform(name, rgb)


def observation(env: Any, ids: list[int], rgb_transform: Callable[[str, np.ndarray], np.ndarray] | None = None) -> dict:
    from PIL import Image

    scene = env.unwrapped.scene
    images = {}
    for name in CAMERAS:
        rgb = camera_rgb(scene, name, rgb_transform)
        image = Image.fromarray(rgb).resize((224, 168), Image.Resampling.BILINEAR)
        padded = Image.new("RGB", (224, 224))
        padded.paste(image, (0, 28))
        images[name] = np.asarray(padded)
    q = scene["robot"].data.joint_pos.torch[0, ids].cpu().numpy()
    return {"state": to_policy(q), "image": images, "prompt": PROMPT}


def rollout(args: argparse.Namespace, env: Any) -> None:
    import torch
    from PIL import Image

    ids, ordered = env.unwrapped.scene["robot"].find_joints(list(JOINTS), preserve_order=True)
    if tuple(ordered) != JOINTS:
        raise ValueError(f"Unexpected robot joint order: {ordered}")
    policy = None
    if not args.smoke:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        policy = WebsocketClientPolicy(host=args.host, port=args.port)
    results = []
    for seed in range(args.seed, args.seed + args.episodes):
        env.unwrapped.storecups_seed = seed
        env.reset(seed=seed)
        steps = 0
        done = False
        while not done:
            obs = observation(env, ids)
            if steps == 0:
                for name, rgb in obs["image"].items():
                    Image.fromarray(rgb).save(args.output / f"seed-{seed}-{name}.png")
            actions = START[None, :] if args.smoke else np.asarray(policy.infer(obs)["actions"])
            if actions.ndim != 2 or actions.shape[1] != 16 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError(f"Expected a finite [horizon, 16] action chunk, got {actions.shape}")
            for action in actions[: args.replan]:
                targets = torch.as_tensor(to_robot(action)[None], device=env.unwrapped.device)
                _, _, terminated, truncated, _ = env.step(targets)
                steps += 1
                success = bool(terminated.item())
                done = success or bool(truncated.item())
                if done:
                    break
        result = {"seed": seed, "success": success, "steps": steps, "start_xy": layout(seed).tolist()}
        results.append(result)
        print(json.dumps(result), flush=True)
        summary = {
            "mode": "hold" if args.smoke else "policy",
            "episodes": results,
            "success_rate": sum(r["success"] for r in results) / len(results),
        }
        (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, default=Path("artifacts/storecups-arena/robot") / ROBOT)
    parser.add_argument("--smoke", action="store_true", help="Hold the initial target without a policy server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seconds", type=float, help="Episode timeout (default 2 for smoke, 60 for policy)")
    parser.add_argument("--replan", type=int, default=5, help="Execute at most this many 30 Hz actions per query")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path, help="New directory for results and reset images")
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = 2 if args.smoke else 60
    if min(args.replan, args.episodes, args.seconds) <= 0 or not np.isfinite(args.seconds) or args.seed < 0:
        parser.error("episodes, seconds and replan must be positive and seed nonnegative")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, device=args.device)
    try:
        from .environment import build_env

        with TemporaryDirectory(prefix="storecups-") as generated:
            env = build_env(args.robot, Path(generated), args.seed, args.device, args.seconds)
            try:
                args.output.mkdir(parents=True, exist_ok=False)
                rollout(args, env)
            finally:
                env.close()
    except BaseException:
        # Kit can exit the process during shutdown. Preserve the original failure and its traceback.
        traceback.print_exc()
        launcher.app.close(exit_code=1)
        raise
    else:
        launcher.app.close()


if __name__ == "__main__":
    main()
