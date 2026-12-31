# SPDX-License-Identifier: Apache-2.0
"""Evaluate the G1 StoreCups checkpoint through OpenPI WebSocket, or run a hold-position smoke episode."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import numpy as np

from .environment import arena_environment, reset_and_refresh
from .episode0 import layouts, profile
from .fetch_robot import ROBOT
from .task import CAMERAS, JOINTS, PROMPT, to_policy, to_robot


def camera_rgb(
    scene: Any, name: str, rgb_transform: Callable[[str, np.ndarray], np.ndarray] | None = None
) -> np.ndarray:
    rgb = scene[name].data.output["rgb"].torch[0, :, :, :3].cpu().numpy()
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"{name}: unexpected image {rgb.shape} {rgb.dtype}")
    return rgb if rgb_transform is None else rgb_transform(name, rgb)


def camera_images(scene: Any, rgb_transform: Callable[[str, np.ndarray], np.ndarray] | None) -> dict[str, np.ndarray]:
    return {name: camera_rgb(scene, name, rgb_transform) for name in CAMERAS}


def observation(
    env: Any,
    ids: list[int],
    rgb_transform: Callable[[str, np.ndarray], np.ndarray] | None = None,
    *,
    rgb_images: dict[str, np.ndarray] | None = None,
) -> dict:
    from PIL import Image

    if rgb_images is None:
        rgb_images = camera_images(env.unwrapped.scene, rgb_transform)
    images = {}
    for name, rgb in rgb_images.items():
        image = Image.fromarray(rgb).resize((224, 168), Image.Resampling.BILINEAR)
        padded = Image.new("RGB", (224, 224))
        padded.paste(image, (0, 28))
        images[name] = np.asarray(padded)
    q = env.unwrapped.scene["robot"].data.joint_pos.torch[0, ids].cpu().numpy()
    return {"state": to_policy(q), "image": images, "prompt": PROMPT}


def infer_actions(policy: Any, obs: dict, min_rows: int = 1) -> np.ndarray:
    chunk = np.asarray(policy.infer(obs)["actions"])
    if chunk.ndim != 2 or chunk.shape[1] != 16 or len(chunk) < min_rows or not np.isfinite(chunk).all():
        raise ValueError(
            f"Expected a finite policy chunk with at least {min_rows} rows and 16 columns, got {chunk.shape}"
        )
    return chunk


def save_frame(path: Path, images: dict[str, np.ndarray]) -> None:
    from PIL import Image

    head, left, right = (Image.fromarray(images[name]) for name in CAMERAS)
    panel = Image.new("RGB", (640, 720))
    panel.paste(head, (0, 0))
    for x, wrist in ((0, left), (320, right)):
        panel.paste(wrist.resize((320, 240), Image.Resampling.BILINEAR), (x, 480))
    panel.save(path, quality=93, subsampling=0)


def load_plan(path: Path | None, seed: int | None, episodes: int | None) -> dict:
    if path is None:
        return layouts.make_plan(
            layouts.DEFAULT_LAYOUT, 42 if seed is None else seed, 1 if episodes is None else episodes
        )
    plan = json.loads(path.read_text())
    layouts.validate_plan(plan)
    rows = plan["episodes"]
    if seed is not None and rows[0]["seed"] != seed:
        raise ValueError("Layout manifest starts at a different seed")
    if episodes is not None and len(rows) != episodes:
        raise ValueError("Layout manifest contains a different number of episodes")
    return plan


def measured_start_xy(scene: Any, expected: list) -> list:
    xy = np.stack([scene[name].data.root_link_pose_w.torch[0, :2].cpu().numpy() for name in layouts.OBJECTS])
    if not np.allclose(xy, expected, rtol=0, atol=1e-6):
        raise RuntimeError(f"Reset positions {xy.tolist()} do not match layout {expected} in {layouts.OBJECTS} order")
    return xy.tolist()


def rollout(args: argparse.Namespace, env: Any, plan: dict) -> None:
    import torch
    from PIL import Image

    ids, ordered = env.unwrapped.scene["robot"].find_joints(list(JOINTS), preserve_order=True)
    if tuple(ordered) != JOINTS:
        raise ValueError(f"Unexpected robot joint order: {ordered}")
    policy = None
    if not args.smoke:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        policy = WebsocketClientPolicy(host=args.host, port=args.port)
    frames = args.output / "frames" if getattr(args, "record_frames", False) else None
    if frames is not None:
        if len(plan["episodes"]) != 1:
            raise ValueError("--record-frames requires one episode")
        frames.mkdir()
    results = []
    start = np.asarray(profile.START_STATE, dtype=np.float32)
    for episode in plan["episodes"]:
        seed = episode["seed"]
        reset_and_refresh(env, ids, start, seed)
        start_xy = measured_start_xy(env.unwrapped.scene, episode["start_xy"])
        steps = 0
        done = False
        while not done:
            rgb = camera_images(env.unwrapped.scene, profile.transform_rgb)
            obs = observation(env, ids, rgb_images=rgb)
            if steps == 0:
                for name, image in obs["image"].items():
                    Image.fromarray(image).save(args.output / f"seed-{seed}-{name}.png")
            actions = start[None, :] if args.smoke else infer_actions(policy, obs)
            for offset, action in enumerate(actions[: args.replan]):
                if frames is not None and steps % 2 == 0:
                    images = rgb if offset == 0 else camera_images(env.unwrapped.scene, profile.transform_rgb)
                    save_frame(frames / f"{steps:04d}.jpg", images)
                targets = torch.as_tensor(to_robot(action)[None], device=env.unwrapped.device)
                _, _, terminated, truncated, _ = env.step(targets)
                steps += 1
                success = bool(terminated.item())
                done = success or bool(truncated.item())
                if done:
                    break
        result = {"seed": seed, "success": success, "steps": steps, "start_xy": start_xy}
        results.append(result)
        print(json.dumps(result), flush=True)
        summary = {
            "mode": "hold" if args.smoke else "policy",
            "scene": layouts.SCENE,
            "object_order": list(layouts.OBJECTS),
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
    parser.add_argument("--layouts", type=Path, help="Pre-generated paired episode layout manifest")
    parser.add_argument("--seed", type=int, help="Initial scene seed (default 42 without a manifest)")
    parser.add_argument("--episodes", type=int, help="Number of episodes (default 1 without a manifest)")
    parser.add_argument("--seconds", type=float, help="Episode timeout (default 2 for smoke, 60 for policy)")
    parser.add_argument("--replan", type=int, default=5, help="Execute at most this many 30 Hz actions per query")
    parser.add_argument(
        "--record-frames", action="store_true", help="Save synchronized three-camera JPEGs at 15 Hz (one episode)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path, help="New directory for results and reset images")
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = 2 if args.smoke else 60
    if args.replan < 1 or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds and replan must be positive")
    plan = load_plan(args.layouts, args.seed, args.episodes)
    positions = {row["seed"]: row["start_xy"] for row in plan["episodes"]}
    with arena_environment(
        args.robot, plan["episodes"][0]["seed"], args.device, args.seconds, layout_for_seed=positions.__getitem__
    ) as env:
        args.output.mkdir(parents=True, exist_ok=False)
        rollout(args, env, plan)


if __name__ == "__main__":
    main()
