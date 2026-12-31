# SPDX-License-Identifier: Apache-2.0
"""Index a local StoreCups LeRobot v3 snapshot for OpenPI, retaining the original MP4s."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

CAMERAS = {
    "base_0_rgb": "observation.images.head_stereo_left",
    "left_wrist_0_rgb": "observation.images.wrist_left",
    "right_wrist_0_rgb": "observation.images.wrist_right",
}
JOINT_GROUPS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
GROUP_WIDTHS = (7, 1, 7, 1)


def load_episode_metadata(source: Path) -> list[dict]:
    import pyarrow.parquet as pq

    columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index", "task_id"]
    for camera in CAMERAS.values():
        columns.extend(
            f"videos/{camera}/{field}" for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        )
    rows = []
    for path in sorted((source / "meta/episodes").glob("chunk-*/file-*.parquet")):
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return sorted(rows, key=lambda row: row["episode_index"])


def pack_joints(table: Any, prefix: str) -> np.ndarray:
    """Return absolute joint targets/measurements in left arm, left grip, right arm, right grip order."""
    parts = []
    for group, width in zip(JOINT_GROUPS, GROUP_WIDTHS, strict=True):
        values = table[f"{prefix}.{group}"].combine_chunks()
        part = np.asarray(values.to_pylist(), dtype=np.float32).reshape(len(values), width)
        if not np.isfinite(part).all():
            raise ValueError(f"non-finite {prefix}.{group}")
        parts.append(part)
    return np.concatenate(parts, axis=1)


def read_tables(source: Path, info: dict, episodes: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    import pyarrow.parquet as pq

    total = info["total_frames"]
    starts = np.array([e["dataset_from_index"] for e in episodes], dtype=np.int64)
    ends = np.array([e["dataset_to_index"] for e in episodes], dtype=np.int64)
    lengths = np.array([e["length"] for e in episodes])
    if not np.array_equal(ends - starts, lengths) or not np.array_equal(starts, np.r_[0, ends[:-1]]):
        raise ValueError("discontinuous source episode ranges")
    if ends[-1] != total or np.any(lengths < 1):
        raise ValueError("invalid episode lengths or incomplete source metadata")
    columns = [
        "index",
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
        "action.waist_action_joint",
        "action.base_command",
    ]
    columns += [f"{prefix}.{group}" for prefix in ("observation.state", "action") for group in JOINT_GROUPS]
    state = np.empty((total, 16), dtype=np.float32)
    action = np.empty_like(state)
    waist = np.empty((total, 3), dtype=np.float32)
    base = np.empty((total, 4), dtype=np.float32)
    next_row = 0
    for path in sorted((source / "data").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path, columns=columns)
        last = next_row + len(table)
        index = np.asarray(table["index"])
        frame = np.asarray(table["frame_index"])
        episode = np.asarray(table["episode_index"])
        if not np.array_equal(index, np.arange(next_row, last)) or not np.array_equal(
            episode, np.searchsorted(ends, index, side="right")
        ):
            raise ValueError(f"out of order or missing episode rows in {path}")
        if (
            not np.array_equal(frame, index - starts[episode])
            or np.max(np.abs(np.asarray(table["timestamp"]) * info["fps"] - frame)) > 0.01
        ):
            raise ValueError(f"frame index/timestamp discrepancy in {path}")
        if np.any(np.asarray(table["task_index"]) != 0):
            raise ValueError(f"unexpected task index in {path}")
        state[next_row:last] = pack_joints(table, "observation.state")
        action[next_row:last] = pack_joints(table, "action")
        waist[next_row:last] = np.asarray(table["action.waist_action_joint"].to_pylist())
        base[next_row:last] = np.asarray(table["action.base_command"].to_pylist())
        next_row = last
    if next_row != total:
        raise ValueError(f"expected {total} source frames, found {next_row}")
    ranges = np.array([np.ptp(waist[lo:hi], axis=0) for lo, hi in zip(starts, ends, strict=True)])
    audit = {
        "episode_waist_command_range_median": np.median(ranges, axis=0).tolist(),
        "episode_waist_command_range_max": ranges.max(axis=0).tolist(),
        "base_command_min": base.min(axis=0).tolist(),
        "base_command_max": base.max(axis=0).tolist(),
    }
    return state, action, audit


def write_split(directory: Path, episodes: list[dict], state: np.ndarray, action: np.ndarray, info: dict) -> None:
    directory.mkdir()
    ends = np.cumsum([episode["length"] for episode in episodes], dtype=np.int64)
    np.save(directory / "episode_ends.npy", ends)
    for key, matrix in (("state", state), ("action", action)):
        out = np.lib.format.open_memmap(directory / f"{key}.npy", mode="w+", dtype="float32", shape=(ends[-1], 16))
        start = 0
        for end, ep in zip(ends, episodes, strict=True):
            out[start:end] = matrix[ep["dataset_from_index"] : ep["dataset_to_index"]]
            start = end
        out.flush()
        del out
    videos = []
    for ep in episodes:
        sources = {}
        for input_key, camera in CAMERAS.items():
            prefix = f"videos/{camera}"
            path = info["video_path"].format(
                video_key=camera, chunk_index=ep[f"{prefix}/chunk_index"], file_index=ep[f"{prefix}/file_index"]
            )
            start = round(ep[f"{prefix}/from_timestamp"] * info["fps"])
            end = round(ep[f"{prefix}/to_timestamp"] * info["fps"])
            if end - start != ep["length"]:
                raise ValueError(f"{path}: video duration differs from the episode length")
            sources[input_key] = [path, start]
        videos.append({"episode_index": ep["episode_index"], "task_id": ep["task_id"], "cameras": sources})
    (directory / "episodes.json").write_text(json.dumps(videos, indent=2) + "\n")


def prepare(source: Path, output: Path, seed: int, val_episodes: int, *, source_repo: str = "local") -> dict:
    import pyarrow.parquet as pq

    source, output = source.resolve(), output.resolve()
    info_file = source / "meta/info.json"
    info = json.loads(info_file.read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 30 or info["total_tasks"] != 1:
        raise ValueError(f"unexpected StoreCups source contract in {info_file}")
    episodes = load_episode_metadata(source)
    if [e["episode_index"] for e in episodes] != list(range(info["total_episodes"])):
        raise ValueError("incomplete source episode manifest")
    if not 0 < val_episodes < len(episodes):
        raise ValueError("train and validation must both have episodes")
    tasks = pq.read_table(source / "meta/tasks.parquet").to_pylist()
    if len(tasks) != 1 or tasks[0]["task_index"] != 0:
        raise ValueError("expected a single StoreCups task")
    prompt = tasks[0]["task"].split("@")[0].strip()
    if not prompt:
        raise ValueError("empty StoreCups prompt")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    state, action, audit = read_tables(source, info, episodes)
    held_out = set(np.random.default_rng(seed).choice(len(episodes), size=val_episodes, replace=False).tolist())
    groups = {
        "train": [e for e in episodes if e["episode_index"] not in held_out],
        "val": [e for e in episodes if e["episode_index"] in held_out],
    }
    manifest = {
        "source": os.path.relpath(source, output),
        "source_repo": source_repo,
        "source_info_sha256": hashlib.sha256(info_file.read_bytes()).hexdigest(),
        "fps": info["fps"],
        "split_seed": seed,
        "joint_order": JOINT_GROUPS,
        "group_widths": GROUP_WIDTHS,
        "cameras": CAMERAS,
        "motion_audit": audit,
        "splits": {
            key: {"episodes": len(rows), "frames": sum(e["length"] for e in rows)} for key, rows in groups.items()
        },
    }
    with tempfile.TemporaryDirectory(dir=output.parent) as staging_dir:
        staging = Path(staging_dir) / "prepared"
        staging.mkdir()
        for split, rows in groups.items():
            write_split(staging / split, rows, state, action, info)
        (staging / "prompt.txt").write_text(prompt + "\n")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    return manifest


def policy_image(image: "Image.Image", size: tuple[int, int]) -> np.ndarray:
    """Resize a camera frame and center it on the policy's 224 × 224 RGB canvas."""
    from PIL import Image

    resized = image.resize(size, Image.Resampling.BILINEAR)
    padded = Image.new("RGB", (224, 224))
    padded.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))
    return np.asarray(padded)


class StoreCupsDataset:
    """Map-style StoreCups samples with independently seekable per-worker video handles."""

    def __init__(self, root: str | Path, split: str, action_horizon: int) -> None:
        if split not in ("train", "val") or action_horizon < 1:
            raise ValueError("expected train/val and a positive action horizon")
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        self.source = (root / manifest["source"]).resolve()
        self.fps = manifest["fps"]
        self.prompt = (root / "prompt.txt").read_text().strip()
        self.horizon = action_horizon
        self.split_dir = root / split
        self.episodes = json.loads((self.split_dir / "episodes.json").read_text())
        self.ends = np.load(self.split_dir / "episode_ends.npy")
        self._pid: int | None = None
        self._videos: OrderedDict = OrderedDict()
        self._state: np.ndarray | None = None
        self._actions: np.ndarray | None = None

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_pid": None, "_videos": OrderedDict(), "_state": None, "_actions": None}

    def __len__(self) -> int:
        return int(self.ends[-1])

    def _initialize_worker(self) -> None:
        if self._pid == os.getpid():
            return
        self._videos = OrderedDict()
        self._pid = os.getpid()
        self._state = np.load(self.split_dir / "state.npy", mmap_mode="r")
        self._actions = np.load(self.split_dir / "action.npy", mmap_mode="r")

    def _frame(self, relative_path: str, frame_index: int) -> np.ndarray:
        import av

        video = self._videos.get(relative_path)
        if video is None:
            video = av.open(str(self.source / relative_path))
            video.streams.video[0].codec_context.thread_count = 1
            self._videos[relative_path] = video
            if len(self._videos) > 96:
                self._videos.popitem(last=False)[1].close()
        self._videos.move_to_end(relative_path)
        stream = video.streams.video[0]
        target = round(frame_index / (self.fps * stream.time_base)) + (stream.start_time or 0)
        video.seek(target, stream=stream)
        for frame in video.decode(stream):
            if frame.pts is None or frame.pts < target:
                continue
            if frame.pts != target:
                break
            image = frame.to_image()
            scale = 224 / max(image.size)
            return policy_image(image, (int(image.width * scale), int(image.height * scale)))
        raise ValueError(f"missing exact video frame {frame_index} in {relative_path}")

    def __getitem__(self, index: int) -> dict:
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._initialize_worker()
        episode = int(np.searchsorted(self.ends, index, side="right"))
        start = 0 if episode == 0 else int(self.ends[episode - 1])
        end = int(self.ends[episode])
        images = {
            key: self._frame(path, offset + index - start)
            for key, (path, offset) in self.episodes[episode]["cameras"].items()
        }
        indices = np.minimum(np.arange(index, index + self.horizon), end - 1)
        return {"image": images, "state": self._state[index], "actions": self._actions[indices], "prompt": self.prompt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--source-repo", default="local", help="Dataset repository ID for the manifest (default: local)"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-episodes", type=int, default=100)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.source, args.output, args.seed, args.val_episodes, source_repo=args.source_repo), indent=2
        )
    )
