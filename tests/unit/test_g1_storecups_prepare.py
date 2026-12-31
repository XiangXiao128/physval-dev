# SPDX-License-Identifier: Apache-2.0
import json
import pickle
from fractions import Fraction
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")
pytest.importorskip("PIL")
from scripts.g1_storecups.prepare import CAMERAS, GROUP_WIDTHS, JOINT_GROUPS, StoreCupsDataset, prepare


def write_example_source(source: Path) -> None:
    data_pattern = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    video_pattern = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    (source / "meta/episodes/chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_frames": 6,
        "total_episodes": 3,
        "total_tasks": 1,
        "data_path": data_pattern,
        "video_path": video_pattern,
    }
    (source / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table({"task": ["store cups@put the cups in the rack"], "task_index": [0]}), source / "meta/tasks.parquet"
    )
    records = []
    frame_rows = []
    for ep in range(3):
        first = 2 * ep
        row = {
            "episode_index": ep,
            "length": 2,
            "task_id": f"recording-{ep}",
            "dataset_from_index": first,
            "dataset_to_index": first + 2,
        }
        for camera in CAMERAS.values():
            prefix = f"videos/{camera}/"
            row.update(
                {
                    prefix + "chunk_index": 0,
                    prefix + "file_index": 0,
                    prefix + "from_timestamp": first / 30,
                    prefix + "to_timestamp": (first + 2) / 30,
                }
            )
        records.append(row)
        for local in range(2):
            i = first + local
            frame = {
                "index": i,
                "frame_index": local,
                "episode_index": ep,
                "timestamp": local / 30,
                "task_index": 0,
                "action.base_command": [0.0] * 4,
                "action.waist_action_joint": [0.0] * 3,
            }
            for offset, prefix in [(0, "observation.state"), (100, "action")]:
                for j, (group, width) in enumerate(zip(JOINT_GROUPS, GROUP_WIDTHS, strict=True)):
                    frame[f"{prefix}.{group}"] = [offset + 4 * i + j] * width
            frame_rows.append(frame)
    pq.write_table(pa.Table.from_pylist(records), source / "meta/episodes/chunk-000/file-000.parquet")
    data = source / data_pattern.format(chunk_index=0, file_index=0)
    data.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(frame_rows), data)
    for camera in CAMERAS.values():
        video = source / video_pattern.format(video_key=camera, chunk_index=0, file_index=0)
        video.parent.mkdir(parents=True)
        with av.open(str(video), "w") as container:
            stream = container.add_stream("mpeg4", rate=30)
            stream.codec_context.width = 64
            stream.codec_context.height = 48
            stream.codec_context.pix_fmt = "yuv420p"
            for i in range(6):
                pixels = np.full((48, 64, 3), 25 + 35 * i, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = i, Fraction(1, 30)
                container.mux(stream.encode(frame))
            container.mux(stream.encode(None))


def test_episode_split_action_order_and_exact_video_frames(tmp_path: Path) -> None:
    source = tmp_path / "original"
    destination = tmp_path / "prepared"
    write_example_source(source)
    manifest = prepare(source, destination, seed=42, val_episodes=1)
    assert manifest["source_repo"] == "local"
    assert manifest["splits"] == {"train": {"episodes": 2, "frames": 4}, "val": {"episodes": 1, "frames": 2}}
    seen = set()
    for split in ["train", "val"]:
        ds = StoreCupsDataset(destination, split, 3)
        for local, episode in enumerate(ds.episodes):
            ep = episode["episode_index"]
            assert ep not in seen
            seen.add(ep)
            first, last = ds[2 * local], ds[2 * local + 1]
            assert first["prompt"] == "store cups"
            assert tuple(first["image"]) == tuple(CAMERAS)
            assert first["state"].shape == (16,)
            np.testing.assert_equal(first["state"][[0, 7, 8, 15]], np.arange(4) + 8 * ep)
            np.testing.assert_equal(first["actions"][:, 0], [100 + 8 * ep, 104 + 8 * ep, 104 + 8 * ep])
            np.testing.assert_equal(last["actions"], np.tile(last["state"] + 100, (3, 1)))
            for image in last["image"].values():
                assert image.shape == (224, 224, 3) and image.dtype == np.uint8
                assert abs(image[112, 112].mean() - (25 + 35 * (2 * ep + 1))) <= 4
                assert image[0, 0].sum() == 0
        restored = pickle.loads(pickle.dumps(ds))
        np.testing.assert_equal(restored[0]["image"]["base_0_rgb"], ds[0]["image"]["base_0_rgb"])
    assert seen == {0, 1, 2}


def test_explicit_dataset_repository_in_manifest(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "prepared"
    write_example_source(source)
    prepare(source, destination, seed=42, val_episodes=1, source_repo="my-org/cups")
    assert json.loads((destination / "manifest.json").read_text())["source_repo"] == "my-org/cups"
