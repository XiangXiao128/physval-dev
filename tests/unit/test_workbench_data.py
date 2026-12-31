# SPDX-License-Identifier: Apache-2.0
"""Register and upload StoreCups datasets through the local workbench."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
from threading import Event
import time

import pytest

from scripts.g1_storecups.prepare import CAMERAS, GROUP_WIDTHS, JOINT_GROUPS
from scripts.g1_storecups.workbench_data import DatasetStore


def snapshot(root: Path) -> dict:
    features = {key: {"dtype": "video", "shape": [480, 640, 3]} for key in CAMERAS.values()}
    for prefix in ("action", "observation.state"):
        for key, width in zip(JOINT_GROUPS, GROUP_WIDTHS, strict=True):
            features[f"{prefix}.{key}"] = {"dtype": "float32", "shape": [width]}
    features.update({"action.base_command": {"shape": [4]}, "action.waist_action_joint": {"shape": [3]}})
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_tasks": 1,
        "total_episodes": 3,
        "total_frames": 6,
        "features": features,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    files = ["meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet"]
    files.extend(info["video_path"].format(video_key=key, chunk_index=0, file_index=0) for key in CAMERAS.values())
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    (root / "meta/info.json").write_text(json.dumps(info))
    return info


def test_local_reference_and_default(tmp_path: Path) -> None:
    state = tmp_path / "outputs/workbench-state"
    store = DatasetStore(tmp_path, state)
    (default,) = store.list()
    assert default["id"] == "default" and default["default"] and not default["available"]
    snapshot(Path(default["path"]))
    assert store.get("default")["episodes"] == 3
    dataset = tmp_path / "other"
    snapshot(dataset)
    row = store.register(str(dataset))
    assert row["name"] == "other" and row["path"] == str(dataset) and not row["default"]
    assert (row["frames"], row["fps"], row["available"]) == (6, 30, True)
    assert DatasetStore(tmp_path, state).register(str(dataset)) == row
    assert len(store.list()) == 2


def test_registered_source_revision_tracks_parquet_replacements(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path, tmp_path / "state")
    source = tmp_path / "source"
    snapshot(source)
    record = store.register(str(source))
    assert store.get(record["id"])["revision"] == record["revision"]
    parquet = source / "data/chunk-000/file-000.parquet"
    replacement = source / "replacement.parquet"
    replacement.write_bytes(b"next")
    original = parquet.stat()
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(parquet)
    assert store.get(record["id"])["revision"] != record["revision"]


def test_upload_publishes_complete_snapshot_and_retries(tmp_path: Path) -> None:
    state = tmp_path / "db"
    store = DatasetStore(tmp_path, state)
    source = tmp_path / "source"
    snapshot(source)
    upload = store.begin("自采示范")["id"]
    with pytest.raises((ValueError, FileNotFoundError)):
        store.finish(upload)
    assert len(store.list()) == 1
    for path in source.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            store.upload(upload, path.relative_to(source).as_posix(), io.BytesIO(data), len(data))
    row = DatasetStore(tmp_path, state).finish(upload)
    assert row["id"] == upload and row["name"] == "自采示范"
    assert store.finish(upload) == row == store.get(upload)
    assert (Path(row["path"]) / "meta/info.json").read_bytes() == (source / "meta/info.json").read_bytes()


def test_broken_upload_is_never_published(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path, tmp_path / "db")
    upload = store.begin("snapshot")["id"]
    with pytest.raises(ValueError):
        store.upload(upload, "meta/info.json", io.BytesIO(b"{"), 4)
    with pytest.raises((ValueError, FileNotFoundError)):
        store.finish(upload)
    store.abort(upload)
    with pytest.raises(FileNotFoundError):
        store.get(upload)
    assert len(store.list()) == 1


@pytest.mark.parametrize("on_restart", [True, False])
def test_cleanup_expires_only_idle_partial_uploads(tmp_path: Path, on_restart: bool) -> None:
    state = tmp_path / "state"
    store = DatasetStore(tmp_path, state)
    old = time.time() - 25 * 3600
    published = store.begin("completed")["id"]
    snapshot(store.pending / published / "files")
    store.finish(published)
    os.utime(store.catalog / published, (old, old))
    idle = store.begin("closed browser")["id"]
    store.upload(idle, "payload.mp4", io.BytesIO(b"video"), 5)
    recent = store.begin("recent")["id"]
    os.utime(store.pending / idle, (old, old))
    if on_restart:
        store = DatasetStore(tmp_path, state)
    else:
        store.begin("next")
    assert not (store.pending / idle).exists()
    assert (store.pending / recent).is_dir()
    assert store.get(published)["available"]


def test_cleanup_waits_for_an_active_transfer_and_refreshes_its_expiry(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path, tmp_path / "state")
    upload = store.begin("active")["id"]
    old = time.time() - 25 * 3600
    os.utime(store.pending / upload, (old, old))
    started, release = Event(), Event()

    class SlowStream(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            started.set()
            assert release.wait(5)
            return super().read(size)

    with ThreadPoolExecutor(max_workers=2) as pool:
        transfer = pool.submit(store.upload, upload, "data/chunk.mp4", SlowStream(b"video"), 5)
        assert started.wait(5)
        cleanup = pool.submit(store.begin, "another")
        try:
            with pytest.raises(TimeoutError):
                cleanup.result(timeout=0.1)
        finally:
            release.set()
        transfer.result(timeout=5)
        cleanup.result(timeout=5)
    assert (store.pending / upload / "files/data/chunk.mp4").read_bytes() == b"video"


@pytest.mark.parametrize("name", ["a/../b", "../outside", "/tmp/foo", "a\\b", "a//b"])
def test_upload_requires_a_dataset_relative_path(tmp_path: Path, name: str) -> None:
    store = DatasetStore(tmp_path, tmp_path / "db")
    upload = store.begin("example")["id"]
    with pytest.raises(ValueError):
        store.upload(upload, name, io.BytesIO(b"x"), 1)


@pytest.mark.parametrize("change", ["arm", "camera", "rate", "escaped_template", "linked_file"])
def test_register_rejects_invalid_sources(tmp_path: Path, change: str) -> None:
    source = tmp_path / "other"
    info = snapshot(source)
    if change == "arm":
        info["features"]["action.left_arm"]["shape"] = [6]
    elif change == "camera":
        del info["features"][next(iter(CAMERAS.values()))]
    elif change == "rate":
        info["fps"] = 60
    elif change == "escaped_template":
        info["video_path"] = "../elsewhere/{video_key}.mp4"
    elif change == "linked_file":
        real = tmp_path / "outside"
        real.touch()
        linked = source / "data/chunk-000/file-000.parquet"
        linked.unlink()
        linked.symlink_to(real)
    (source / "meta/info.json").write_text(json.dumps(info))
    store = DatasetStore(tmp_path, tmp_path / "db")
    with pytest.raises(ValueError):
        store.register(str(source))
    assert len(store.list()) == 1
