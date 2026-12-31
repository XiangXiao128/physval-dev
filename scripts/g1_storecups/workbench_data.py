# SPDX-License-Identifier: Apache-2.0
"""Catalog local StoreCups snapshots and publish completed folder uploads atomically."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from string import Formatter
import tempfile
import time
from typing import BinaryIO
from uuid import NAMESPACE_URL, uuid4, uuid5

import yaml

from .prepare import CAMERAS, GROUP_WIDTHS, JOINT_GROUPS


def _relative(value: str) -> Path:
    if (
        not isinstance(value, str)
        or "\\" in value
        or "\0" in value
        or any(p in {"", ".", ".."} for p in value.split("/"))
    ):
        raise ValueError("文件名须为数据集目录内的相对路径")
    return Path(value)


def _within(path: Path, root: Path) -> Path:
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"文件路径超出数据集目录：{path.name}")
    return path


def _video_pattern(template: str, camera: str) -> str:
    parts = []
    for literal, field, spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is None:
            continue
        if field == "video_key" and not spec and not conversion:
            parts.append(camera)
        elif field in {"chunk_index", "file_index"} and not conversion and re.fullmatch(r"(?:0?\d{0,2}d)?", spec):
            parts.append("*")
        else:
            raise ValueError("meta/info.json 的 video_path 模板不兼容")
    pattern = _relative("".join(parts))
    if pattern.parts[0] != "videos" or pattern.suffix.lower() != ".mp4":
        raise ValueError("video_path 须位于数据集的 videos 目录")
    return pattern.as_posix()


def _metadata(source: Path, *, check_files: bool) -> dict:
    info_bytes = _within(source / "meta/info.json", source).read_bytes()
    info = json.loads(info_bytes)
    if not isinstance(info, dict) or (info.get("codebase_version"), info.get("fps"), info.get("total_tasks")) != (
        "v3.0",
        30,
        1,
    ):
        raise ValueError("请选择 LeRobot v3.0、30 Hz 的单任务数据集")
    episodes, frames = info.get("total_episodes"), info.get("total_frames")
    if type(episodes) is not int or episodes < 2 or type(frames) is not int or frames < episodes:
        raise ValueError("训练和验证至少需要两条完整示范")
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("meta/info.json 缺少 features 定义")
    for camera in CAMERAS.values():
        feature = features.get(camera)
        if not isinstance(feature, dict) or feature.get("dtype") != "video":
            raise ValueError(f"缺少相机视频特征 {camera}")
    widths = {
        f"{prefix}.{group}": width
        for prefix in ("observation.state", "action")
        for group, width in zip(JOINT_GROUPS, GROUP_WIDTHS, strict=True)
    }
    widths.update({"action.waist_action_joint": 3, "action.base_command": 4})
    for name, width in widths.items():
        feature = features.get(name)
        if not isinstance(feature, dict) or feature.get("shape") != [width]:
            raise ValueError(f"关节特征 {name} 需要 {width} 维")
    metadata = {"episodes": episodes, "frames": frames, "fps": info["fps"]}
    if check_files:
        template = info.get("video_path")
        if not isinstance(template, str):
            raise ValueError("meta/info.json 缺少 video_path")
        patterns = ["meta/tasks.parquet", "meta/episodes/chunk-*/file-*.parquet", "data/chunk-*/file-*.parquet"]
        patterns += [_video_pattern(template, camera) for camera in CAMERAS.values()]
        source_files = set()
        for pattern in patterns:
            files = list(source.glob(pattern))
            if not files or not all(_within(p, source).is_file() for p in files):
                raise ValueError(f"数据集缺少文件：{pattern}")
            source_files.update(files)
        # Detect edits to referenced data without reading gigabytes of video on task submission.
        digest = hashlib.sha256(info_bytes)
        for path in sorted(source_files):
            stat = path.stat()
            signature = [path.relative_to(source).as_posix(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            digest.update(json.dumps(signature).encode())
        metadata["revision"] = digest.hexdigest()
    return metadata


class DatasetStore:
    def __init__(self, root: Path, state: Path) -> None:
        self.root = root.resolve()
        self.state = state.resolve()
        self.pending = self.state / "uploads"
        self.catalog = self.state / "datasets"
        for directory in (self.pending, self.catalog):
            directory.mkdir(parents=True, exist_ok=True)
        config = self.root / "configs/experiments/g1_storecups_pi05.yaml"
        source = (
            yaml.safe_load(config.read_text())["dataset"]["source"]
            if config.is_file()
            else "artifacts/unitree/G1_Dex1_StoreCups"
        )
        self.default_source = (self.root / source).resolve()
        with self._lock():
            self._expire_uploads()

    @contextmanager
    def _lock(self) -> Iterator[None]:
        with (self.state / "datasets.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _expire_uploads(self) -> None:
        """Called under the upload lock; the staging directory mtime tracks the last completed file."""
        cutoff = time.time() - 24 * 3600
        for stage in self.pending.iterdir():
            if re.fullmatch("[0-9a-f]{32}", stage.name) and not stage.is_symlink() and stage.is_dir():
                if stage.stat().st_mtime < cutoff:
                    shutil.rmtree(stage)

    @staticmethod
    def _id(value: str) -> str:
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
            raise ValueError("无效的数据集编号")
        return value

    def _default(self) -> dict:
        path = self.default_source
        record = {"id": "default", "name": path.name, "path": str(path), "default": True}
        try:
            return {**record, **_metadata(path, check_files=False), "available": True}
        except (OSError, ValueError) as error:
            return {**record, "episodes": None, "frames": None, "fps": None, "available": False, "error": str(error)}

    def list(self) -> list[dict]:
        records = [self._default()]
        for marker in sorted(self.catalog.glob("*/record.json")):
            record = json.loads(marker.read_text())
            record["available"] = (Path(record["path"]) / "meta/info.json").is_file()
            records.append(record)
        return records

    def get(self, id: str) -> dict:
        if id == "default":
            return self._default()
        record = json.loads((self.catalog / self._id(id) / "record.json").read_text())
        return {**record, **_metadata(Path(record["path"]), check_files=True)}

    def register(self, path: str) -> dict:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("请输入训练机上的数据集目录")
        source = (self.root / Path(path).expanduser()).resolve(strict=True)
        if source.is_relative_to(self.pending):
            raise ValueError("上传完成后才能登记数据集")
        meta = _metadata(source, check_files=True)
        if source == self.default_source:
            return self._default()
        key = uuid5(NAMESPACE_URL, source.as_uri()).hex
        record = {"id": key, "name": source.name, "path": str(source), "default": False, "available": True, **meta}
        with self._lock():
            directory = self.catalog / key
            directory.mkdir(exist_ok=True)
            tmp = directory / "record.tmp"
            tmp.write_text(json.dumps(record, ensure_ascii=False))
            tmp.replace(directory / "record.json")
        return record

    def begin(self, name: str) -> dict:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("请输入数据集名称")
        key = uuid4().hex
        stage = self.pending / key
        with self._lock():
            self._expire_uploads()
            (stage / "files").mkdir(parents=True)
            (stage / "name").write_text(name.strip())
        return {"id": key}

    def upload(self, id: str, path: str, stream: BinaryIO, length: int) -> None:
        source = self.pending / self._id(id) / "files"
        relative = _relative(path)
        if type(length) is not int or length < 0:
            raise ValueError("文件长度无效")
        with self._lock():
            if not source.is_dir():
                raise FileNotFoundError("找不到进行中的上传")
            target = _within(source / relative, source)
            target.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
                remaining = length
                while remaining:
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block or len(block) > remaining:
                        raise ValueError("文件上传不完整，请重新上传")
                    tmp.write(block)
                    remaining -= len(block)
                tmp.close()
                Path(tmp.name).replace(target)
                os.utime(source.parent)

    def finish(self, id: str) -> dict:
        key = self._id(id)
        with self._lock():
            final = self.catalog / key
            if final.is_dir():
                return self.get(key)
            stage = self.pending / key
            meta = _metadata(stage / "files", check_files=True)
            record = {
                "id": key,
                "name": (stage / "name").read_text(),
                "path": str(final / "files"),
                "default": False,
                "available": True,
                **meta,
            }
            (stage / "record.json").write_text(json.dumps(record, ensure_ascii=False))
            stage.rename(final)
            return record

    def abort(self, id: str) -> None:
        stage = self.pending / self._id(id)
        with self._lock():
            if stage.is_dir():
                shutil.rmtree(stage)
