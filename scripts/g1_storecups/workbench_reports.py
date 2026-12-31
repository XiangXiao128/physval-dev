# SPDX-License-Identifier: Apache-2.0
"""Discover local experiment reports and expose their linked files."""

from datetime import UTC, datetime
from html.parser import HTMLParser
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import quote, unquote, urlsplit

import yaml


class _ReportLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.files = {"REPORT.html", "REPORT.md"}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        key = {"a": "href", "img": "src", "video": "src", "source": "src"}.get(tag)
        url = dict(attrs).get(key) if key else None
        if not url or url.startswith("data:"):
            return
        parts = urlsplit(url)
        path = Path(unquote(parts.path))
        if not (parts.scheme or parts.netloc or path.is_absolute() or ".." in path.parts):
            if path.suffix.lower() in {
                ".md",
                ".yaml",
                ".json",
                ".jsonl",
                ".csv",
                ".png",
                ".svg",
                ".jpg",
                ".mp4",
                ".py",
            }:
                self.files.add(path.as_posix())


class ReportLibrary:
    def __init__(self, outputs: Path) -> None:
        self.outputs = outputs.resolve()
        self._reports: list[dict] = []
        self._files: set[str] = set()
        self._checked = float("-inf")
        self._lock = Lock()

    def _read(self, run: Path) -> tuple[dict, set[str]] | None:
        config_path = run / "config.yaml"
        report = run / "REPORT.html"
        if config_path.is_symlink() or report.is_symlink() or not config_path.is_file():
            return None
        config = yaml.safe_load(config_path.read_text())
        if not isinstance(config, dict) or not isinstance(config.get("bench"), dict):
            return None
        entries = config.get("checkpoints", [])
        steps = None
        if isinstance(config.get("training"), dict):
            kind = "workflow"
            steps = config["training"]["total_steps"]
            title = f"G1 收杯 · {steps:,} 步微调"
            replay = run / "replay.yaml"
            if replay.is_file() and not replay.is_symlink():
                entries = yaml.safe_load(replay.read_text())["checkpoints"]
        elif entries:
            kind = "replay"
            title = "G1 收杯 · 闭环评测"
        else:
            return None
        models = [entry["name"] for entry in entries] or [f"step-{steps}"]
        links = _ReportLinks()
        links.feed(report.read_text())
        run_id = run.relative_to(self.outputs).as_posix()
        base = "/reports/" + quote(run_id) + "/"
        row = {
            "id": run_id,
            "kind": kind,
            "title": title,
            "created_at": datetime.fromtimestamp(config_path.stat().st_mtime, UTC).isoformat(),
            "url": base + "REPORT.html",
            "steps": steps,
            "episodes": config["bench"].get("episodes") if (run / "bench").is_dir() else None,
            "models": models,
        }
        for clip in sorted(run.glob("*video*/seed-*-checkpoints.mp4")):
            if clip.is_symlink() or not clip.resolve().is_relative_to(run):
                continue
            rel = clip.relative_to(run).as_posix()
            row["video_url"] = base + quote(rel)
            links.files.add(rel)
            images = sorted(clip.parent.glob("preview-*.png")) or sorted(clip.parent.glob("seed-*-at-*.jpg"))
            if images and not images[0].is_symlink():
                rel = images[0].relative_to(run).as_posix()
                row["preview_url"] = base + quote(rel)
                links.files.add(rel)
            break
        return row, {f"{run_id}/{path}" for path in links.files}

    def list(self) -> list[dict]:
        with self._lock:
            if monotonic() - self._checked < 3:
                return self._reports
            rows, files = [], set()
            for directory, dirs, names in os.walk(self.outputs):
                dirs[:] = [
                    d
                    for d in dirs
                    if not d.startswith(".")
                    and d
                    not in {
                        "bench",
                        "frames",
                        "checkpoints",
                        "tensorboard",
                        "snapshots",
                        "workbench-state",
                        "__pycache__",
                    }
                ]
                if "REPORT.html" not in names:
                    continue
                try:
                    item = self._read(Path(directory))
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
                    continue
                if item:
                    row, assets = item
                    rows.append(row)
                    files.update(assets)
                    dirs.clear()
            self._reports = sorted(rows, key=lambda row: row["created_at"], reverse=True)
            self._files, self._checked = files, monotonic()
            return self._reports

    def file(self, relative: str) -> Path:
        self.list()
        if relative in self._files:
            path = self.outputs / relative
            if path.resolve() == path and path.is_file():
                return path
        raise FileNotFoundError("没有找到这份报告或附件")
