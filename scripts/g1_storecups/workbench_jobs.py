# SPDX-License-Identifier: Apache-2.0
"""Run the existing training and replay commands independently of the local web server."""

from __future__ import annotations

from datetime import UTC, datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import uuid

import yaml


def _save(directory: Path, record: dict) -> None:
    temporary = directory / "job.tmp"
    temporary.write_text(json.dumps(record, ensure_ascii=False))
    temporary.replace(directory / "job.json")


def _run_directory(directory: Path, root: Path, kind: str) -> str | None:
    prefix = "Training and evaluation directory: " if kind == "workflow" else "Evaluation directory: "
    with (directory / "job.log").open(errors="replace") as log:
        for line in log:
            if line.startswith(prefix):
                path = Path(line[len(prefix) :].strip()).resolve()
                if path.is_relative_to(root / "outputs") and path.is_dir():
                    return str(path.relative_to(root))
    return None


def _worker(directory: Path, slot_fd: int) -> None:
    """The worker and its CLI inherit the reservation even if the HTTP service exits."""
    record = json.loads((directory / "job.json").read_text())
    kind = record["kind"]
    command = [sys.executable, "-u", "-m", f"scripts.g1_storecups.{kind}", "--config", str(directory / "config.yaml")]
    result = subprocess.run(command, pass_fds=(slot_fd,))
    run = _run_directory(directory, Path.cwd(), kind)
    complete = run is not None and (Path(run) / "REPORT.html").is_file()
    status = "completed" if result.returncode == 0 and complete else "failed"
    _save(directory, dict(record, status=status, run=run, exit_code=result.returncode))


class JobStore:
    def __init__(self, root: Path, state: Path) -> None:
        self.root = root.resolve()
        self.state = state.resolve()
        self.jobs = self.state / "jobs"
        self.jobs.mkdir(parents=True, exist_ok=True)

    def _template(self, kind: str) -> dict:
        name = "g1_storecups_pi05.yaml" if kind == "workflow" else "g1_storecups_replay.yaml"
        return yaml.safe_load((self.root / "configs/experiments" / name).read_text())

    def defaults(self) -> dict:
        config = self._template("workflow")
        return {
            "steps": config["training"]["total_steps"],
            "gpus": config["training"].get("gpus", 1),
            "base_model": config["model"]["base_checkpoint"],
            "val_episodes": config["dataset"]["validation_episodes"],
            **{key: config["bench"][key] for key in ("episodes", "seed", "seconds")},
        }

    def _config(self, payload: dict, dataset: dict | None) -> dict:
        kind = payload.get("kind")
        if kind not in ("workflow", "replay"):
            raise ValueError("请选择微调或闭环评测。")
        options = {"dataset_id", "steps", "gpus", "val_episodes"} if kind == "workflow" else {"checkpoints"}
        unknown = payload.keys() - (options | {"kind", "episodes", "seconds", "seed"})
        if unknown:
            raise ValueError(f"不支持的参数：{', '.join(sorted(unknown))}")
        config = self._template(kind)
        for key in ("episodes", "seconds", "seed"):
            if key in payload:
                config["bench"][key] = payload[key]
        if kind == "replay":
            if "checkpoints" in payload:
                entries = payload["checkpoints"]
                if not isinstance(entries, list) or not all(
                    isinstance(entry, dict) and entry.keys() == {"name", "path"} for entry in entries
                ):
                    raise ValueError("每份 checkpoint 需要名称和路径。")
                config["checkpoints"] = entries
            return config

        if not dataset or payload.get("dataset_id", dataset["id"]) != dataset["id"]:
            raise ValueError("请选择有效的数据集。")
        data = config["dataset"]
        validation = payload.get("val_episodes", data["validation_episodes"])
        if (
            type(validation) is not int
            or validation < 1
            or (dataset.get("episodes") and validation >= dataset["episodes"])
        ):
            raise ValueError("验证示范数必须大于零且小于全部示范数。")
        if not dataset["default"]:
            if not dataset["available"]:
                raise ValueError("所选数据集当前不可用。")
            data["source"] = dataset["path"]
            data.pop("download", None)
        if not dataset["default"] or validation != data["validation_episodes"]:
            source = str((self.root / data["source"]).resolve())
            revision = "" if dataset["default"] else dataset["revision"]
            key = hashlib.sha256(f"{source}\n{revision}".encode()).hexdigest()[:24]
            data["prepared"] = str(self.state / "prepared" / key / f"{data['split_seed']}-{validation}")
        data["validation_episodes"] = validation
        for key, field in (("steps", "total_steps"), ("gpus", "gpus")):
            if key in payload:
                config["training"][field] = payload[key]
        return config

    def submit(self, payload: dict, dataset: dict | None) -> dict:
        from . import replay, workflow

        config = self._config(payload, dataset)
        kind = payload["kind"]
        with (self.jobs / "gpu.lock").open("a+") as slot:
            try:
                fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                slot.seek(0)
                raise BlockingIOError(f"已有 GPU 任务运行中：{slot.read().strip()}") from exc
            job_id = uuid.uuid4().hex
            directory = self.jobs / job_id
            directory.mkdir()
            try:
                path = directory / "config.yaml"
                path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
                (workflow if kind == "workflow" else replay).load_config(path)
                record = {
                    "id": job_id,
                    "kind": kind,
                    "status": "running",
                    "created_at": datetime.now(UTC).isoformat(),
                    "run": None,
                }
                slot.seek(0)
                slot.truncate()
                slot.write(job_id)
                slot.flush()
                with (directory / "job.log").open("xb") as log:
                    # Inherited stdout keeps this per-job liveness lock even through a service restart.
                    fcntl.flock(log, fcntl.LOCK_EX)
                    _save(directory, record)
                    process = subprocess.Popen(
                        [sys.executable, "-u", "-m", __name__, str(directory), str(slot.fileno())],
                        cwd=self.root,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(slot.fileno(),),
                    )
            except Exception:
                shutil.rmtree(directory)
                raise
        threading.Thread(target=process.wait, daemon=True).start()
        return record

    def _record(self, directory: Path) -> dict:
        path = directory / "job.json"
        record = json.loads(path.read_text())
        if record["status"] == "running":
            with (directory / "job.log").open("rb") as log:
                try:
                    fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return record
                # A normal worker writes its exit status before releasing stdout. Recover a crashed worker.
                record = json.loads(path.read_text())
                if record["status"] == "running":
                    run = _run_directory(directory, self.root, record["kind"])
                    complete = run is not None and (self.root / run / "REPORT.html").is_file()
                    record.update(run=run, status="completed" if complete else "interrupted")
                    _save(directory, record)
        return record

    def list(self) -> list[dict]:
        records = [self._record(path.parent) for path in self.jobs.glob("*/job.json")]
        return sorted(records, key=lambda job: job["created_at"], reverse=True)

    def detail(self, job_id: str) -> dict:
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise FileNotFoundError("找不到此任务。")
        directory = self.jobs / job_id
        record = self._record(directory)
        with (directory / "job.log").open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 32 * 1024))
            return dict(record, log=stream.read().decode(errors="replace"))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), int(sys.argv[2]))
