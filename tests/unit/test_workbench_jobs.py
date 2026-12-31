# SPDX-License-Identifier: Apache-2.0
"""Exercise workbench job submission and recovery with a real, CPU-only CLI subprocess."""

import json
from pathlib import Path
import shutil
import time

import pytest
import yaml

from scripts.g1_storecups import workbench_jobs


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> workbench_jobs.JobStore:
    repo = Path(__file__).resolve().parents[2]
    root = tmp_path / "repo"
    shutil.copytree(repo / "configs", root / "configs")
    package = root / "scripts/g1_storecups"
    package.mkdir(parents=True)
    (package / "replay.py").write_text(
        "from pathlib import Path\n"
        "import sys, time, yaml\n"
        "config = yaml.safe_load(Path(sys.argv[2]).read_text())\n"
        "run = (Path(config['output_root']) / 'test-run').resolve()\n"
        "run.mkdir(parents=True, exist_ok=True)\n"
        "print(f'Evaluation directory: {run}', flush=True)\n"
        "while not Path('release').exists(): time.sleep(.02)\n"
        "if config['bench']['seed'] == 7: sys.exit('policy failed')\n"
        "(run / 'REPORT.html').write_text('report')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(repo))
    return workbench_jobs.JobStore(root, tmp_path / "state")


def test_default_and_custom_training_configs(store: workbench_jobs.JobStore, tmp_path: Path) -> None:
    defaults = store.defaults()
    assert defaults["gpus"] == "all" and defaults["steps"] == 10000 and defaults["episodes"] == 20
    data = {"id": "default", "path": "/default", "default": True, "available": True, "episodes": 1025}
    cfg = store._config({"kind": "workflow"}, data)
    assert cfg["dataset"]["prepared"] == "artifacts/unitree/storecups-prepared"
    assert "download" in cfg["dataset"]
    assert cfg["output_root"] == "outputs/g1_storecups-workflow"
    short = {"kind": "workflow", "val_episodes": 1, "steps": 2, "gpus": 1, "episodes": 1, "seconds": 1}
    override = store._config(short, data)
    custom = dict(data, id="user", default=False, path=str(tmp_path), revision="first")
    other = store._config(short, custom)
    updated = store._config(short, dict(custom, revision="updated"))
    assert updated["dataset"]["prepared"] != other["dataset"]["prepared"]
    assert cfg["dataset"]["prepared"] != override["dataset"]["prepared"] != other["dataset"]["prepared"]
    assert other["dataset"]["source"] == str(tmp_path) and "download" not in other["dataset"]
    assert other["training"]["total_steps"] == 2 and other["bench"]["seconds"] == 1
    with pytest.raises(ValueError):
        store.submit(dict(short, val_episodes=1025), custom)
    with pytest.raises(ValueError):
        store.submit(dict(short, steps=1), custom)
    with pytest.raises(ValueError):
        store.submit({"kind": "replay", "checkpoints": [], "evaluator": "arbitrary"}, None)
    assert store.list() == []


def wait_until(predicate):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.03)
    pytest.fail("Timed out waiting for worker")


@pytest.mark.parametrize(("seed", "status"), [(42, "completed"), (7, "failed")])
def test_detached_worker_owns_slot_and_persists_result(store: workbench_jobs.JobStore, seed: int, status: str) -> None:
    job = store.submit({"kind": "replay", "seed": seed, "seconds": 1}, None)
    reopened = workbench_jobs.JobStore(store.root, store.state)
    try:
        wait_until(lambda: "Evaluation directory:" in reopened.detail(job["id"])["log"])
        assert reopened.list()[0]["status"] == "running"
        with pytest.raises(BlockingIOError):
            reopened.submit({"kind": "replay"}, None)
    finally:
        (store.root / "release").touch()
    wait_until(lambda: reopened.detail(job["id"])["status"] == status)
    detail = reopened.detail(job["id"])
    assert detail["run"] == "outputs/g1_storecups-replay/test-run"
    assert detail["kind"] == "replay" and detail["created_at"]
    if status == "failed":
        assert "policy failed" in detail["log"]
    assert "log" not in reopened.list()[0]


def test_recovery_without_waiting_for_web_service(store: workbench_jobs.JobStore) -> None:
    job = store.submit({"kind": "replay"}, None)
    (store.root / "release").touch()
    wait_until(lambda: store.detail(job["id"])["status"] == "completed")
    directory = store.state / "jobs" / job["id"]
    # Model a supervisor killed after its CLI has published the report but before recording its exit.
    record = json.loads((directory / "job.json").read_text())
    record.update(status="running", run=None)
    (directory / "job.json").write_text(json.dumps(record))
    assert store.detail(job["id"])["status"] == "completed"
    (store.root / "outputs/g1_storecups-replay/test-run/REPORT.html").unlink()
    assert store.detail(job["id"])["status"] == "completed"
    # A different interruption before publication has no completed report to recover.
    (directory / "job.json").write_text(json.dumps(record))
    assert store.detail(job["id"])["status"] == "interrupted"
    assert json.loads((directory / "job.json").read_text())["status"] == "interrupted"
    with pytest.raises(FileNotFoundError):
        store.detail("../config")
