# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from scripts.g1_storecups.workbench import Workbench
from scripts.g1_storecups.workflow_bench import ROOT


def test_local_workbench_serves_reports_and_rejects_cross_origin_writes(tmp_path: Path) -> None:
    (tmp_path / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
    run = tmp_path / "outputs/example"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("bench: {episodes: 1}\ncheckpoints: [{name: test, path: /model}]")
    (run / "REPORT.html").write_text('<a href="metrics.json">指标</a>')
    (run / "metrics.json").write_text('{"score": 0}')
    with Workbench(0, tmp_path) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/state") as response:
                state = json.load(response)
            (report,) = state["reports"]
            assert report["kind"] == "replay" and state["datasets"][0]["id"] == "default"
            assert state["jobs"] == [] and state["defaults"]["steps"] >= 2
            with urlopen(base + report["url"]) as response:
                assert b"metrics.json" in response.read()
                assert "sandbox" in response.headers["Content-Security-Policy"]
            with urlopen(base + "/reports/example/metrics.json") as response:
                assert json.load(response) == {"score": 0}
            with pytest.raises(HTTPError) as missing:
                urlopen(base + "/reports/example/missing.json")
            assert missing.value.code == 404
            request = Request(base + "/api/jobs", method="POST", data=b"{}", headers={"Origin": "https://example.org"})
            with pytest.raises(HTTPError) as rejected:
                urlopen(request)
            assert rejected.value.code == 403
        finally:
            server.shutdown()
            thread.join()
