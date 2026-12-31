# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from scripts.g1_storecups.workbench_reports import ReportLibrary


def test_reports_and_linked_files_stay_inside_an_indexed_run(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    run = outputs / "custom group" / "run1"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("training: {total_steps: 12}\nbench: {episodes: 5}\n")
    (run / "REPORT.html").write_text('<img src="loss.svg"><a href="metrics.json">指标</a><a href="bad.json">x</a>')
    (run / "loss.svg").write_text("<svg/>")
    (run / "metrics.json").write_text("{}")
    (run / "private.json").write_text("{}")
    outside = tmp_path / "elsewhere.json"
    outside.touch()
    (run / "bad.json").symlink_to(outside)
    unrelated = outputs / "video"
    unrelated.mkdir()
    (unrelated / "REPORT.html").touch()
    library = ReportLibrary(outputs)
    (report,) = library.list()
    assert report["kind"] == "workflow" and report["steps"] == 12
    assert report["url"] == "/reports/custom%20group/run1/REPORT.html"
    for name in ("REPORT.html", "metrics.json", "loss.svg"):
        assert library.file(f"custom group/run1/{name}") == run / name
    for name in ("private.json", "bad.json", "../../../elsewhere.json", "../run1/private.json"):
        with pytest.raises(FileNotFoundError):
            library.file(f"custom group/run1/{name}")
