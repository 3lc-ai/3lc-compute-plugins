# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Import's combined result for a multi-split import says why each split failed.

The page runs one job per split and shows one result when they have all ended. These tests run the page's own
``_runMultiImport``, ``_resultFromJob``, ``_jobError`` and ``showResult`` in node, with the jobs answered by a stub.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

importer = pytest.importorskip("tlc_plugin_importer")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

UI = (Path(importer.__file__).parent / "ui.html").read_text(encoding="utf-8")


def _function(name: str) -> str:
    match = re.search(r"  function " + name + r"\([^)]*\) \{.*?\n  \}", UI, re.S)
    assert match is not None, name
    return match.group()


HARNESS = """
var elements = {};
var document = { getElementById: function (id) {
  if (id === 'import-next-split-btn') return null;  // drawn into the result box, which the stub API keeps
  return elements[id] || (elements[id] = { id: id, style: {}, dataset: {}, innerHTML: '', textContent: '' });
} };
var shown = null;
var API = { showResult: function (el, data, opts) { shown = { data: data, extra: opts.extra }; } };
function _esc(s) { return String(s).replace(/</g, '&lt;'); }
function _checkImportReady() {}
function _renderImportQueue() {}
function _withSourceEcho(fd) { return fd; }
function _tlcTableLandedHtml(project, dataset, url) { return '<a href="' + url + '">' + dataset + '</a>'; }
var answers = ANSWERS;
var run = 0;
var PluginJobs = { run: function (plugin, fd, cb) {
  var a = answers[run++];
  if (a.via === 'error') cb.onError(a.job); else cb.onDone(a.job);
} };
"""


def _settle(tmp_path: Path, answers: list[dict[str, Any]]) -> dict[str, Any]:
    """Run a multi-split import whose jobs end as ``answers`` (one per split) and return what the page shows."""
    labels = ["train", "val", "test"][: len(answers)]
    jobs = [{"label": label, "formData": {"format": "yolo", "dataset_name": f"d_{label}"}} for label in labels]
    harness = tmp_path / "split-results.js"
    harness.write_text(
        HARNESS.replace("ANSWERS", json.dumps(answers))
        + "\n".join(_function(name) for name in ("_jobError", "_resultFromJob", "_runMultiImport", "showResult"))
        + f"\n_runMultiImport({json.dumps(jobs)});\nprocess.stdout.write(JSON.stringify(shown));\n",
        encoding="utf-8",
    )
    done = subprocess.run(["node", str(harness)], check=True, capture_output=True, text=True)
    result: dict[str, Any] = json.loads(done.stdout)
    return result


def _failed(error: str) -> dict[str, Any]:
    return {"via": "error", "job": {"status": "failed", "error": error}}


def _completed(url: str) -> dict[str, Any]:
    return {"via": "done", "job": {"status": "completed", "run_url": url}}


@needs_node
def test_splits_that_failed_alike_show_the_reason_once(tmp_path: Path) -> None:
    reason = "The dataset YAML could not be read."
    shown = _settle(tmp_path, [_failed(reason)] * 3)
    assert shown["data"]["success"] is False
    assert shown["data"]["message"] == "Failed: train, val, test"
    assert shown["extra"].count(reason) == 1


@needs_node
def test_splits_that_failed_differently_show_each_reason(tmp_path: Path) -> None:
    shown = _settle(tmp_path, [_failed("No labels found."), _failed("Out of memory.")])
    assert "<strong>train:</strong> No labels found." in shown["extra"]
    assert "<strong>val:</strong> Out of memory." in shown["extra"]


@needs_node
def test_a_failure_without_text_says_so(tmp_path: Path) -> None:
    shown = _settle(tmp_path, [{"via": "error", "job": {"status": "failed"}}])
    assert "No reason was given." in shown["extra"]


@needs_node
def test_a_partial_import_keeps_the_links_of_what_landed(tmp_path: Path) -> None:
    url = "s3://b/projects/p/datasets/d_train/tables/initial"
    shown = _settle(tmp_path, [_completed(url), _failed("Out of memory.")])
    assert shown["data"]["message"] == "Imported: train. Failed: val"
    assert shown["data"]["success"] is False
    assert url in shown["extra"]
    assert "Out of memory." in shown["extra"]
    assert "import-next-split-btn" not in shown["extra"]


@needs_node
def test_a_cancelled_split_is_not_reported_as_failed(tmp_path: Path) -> None:
    shown = _settle(
        tmp_path,
        [_completed("s3://b/t"), {"via": "done", "job": {"status": "cancelled"}}],
    )
    assert shown["data"]["message"] == "Imported: train. Cancelled: val"
    assert shown["data"]["failures"] == []
