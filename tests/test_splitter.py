# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split: the page's named fields are the run's body, the Random Seed, 0 included, is the seed the split uses, and a
split reports on its job's card, which the page's job list shows.

A seed of 0 must not become 42, or a seed-0 split is the seed-42 split. ``import tlc`` asks for an API key, which this
suite has none of, so the job runs against a stand-in ``tlc`` with an in-memory table. The page's script runs in node
against a stub DOM.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk")
splitter = pytest.importorskip("tlc_plugin_splitter")

from tlc_plugin_sdk import JobContext  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

UI = (Path(splitter.__file__).parent / "ui.html").read_text(encoding="utf-8")


class _Table:
    """``n`` rows; records the rows each split keeps."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.kept: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return self.n

    def delete_rows(self, remove: list[int], table_name: str, description: str) -> Any:
        self.kept[table_name] = sorted(set(range(self.n)) - set(remove))
        return types.SimpleNamespace(url=f"s3://bucket/{table_name}")


def _fake_tlc(monkeypatch: pytest.MonkeyPatch) -> _Table:
    table = _Table(20)
    fake_tlc = types.ModuleType("tlc")
    fake_tlc.Table = types.SimpleNamespace(from_url=lambda url: table)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tlc", fake_tlc)
    return table


def _split(monkeypatch: pytest.MonkeyPatch, **form: Any) -> tuple[dict[str, Any], _Table]:
    table = _fake_tlc(monkeypatch)
    return splitter._execute_split({"table_url": "s3://bucket/t", "train_pct": 70, "val_pct": 30, **form}), table


@pytest.mark.parametrize(
    ("value", "seed"),
    [
        (0, 0),
        ("0", 0),
        (7, 7),
        ("7", 7),
        (7.0, 7),
        (None, 42),
        ("", 42),
        ("  ", 42),
        (1.5, 42),
        ("1.5", 42),
        ("seven", 42),
        (float("nan"), 42),
        (float("inf"), 42),
    ],
)
def test_seed_is_42_only_when_blank_or_not_whole(value: Any, seed: int) -> None:
    assert splitter._seed(value) == seed


def test_seed_0_splits_with_0(monkeypatch: pytest.MonkeyPatch) -> None:
    result, zero = _split(monkeypatch, seed=0)
    assert result["success"]
    assert result["details"]["seed"] == 0
    _, forty_two = _split(monkeypatch, seed=42)
    assert zero.kept["train"] != forty_two.kept["train"]


def test_no_seed_splits_with_42(monkeypatch: pytest.MonkeyPatch) -> None:
    result, blank = _split(monkeypatch)
    assert result["details"]["seed"] == 42
    _, forty_two = _split(monkeypatch, seed=42)
    assert blank.kept == forty_two.kept


# The run's body as the page sends it: each field's name and value, an empty number field as null.
BODY_NAMES = ["table_url", "strategy", "train_pct", "val_pct", "test_pct", "seed"]


def test_the_page_names_its_fields_after_the_run_body_and_sends_them() -> None:
    fields = re.findall(r"<(?:input|select|textarea|tlc-table-field)\b[^>]*>", UI)
    assert [m.group(1) for f in fields if (m := re.search(r'\bname="([^"]+)"', f))] == BODY_NAMES
    assert "Object.assign(API.state.values(), {" in UI
    assert "|| 42" not in UI and "valueAsNumber" not in UI, "the seed's rule is the job's"


def test_the_body_the_page_sends_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    body = dict(zip(BODY_NAMES, ["s3://bucket/t", "random", 70, 30, 0, None], strict=True))
    result, _ = _split(monkeypatch, **body)
    assert result["success"]
    assert result["details"]["seed"] == 42, "an empty seed field"


def _run_job(params: dict[str, Any], tmp_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", params, tmp_path, sink=events.append, cancel_event=threading.Event())
    splitter.SplitterPlugin().run_job(ctx)
    return events


def test_a_split_reports_on_its_card(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """What it runs with at once, each split's rows as a metric, the first split's table for Open, and a summary of
    what was made and how."""
    _fake_tlc(monkeypatch)
    params = {"table_url": "s3://bucket/t", "strategy": "random", "train_pct": 60, "val_pct": 30, "test_pct": 10}
    events = _run_job({**params, "seed": 3}, tmp_path)
    assert [(e["label"], e["value"]) for e in events if e["event"] == "metric"] == [
        ("train", 12),
        ("val", 6),
        ("test", 2),
    ]
    assert [e["run_url"] for e in events if e["event"] == "result"] == ["s3://bucket/train"]
    assert [(e["name"], e["value"]) for e in events if e["event"] == "output"] == [
        ("summary", {"details": {"strategy": "random", "seed": 3}}),
        (
            "summary",
            {
                "message": "Split 20 rows into train: 12 rows, val: 6 rows, test: 2 rows.",
                "details": {"source rows": 20, "strategy": "random", "seed": 3},
            },
        ),
    ]
    kinds = [e["event"] for e in events]
    assert kinds.index("output") < kinds.index("progress"), "what it runs with, before the work"
    assert not [e for e in events if e["event"] == "custom"], "the card says it all: no event of Split's own"
    assert [e for e in events if e["event"] == "progress"][-1]["percent"] == 100


def test_a_refused_split_reports_nothing_but_its_failure(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    params = {"table_url": "s3://bucket/t", "train_pct": 70, "val_pct": 20, "test_pct": 0}
    ctx = JobContext("job-1", params, tmp_path, sink=events.append, cancel_event=threading.Event())
    with pytest.raises(ValueError, match="must equal 100%"):
        splitter.SplitterPlugin().run_job(ctx)
    assert events == []


# The page's script with a stub DOM, PLUGIN_API, PluginJobs and TlcData; `run(steps)` returns what each step saw.
PAGE_HARNESS = r"""
const vm = require('node:vm');
const fs = require('node:fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.slice(html.indexOf('<script>') + 8, html.indexOf('</script>'));
const init = {'split-train-slider': '70', 'split-val-slider': '20', 'split-test-slider': '10', 'split-seed': '42',
              'split-strategy': 'random'};
const els = {};
function el(id) {
  return els[id] || (els[id] = {id, value: init[id] || '', textContent: '', title: '', disabled: false, style: {},
    classList: {toggle() {}}, listeners: {}, invalid: false, checkValidity() { return !this.invalid; },
    addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }});
}
function fire(id, type) { (el(id).listeners[type] || []).forEach(fn => fn({})); }
const started = [], toasts = [];
let answer = () => new Promise(() => {});
let tables = [];
const ctx = {
  document: {getElementById: el}, URLSearchParams, setTimeout, clearTimeout, console,
  PluginJobs: {start(id, body) { started.push([id, body]); return answer(); }},
  TlcData: {getTables: () => tables},
};
ctx.window = {location: {search: ''}, PLUGIN_API: {
  context: {projectName: ''}, getConfig: () => '', authFetch: () => new Promise(() => {}),
  showToast: (message, kind) => toasts.push([message, kind]),
  state: {values: () => ({table_url: el('split-table-url').value, strategy: el('split-strategy').value,
    train_pct: +el('split-train-slider').value, val_pct: +el('split-val-slider').value,
    test_pct: +el('split-test-slider').value, seed: +el('split-seed').value})},
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const tick = () => new Promise(resolve => setImmediate(resolve));
const button = el('split-submit-btn');
(async () => {
  const seen = {};
  seen.blocked = [button.disabled, el('split-submit-why').textContent];
  el('split-table-url').value = 's3://b/projects/p/datasets/d/tables/initial/';
  fire('split-form', 'input');
  seen.ready = button.disabled;
  // The table field says its table is gone (and fires change): the button waits for another.
  el('split-table-url').invalid = true;
  fire('split-form', 'change');
  seen.gone = [button.disabled, el('split-submit-why').textContent];
  el('split-table-url').invalid = false;
  fire('split-form', 'input');
  // A click starts one job; the button waits for the answer, whatever the form does meanwhile.
  let release;
  answer = () => new Promise(resolve => { release = resolve; });
  fire('split-submit-btn', 'click');
  fire('split-form', 'input');
  seen.while = button.disabled;
  seen.typed = started[0];
  release({job_id: 'j1', status: 'queued'});
  await tick(); await tick();
  seen.after = [button.disabled, toasts.length];
  // A picked table: its project, and its dataset in the name; without a test split, two parts.
  tables = [{url: el('split-table-url').value, project_name: 'P', dataset_name: 'd', table_name: 'initial'}];
  el('split-train-slider').value = '80'; el('split-val-slider').value = '20'; el('split-test-slider').value = '0';
  fire('split-form', 'input');
  answer = () => Promise.resolve({job_id: 'j2', status: 'queued'});
  fire('split-submit-btn', 'click');
  seen.picked = started[1];
  await tick(); await tick();
  seen.refusals = [];
  const replies = [{error: 'No room.'}, {status_code: 409, detail: 'Split is turned off.'}, {status: 'provisioning'},
                   null, 'reject'];
  for (const reply of replies) {
    answer = () => reply === 'reject' ? Promise.reject(new Error('Failed to fetch')) : Promise.resolve(reply);
    toasts.length = 0;
    fire('split-submit-btn', 'click');
    await tick(); await tick(); await tick();
    seen.refusals.push([toasts[0], button.disabled]);
  }
  process.stdout.write(JSON.stringify(seen));
})();
"""


@needs_node
def test_split_table_starts_a_named_job_and_is_ready_for_the_next(tmp_path: Path) -> None:
    harness = tmp_path / "page.cjs"
    harness.write_text(PAGE_HARNESS, encoding="utf-8")
    ui = Path(splitter.__file__).parent / "ui.html"
    done = subprocess.run(["node", str(harness), str(ui)], check=True, capture_output=True, text=True)
    seen = json.loads(done.stdout)
    assert seen["blocked"] == [True, "Choose a table to enable Split Table."]
    assert seen["ready"] is False
    assert seen["gone"] == [True, "Choose a table that exists to enable Split Table."]
    assert seen["while"] is True, "one click, one split"
    url = "s3://b/projects/p/datasets/d/tables/initial/"
    body = {"table_url": url, "strategy": "random", "train_pct": 70, "val_pct": 20, "test_pct": 10, "seed": 42}
    assert seen["typed"] == ["splitter", {**body, "project_name": "", "title": "initial · 70/20/10"}]
    assert seen["picked"][1]["title"] == "d/initial · 80/20"
    assert seen["picked"][1]["project_name"] == "P"
    assert seen["after"] == [False, 0], "started: ready for the next, nothing to say"
    retry = "The split could not start. Try again in a moment."
    assert seen["refusals"] == [
        [["No room.", "error"], False],
        [["Split is turned off.", "error"], False],
        [[retry, "error"], False],
        [[retry, "error"], False],
        [[retry, "error"], False],
    ]


def test_the_page_lists_its_jobs_under_the_form() -> None:
    form_end = UI.index("<!-- How it works -->")
    assert UI.index("</tlc-job-list>") < form_end
    assert UI.index('id="split-submit-btn"') < UI.index('<tlc-job-list heading="Split table jobs">')
