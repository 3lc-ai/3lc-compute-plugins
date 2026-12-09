# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split: one request model for its page, its job and its MCP tool; the check says what a split makes."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
splitter = pytest.importorskip("tlc_plugin_splitter")
np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

from tlc_plugin_sdk.mcp import stale_tools  # noqa: E402
from tlc_plugin_sdk.request import RequestProblems, validate_request  # noqa: E402
from tlc_plugin_sdk.shared import labels as sdk_labels  # noqa: E402
from tlc_plugin_sdk.worker import _Worker  # noqa: E402

from tlc_plugin_splitter import split  # noqa: E402
from tlc_plugin_splitter.request import SplitRequest  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

PLUGIN_DIR = Path(splitter.__file__).parent
UI = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
URL = "s3://b/projects/p/datasets/d/tables/initial"


class _Url(str):
    def create_sibling(self, name: str) -> _Url:
        return _Url(self.rsplit("/", 1)[0] + "/" + name)

    def create_unique(self) -> _Url:
        return self


class _Table:
    """``n`` rows and some columns; records the rows each part keeps."""

    def __init__(self, n: int, columns: dict[str, list[Any]] | None = None, weights: list[float] | None = None) -> None:
        self.n = n
        self.columns = dict(columns or {})
        self.weights_column_name = None
        if weights is not None:
            self.columns["weight"] = weights
            self.weights_column_name = "weight"
        schema = types.SimpleNamespace(value=types.SimpleNamespace(default_value=1.0))
        self.rows_schema = types.SimpleNamespace(values=dict.fromkeys(self.columns, schema))
        self.url = _Url(URL)
        self.kept: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return self.n

    def get_column_as_pyarrow_array(self, name: str, combine_chunks: bool = False) -> Any:
        return pa.array(self.columns[name])

    def delete_rows(self, remove: list[int], table_name: str, description: str) -> Any:
        self.kept[table_name] = sorted(set(range(self.n)) - set(remove))
        return types.SimpleNamespace(url=f"s3://b/projects/p/datasets/d/tables/{table_name}")


def _request(**fields: Any) -> SplitRequest:
    return SplitRequest.model_validate({"table_url": URL, **fields})


def _problem(table: _Table, **fields: Any) -> dict[str, str]:
    with pytest.raises(RequestProblems) as caught:
        split.plan_split(table, _request(**fields))
    (problem,) = caught.value.problems
    return problem


# ── The request ──────────────────────────────────────────────────────────────────────────────────────────


def test_a_request_has_the_pages_defaults() -> None:
    request = _request()
    assert (request.mode, request.train_pct, request.val_pct, request.test_pct, request.seed) == (
        "random",
        70,
        20,
        10,
        42,
    )


def test_the_parts_add_up_to_100() -> None:
    with pytest.raises(RequestProblems, match=r"^Train, validation and test add up to 110%, not 100%$"):
        validate_request(SplitRequest, {"table_url": URL, "train_pct": 80, "val_pct": 30, "test_pct": 0})
    with pytest.raises(RequestProblems, match=r"^train_pct: "):
        validate_request(SplitRequest, {"table_url": URL, "train_pct": 0})


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    body = {"table_url": URL, "project_name": "P", "title": "x", "run_target": {"target": "local"}, "_identity": {}}
    assert validate_request(SplitRequest, body) == _request()
    with pytest.raises(RequestProblems, match="strategy"):
        validate_request(SplitRequest, {"table_url": URL, "strategy": "random"})


def test_the_pages_values_are_taken_as_it_types_them() -> None:
    request = _request(mode="binary_sweep", counts="100, 500 1000", seed=None, keep_count=None)
    assert (request.counts, request.seed, request.keep_count) == ([100, 500, 1000], 42, None)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"mode": "weighted_subset"}, "Say how many rows to keep"),
        ({"mode": "binary_sweep"}, "Give at least one count"),
        ({"mode": "binary_sweep", "counts": [5, 5]}, "different whole numbers"),
        ({"mode": "binary_sweep", "counts": [5], "table_name": "a/b"}, "one name, not a path"),
    ],
)
def test_each_mode_asks_for_its_own_fields(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(RequestProblems, match=message):
        validate_request(SplitRequest, {"table_url": URL, **fields})


def test_the_title_names_the_table_and_what_is_made() -> None:
    assert _request().title() == "d/initial · 70/20/10"
    assert _request(mode="stratified", train_pct=80, val_pct=20, test_pct=0).title() == "d/initial · 80/20 stratified"
    assert _request(mode="weighted_subset", keep_count=50).title() == "d/initial · keep 50"
    assert _request(mode="binary_sweep", counts=[500, 100]).title() == "d/initial · weights 100/500"
    assert SplitRequest(table_url="/data/flowers").title() == "flowers · 70/20/10"


# ── What a split makes ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("total", "percents", "sizes"),
    [
        (105, [70, 20, 10], [74, 21, 10]),
        (100, [70, 20, 10], [70, 20, 10]),
        (3, [98, 1, 1], [1, 1, 1]),
        (10, [99, 1], [9, 1]),
    ],
)
def test_one_rule_divides_the_rows(total: int, percents: list[int], sizes: list[int]) -> None:
    assert split.part_sizes(total, percents) == sizes


def test_the_check_says_what_each_part_gets() -> None:
    plan = split.plan_split(_Table(105), _request())
    assert plan.facts() == {"rows": 105, "parts": {"train": 74, "val": 21, "test": 10}}
    assert sorted(i for rows in plan.parts.values() for i in rows) == list(range(105))
    assert split.plan_split(_Table(105), _request()).parts == plan.parts, "the same seed makes the same split"


def test_stratified_without_a_label_column_is_refused_before_anything_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sdk_labels, "find_label_column", lambda table: None)
    assert _problem(_Table(105), mode="stratified")["field"] == "mode"


def test_stratified_keeps_each_classs_share(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = [0] * 80 + [1] * 20
    monkeypatch.setattr(sdk_labels, "find_label_column", lambda table: "label")
    plan = split.plan_split(
        _Table(100, {"label": labels}), _request(mode="stratified", train_pct=50, val_pct=50, test_pct=0)
    )
    assert [sum(labels[i] for i in plan.parts[name]) for name in ("train", "val")] == [10, 10]
    assert plan.found == {"label column": "label"}


@pytest.mark.parametrize("labels", [[0, 1] * 4 + [None] * 2, ["cat", "dog"] * 4 + [None] * 2])
def test_stratified_splits_the_rows_without_a_label_too(monkeypatch: pytest.MonkeyPatch, labels: list[Any]) -> None:
    monkeypatch.setattr(sdk_labels, "find_label_column", lambda table: "label")
    plan = split.plan_split(
        _Table(10, {"label": labels}), _request(mode="stratified", train_pct=50, val_pct=50, test_pct=0)
    )
    assert sorted(i for rows in plan.parts.values() for i in rows) == list(range(10)), "every row in one part"
    assert [sum(labels[i] is None for i in plan.parts[name]) for name in ("train", "val")] == [1, 1]


def test_a_weight_column_that_isnt_the_sample_weights_is_refused_before_anything_runs() -> None:
    table = _Table(4, {"weight": [1.0, 2.0, 3.0, 4.0]})
    problem = _problem(table, mode="weighted_subset", keep_count=1)
    assert problem == {"field": "table_url", "message": "The table's weight column is not declared as sample weights"}


def test_grouped_keeps_each_group_in_one_part() -> None:
    video = [i // 3 for i in range(30)]
    plan = split.plan_split(_Table(30, {"video": video}), _request(mode="grouped", group_column="video"))
    seen = {name: {video[i] for i in rows} for name, rows in plan.parts.items()}
    assert not (seen["train"] & seen["val"]) and not (seen["train"] & seen["test"]) and not (seen["val"] & seen["test"])
    assert plan.groups == {"train": 7, "val": 2, "test": 1}
    assert plan.facts()["parts"] == {"train": 21, "val": 6, "test": 3}


def test_grouped_says_what_its_column_lacks() -> None:
    assert (
        "no column video; its columns are x"
        in _problem(_Table(9, {"x": [0] * 9}), mode="grouped", group_column="video")["message"]
    )
    assert _problem(_Table(3, {"v": [1, None, 2]}), mode="grouped", group_column="v")["message"].startswith(
        "Row 1 has no value"
    )
    assert (
        "2 groups: too few for 3 parts"
        in _problem(_Table(4, {"v": [1, 1, 2, 2]}), mode="grouped", group_column="v")["message"]
    )


def test_a_weighted_subset_keeps_count_of_the_weighted_rows() -> None:
    weights = [1.0] * 8 + [0.0] * 2
    plan = split.plan_split(_Table(10, weights=weights), _request(mode="weighted_subset", keep_count=5))
    ((name, keep),) = plan.revisions
    assert name == "weighted_subset_5" and keep.sum() == 5 and not keep[8:].any()
    assert plan.facts() == {"rows": 10, "weighted rows": 8, "parts": {"weighted_subset_5": 5}}
    assert _problem(_Table(10, weights=weights), mode="weighted_subset", keep_count=9)["field"] == "keep_count"


def test_a_weight_sweep_nests_and_takes_the_weighted_rows_first() -> None:
    weights = [0.0] * 5 + [1.0] * 5
    plan = split.plan_split(_Table(10, weights=weights), _request(mode="binary_sweep", counts=[8, 3], table_name="sel"))
    (small_name, small), (large_name, large) = plan.revisions
    assert (small_name, large_name) == ("sel_3", "sel_8")
    assert not (small & ~large).any(), "the smaller revision is inside the larger one"
    assert large[5:].all(), "the weighted rows come first"
    assert _problem(_Table(10, weights=weights), mode="binary_sweep", counts=[11])["field"] == "counts"


# ── The job ──────────────────────────────────────────────────────────────────────────────────────────────


def _fake_tlc(monkeypatch: pytest.MonkeyPatch, table: _Table) -> dict[str, Any]:
    written: dict[str, Any] = {}

    class EditedTable:
        @staticmethod
        def indices_to_run(indices: list[int]) -> list[int]:
            return list(indices)

        def __init__(self, **kwargs: Any) -> None:
            self.url = kwargs["url"]
            written[str(self.url)] = kwargs

        def ensure_fully_defined(self) -> None:
            pass

        def write_to_url(self) -> None:
            pass

    fake = types.ModuleType("tlc")
    fake.Table = types.SimpleNamespace(from_url=lambda url: table)  # type: ignore[attr-defined]
    fake.schemas = types.SimpleNamespace(SampleWeightSchema=lambda default_value: ("weight", default_value))  # type: ignore[attr-defined]
    edited = types.ModuleType("tlc._core.objects.tables.from_table.edited_table")
    edited.EditedTable = EditedTable  # type: ignore[attr-defined]
    for name in ("tlc._core", "tlc._core.objects", "tlc._core.objects.tables", "tlc._core.objects.tables.from_table"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "tlc", fake)
    monkeypatch.setitem(sys.modules, edited.__name__, edited)
    return written


def _run(tmp_path: Path, body: dict[str, Any]) -> list[dict[str, Any]]:
    job = _Worker(splitter.SplitterPlugin(), "splitter", tmp_path / "state").start_job("j1", dict(body))
    assert job.wait(10)
    events = []
    while not job.events.empty():
        events.append(job.events.get_nowait())
    return events


def test_a_split_job_reports_its_tables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    table = _Table(105)
    _fake_tlc(monkeypatch, table)
    events = _run(tmp_path, {"table_url": URL, "project_name": "p"})
    assert events[-1]["event"] == "done"
    outputs = {e["name"]: e["value"] for e in events if e["event"] == "output"}
    assert outputs["title"] == "d/initial · 70/20/10"
    assert outputs["request"]["mode"] == "random" and "project_name" not in outputs["request"]
    assert [(s["name"], s["rows"]) for s in outputs["splits"]] == [("train", 74), ("val", 21), ("test", 10)]
    assert outputs["summary"] == {
        "message": "Split 105 rows into train: 74 rows, val: 21 rows, test: 10 rows.",
        "details": {"source rows": 105},
    }
    assert {len(rows) for rows in table.kept.values()} == {74, 21, 10}
    assert [e["run_url"] for e in events if e["event"] == "result"] == ["s3://b/projects/p/datasets/d/tables/train"]


def test_a_request_split_refuses_fails_the_job_with_its_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    table = _Table(105)
    _fake_tlc(monkeypatch, table)
    terminal = _run(tmp_path, {"table_url": URL, "train_pct": 80, "val_pct": 30, "test_pct": 0})[-1]
    assert terminal == {
        "event": "error",
        "message": "Train, validation and test add up to 110%, not 100%",
        "job_id": "j1",
    }
    assert table.kept == {}


def test_a_weight_revision_edits_only_the_weights_it_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    written = _fake_tlc(monkeypatch, _Table(6))
    events = _run(tmp_path, {"table_url": URL, "mode": "weighted_subset", "keep_count": 4})
    assert events[-1]["event"] == "done", events[-1]
    ((url, kwargs),) = written.items()
    assert url.endswith("/weighted_subset_4")
    runs = kwargs["edits"]["weight"]["runs_and_values"]
    assert runs[:2] == [list(range(6)), 1.0], "a new weight column starts every row at 1"
    assert runs[3] == 0.0 and len(runs[2]) == 2, "two rows left out"
    assert kwargs["override_table_rows_schema"] == {"values": {"weight": ("weight", 1.0)}}


# ── The tool and the page ────────────────────────────────────────────────────────────────────────────────


def test_the_tool_file_is_the_request_model() -> None:
    assert stale_tools(PLUGIN_DIR) is None


def test_the_pages_fields_are_the_requests_fields_and_start_from_it() -> None:
    names = set(re.findall(r'\bname="([a-z_]+)"', UI))
    assert names == set(SplitRequest.model_fields)
    # Defaults and ranges are the model's: the runtime gives them to the fields (PAGE_START).
    for tag in re.findall(r"<(?:input|select)\b[^>]*>", UI, re.S):
        assert not re.search(r'\s(value|min|max|maxlength)="', tag), tag
    assert " selected" not in UI
    modes = re.findall(r'<option value="([a-z_]+)"', UI)
    assert modes == list(SplitRequest.model_fields["mode"].annotation.__args__)


def test_the_page_lists_its_jobs_under_the_form() -> None:
    assert UI.index('id="splitter-submit-btn"') < UI.index('<tlc-job-list heading="Split table jobs">')
    assert UI.index("</tlc-job-list>") < UI.index('<details class="plugin-help">')


def page_start() -> dict[str, dict[str, str]]:
    """The fields as the runtime starts them from the request model: value, min and max, by element id."""
    properties = SplitRequest.model_json_schema()["properties"]
    start: dict[str, dict[str, str]] = {}
    for field_id, name in [
        ("splitter-train-slider", "train_pct"),
        ("splitter-val-slider", "val_pct"),
        ("splitter-test-slider", "test_pct"),
        ("splitter-seed", "seed"),
        ("splitter-mode", "mode"),
    ]:
        keys = {"value": "default", "min": "minimum", "max": "maximum"}
        start[field_id] = {attr: str(properties[name][key]) for attr, key in keys.items() if key in properties[name]}
    return start


# The page's script with a stub DOM and PLUGIN_API, whose state.check the harness answers as the runtime would (a
# verdict for the fields as they are); its fields as the runtime starts them (page_start(), the third argument).
PAGE_HARNESS = r"""
const vm = require('node:vm');
const fs = require('node:fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.slice(html.indexOf('<script>') + 8, html.indexOf('</script>'));
const init = JSON.parse(process.argv[3]);
const els = {};
function el(id) {
  return els[id] || (els[id] = {id, value: '', textContent: '', title: '', disabled: false, style: {}, ...init[id],
    innerHTML: '', classList: {toggle() {}}, listeners: {}, invalid: false, checkValidity() { return !this.invalid; },
    getAttribute() { return null; }, selectedOptions: [{getAttribute() { return ''; }}],
    addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
    querySelectorAll() { return []; }});
}
function fire(id, type) { (el(id).listeners[type] || []).forEach(fn => fn({})); }
const started = [], toasts = [];
let answer = () => new Promise(() => {});
let hear = null;
const ready = {ok: true, facts: {rows: 105, parts: {train: 74, val: 21, test: 10}}};
const values = () => ({table_url: el('splitter-table-url').value, mode: el('splitter-mode').value,
  train_pct: +el('splitter-train-slider').value, val_pct: +el('splitter-val-slider').value,
  test_pct: +el('splitter-test-slider').value, seed: +el('splitter-seed').value});
const ctx = {
  document: {getElementById: el}, URLSearchParams, console,
};
ctx.window = {location: {search: ''}, PLUGIN_API: {
  context: {projectName: ''},
  showToast: (message, kind) => toasts.push([message, kind]),
  state: {
    values,
    check(onVerdict) { hear = onVerdict; onVerdict(null); return () => {}; },
    start() { started.push(values()); return answer(); },
  },
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const tick = () => new Promise(resolve => setImmediate(resolve));
const button = el('splitter-submit-btn');
(async () => {
  const seen = {};
  seen.blocked = [button.disabled, el('splitter-submit-why').textContent];
  el('splitter-table-url').value = 's3://b/projects/p/datasets/d/tables/initial/';
  fire('splitter-form', 'input');
  hear(ready);
  seen.ready = [button.disabled, el('splitter-train-rows').textContent, el('splitter-facts').textContent];
  const stratify = 'Split: The table has no categorical label column to stratify by: choose random';
  el('splitter-mode').value = 'stratified';
  fire('splitter-form', 'change');
  hear(null);
  seen.waiting = [button.disabled, el('splitter-train-rows').textContent];
  hear({ok: false, problems: [{field: 'mode', message: '…'}], text: stratify});
  seen.refused = [button.disabled, el('splitter-submit-why').textContent];
  el('splitter-mode').value = 'random';
  fire('splitter-form', 'change');
  hear(ready);
  let release;
  answer = () => new Promise(resolve => { release = resolve; });
  fire('splitter-submit-btn', 'click');
  seen.while = button.disabled;
  seen.body = started[0];
  release({job_id: 'j1', status: 'queued'});
  await tick(); await tick();
  seen.after = [button.disabled, toasts.length];
  answer = () => Promise.reject(new Error('train_pct: too high'));
  fire('splitter-submit-btn', 'click');
  await tick(); await tick(); await tick();
  seen.toast = toasts[0];
  process.stdout.write(JSON.stringify(seen));
})();
"""


@needs_node
def test_the_page_shows_the_checks_answer_and_starts_its_fields(tmp_path: Path) -> None:
    harness = tmp_path / "page.cjs"
    harness.write_text(PAGE_HARNESS, encoding="utf-8")
    done = subprocess.run(
        ["node", str(harness), str(PLUGIN_DIR / "ui.html"), json.dumps(page_start())],
        check=True,
        capture_output=True,
        text=True,
    )
    seen = json.loads(done.stdout)
    assert seen["blocked"] == [True, "Choose a table to enable Split Table."]
    assert seen["ready"] == [False, "74 rows", "The table has 105 rows."]
    assert seen["waiting"] == [False, ""], "no verdict for the fields as they are: no facts, the job checks"
    assert seen["refused"] == [True, "Split: The table has no categorical label column to stratify by: choose random"]
    assert seen["while"] is True, "one click, one split"
    url = "s3://b/projects/p/datasets/d/tables/initial/"
    body = {"table_url": url, "mode": "random", "train_pct": 70, "val_pct": 20, "test_pct": 10, "seed": 42}
    assert seen["body"] == body, "the run body is the page's fields, nothing else"
    assert seen["after"] == [False, 0]
    assert seen["toast"] == ["train_pct: too high", "error"]
