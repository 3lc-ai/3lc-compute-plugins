# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split: one request model for its page, its job and its MCP tool; the check says what a split makes."""

from __future__ import annotations

import sys
import threading
import types
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
splitter = pytest.importorskip("tlc_plugin_splitter")
np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

from tlc_plugin_sdk import JobContext  # noqa: E402
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems  # noqa: E402
from tlc_plugin_sdk.page_harness import open_page  # noqa: E402
from tlc_plugin_sdk.request import RequestProblems, validate_request  # noqa: E402
from tlc_plugin_sdk.shared import labels as sdk_labels  # noqa: E402

from tlc_plugin_splitter import split  # noqa: E402
from tlc_plugin_splitter.request import FIELD_MODES, MODES, SplitRequest  # noqa: E402

PLUGIN_DIR = Path(splitter.__file__).parent
URL = "s3://b/projects/p/datasets/d/tables/initial"
TABLES = "s3://b/projects/p/datasets/d/tables/"
TRY_AGAIN = "try again, and see the Compute Service's log if it fails again"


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
    request = _request(mode="binary_sweep", counts="100, 500 1000", table_name=" sel ")
    assert (request.counts, request.table_name) == ([100, 500, 1000], "sel")


@pytest.mark.parametrize(
    ("fields", "field", "message"),
    [
        ({"mode": "weighted_subset"}, "keep_count", "Give a number of rows"),
        ({"mode": "binary_sweep"}, "counts", "Give at least one number of rows to weight"),
        ({"mode": "binary_sweep", "counts": [5, 5]}, "counts", "Give different numbers, each 1 or more"),
        ({"mode": "binary_sweep", "counts": [5, 0]}, "counts", "Give different numbers, each 1 or more"),
        ({"mode": "binary_sweep", "counts": "10, abc"}, "counts", "Give whole numbers; abc is not one"),
        ({"mode": "binary_sweep", "counts": list(range(1, 52))}, "counts", "Give 50 numbers or fewer"),
        ({"mode": "binary_sweep", "counts": [5], "table_name": "a/b"}, "table_name", "Give one name, not a path"),
    ],
)
def test_each_mode_asks_for_its_own_fields_by_name(fields: dict[str, Any], field: str, message: str) -> None:
    with pytest.raises(RequestProblems) as caught:
        validate_request(SplitRequest, {"table_url": URL, **fields})
    assert caught.value.problems == [{"field": field, "message": message}]


def test_a_field_another_mode_uses_is_ignored() -> None:
    left = {"keep_count": 0, "counts": "abc", "table_name": "a/b", "group_column": "video"}
    assert _request(mode="random", **left) == _request(), "the page sends every field: another mode's aren't this one's"
    assert _request(mode="weighted_subset", keep_count=40, train_pct=99).train_pct == 70
    kept = _request(mode="weighted_subset", keep_count=40, table_name="sub")
    assert (kept.keep_count, kept.table_name) == (40, "sub")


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
    assert plan.facts() == {
        "rows": 10,
        "weighted rows": 8,
        "parts": {"weighted_subset_5": 5},
        "table name": "weighted_subset_5",
    }
    named = split.plan_split(
        _Table(10, weights=weights), _request(mode="weighted_subset", keep_count=5, table_name="s")
    )
    assert named.facts()["table name"] == "s"
    assert _problem(_Table(10, weights=weights), mode="weighted_subset", keep_count=9)["field"] == "keep_count"


def test_a_weight_sweep_nests_and_takes_the_weighted_rows_first() -> None:
    weights = [0.0] * 5 + [1.0] * 5
    plan = split.plan_split(_Table(10, weights=weights), _request(mode="binary_sweep", counts=[8, 3], table_name="sel"))
    (small_name, small), (large_name, large) = plan.revisions
    assert (small_name, large_name) == ("sel_3", "sel_8")
    assert not (small & ~large).any(), "the smaller revision is inside the larger one"
    assert large[5:].all(), "the weighted rows come first"
    assert plan.facts()["table names start with"] == "sel"
    plain = split.plan_split(_Table(10, weights=weights), _request(mode="binary_sweep", counts=[8, 3]))
    assert (plain.planned, plain.facts()["table names start with"]) == (
        ["binary_selection_3", "binary_selection_8"],
        "binary_selection",
    )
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


def _run(body: dict[str, Any]) -> list[dict[str, Any]]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        return harness.run_job(body)


def test_a_split_job_reports_its_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _Table(105)
    _fake_tlc(monkeypatch, table)
    events = _run({"table_url": URL, "project_name": "p"})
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


def _outputs(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {e["name"]: e["value"] for e in events if e["event"] == "output"}


def test_a_table_that_cant_be_written_fails_the_job_with_a_sentence_and_keeps_those_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _Table(105)
    _fake_tlc(monkeypatch, table)
    write = table.delete_rows

    def delete_rows(remove: list[int], table_name: str, description: str) -> Any:
        if table_name == "val":
            msg = "Access denied: s3://b/projects/p/datasets/d/tables/val"
            raise OSError(msg)
        return write(remove, table_name, description)

    table.delete_rows = delete_rows  # type: ignore[method-assign]
    events = _run({"table_url": URL})
    assert events[-1] == {"event": "error", "message": f"val could not be written: {TRY_AGAIN}", "job_id": "job-1"}
    outputs = _outputs(events)
    assert [s["name"] for s in outputs["splits"]] == ["train"]
    assert outputs["summary"]["message"] == "Made 1 of 3 tables: train (74 rows). val failed."
    assert [e["run_url"] for e in events if e["event"] == "result"] == [TABLES + "train"], "Open, for what was made"


def test_a_weight_revision_that_cant_be_written_fails_the_job_with_a_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(6))

    def refuse(self: Any) -> None:
        msg = "Access denied"
        raise OSError(msg)

    monkeypatch.setattr(
        sys.modules["tlc._core.objects.tables.from_table.edited_table"].EditedTable, "write_to_url", refuse
    )
    events = _run({"table_url": URL, "mode": "weighted_subset", "keep_count": 4})
    assert events[-1]["message"] == f"weighted_subset_4 could not be written: {TRY_AGAIN}"
    assert "summary" not in _outputs(events), "nothing was made"


def _stopped_while_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, write: int
) -> tuple[_Table, list[dict[str, Any]]]:
    """Run a split of 105 rows into three parts whose Stop comes while it writes its ``write``-th (0: before any)."""
    table = _Table(105)
    _fake_tlc(monkeypatch, table)
    cancel = threading.Event()
    if write == 0:
        cancel.set()
    original = table.delete_rows

    def delete_rows(remove: list[int], table_name: str, description: str) -> Any:
        if len(table.kept) + 1 == write:
            cancel.set()
        return original(remove, table_name, description)

    table.delete_rows = delete_rows  # type: ignore[method-assign]
    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", {}, tmp_path, sink=events.append, cancel_event=cancel)
    ctx.request = _request()
    splitter.SplitterPlugin().run_job(ctx)
    return table, events


def test_a_split_stopped_before_its_first_table_makes_and_says_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    table, events = _stopped_while_writing(monkeypatch, tmp_path, 0)
    assert table.kept == {}
    assert not any(e["event"] in {"result", "output"} for e in events)


def test_a_split_stopped_between_tables_says_which_it_made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    table, events = _stopped_while_writing(monkeypatch, tmp_path, 1)
    assert list(table.kept) == ["train"]
    outputs = _outputs(events)
    assert [s["name"] for s in outputs["splits"]] == ["train"]
    assert outputs["summary"]["message"] == "Made 1 of 3 tables: train (74 rows). The split was stopped."
    assert [e["run_url"] for e in events if e["event"] == "result"] == [TABLES + "train"]


def test_a_split_stopped_during_its_last_table_is_too_late(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    table, events = _stopped_while_writing(monkeypatch, tmp_path, 3)
    assert list(table.kept) == ["train", "val", "test"]
    assert _outputs(events)["summary"]["message"] == (
        "The split finished before it could be stopped. "
        "Split 105 rows into train: 74 rows, val: 21 rows, test: 10 rows."
    )


def test_a_request_split_refuses_fails_the_job_with_its_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _Table(105)
    _fake_tlc(monkeypatch, table)
    terminal = _run({"table_url": URL, "train_pct": 80, "val_pct": 30, "test_pct": 0})[-1]
    assert terminal == {
        "event": "error",
        "message": "Train, validation and test add up to 110%, not 100%",
        "job_id": "job-1",
    }
    assert table.kept == {}


def test_a_weight_revision_edits_only_the_weights_it_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _Table(6))
    events = _run({"table_url": URL, "mode": "weighted_subset", "keep_count": 4})
    assert events[-1]["event"] == "done", events[-1]
    ((url, kwargs),) = written.items()
    assert url.endswith("/weighted_subset_4")
    runs = kwargs["edits"]["weight"]["runs_and_values"]
    assert runs[:2] == [list(range(6)), 1.0], "a new weight column starts every row at 1"
    assert runs[3] == 0.0 and len(runs[2]) == 2, "two rows left out"
    assert kwargs["override_table_rows_schema"] == {"values": {"weight": ("weight", 1.0)}}


# ── The tool and the page ────────────────────────────────────────────────────────────────────────────────


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_lists_its_jobs_under_the_form() -> None:
    page = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
    assert page.index("data-start") < page.index('<tlc-job-list heading="Split table jobs">')
    assert page.index("</tlc-job-list>") < page.index('<details class="plugin-help">')


class _FieldModes(HTMLParser):
    """Each named field of the page, and the modes of the ``data-modes`` element around it (``None``: every mode)."""

    FIELDS = frozenset({"input", "select", "textarea", "tlc-table-field"})

    def __init__(self) -> None:
        super().__init__()
        self.open: list[tuple[str, str | None]] = []
        self.fields: dict[str, frozenset[str] | None] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        named = dict(attrs)
        if tag in self.FIELDS and named.get("name"):
            modes = next((modes for _, modes in reversed(self.open) if modes), None)
            self.fields[str(named["name"])] = frozenset(modes.split()) if modes else None
        if tag != "input":
            self.open.append((tag, named.get("data-modes")))

    def handle_endtag(self, tag: str) -> None:
        while self.open and self.open.pop()[0] != tag:
            pass


def test_the_page_shows_each_field_in_the_modes_the_model_gives_it() -> None:
    page = _FieldModes()
    page.feed((PLUGIN_DIR / "ui.html").read_text(encoding="utf-8"))
    assert page.fields == {name: FIELD_MODES.get(name) for name in SplitRequest.model_fields}


def _modes_named(description: str) -> frozenset[str]:
    """The modes a field's description names, for the tool: a clause (the text between "; ") whose head, before
    ": ", is a comma-separated list of modes and nothing else. "The random seed: …" names none."""
    named: set[str] = set()
    for clause in description.split("; "):
        head, colon, _ = clause.partition(": ")
        modes = [mode.strip() for mode in head.split(",")]
        if colon and all(mode in MODES for mode in modes):
            named.update(modes)
    return frozenset(named)


def test_each_fields_description_names_the_modes_that_use_it() -> None:
    for name, info in SplitRequest.model_fields.items():
        assert _modes_named(info.description or "") == FIELD_MODES.get(name, frozenset()), name


# What the page shows of a split: each part's rows beside its slider, the facts line, and the mode's fields.
SHOWN = """() => ({
  rows: ['train', 'val', 'test'].map(name => document.getElementById('splitter-' + name + '-rows').textContent),
  facts: document.getElementById('splitter-facts').textContent,
  help: document.getElementById('splitter-mode-help').textContent,
  fields: [...document.querySelectorAll('[data-modes]')].filter(el => el.style.display !== 'none')
    .map(el => el.querySelector('[name]').name),
  percents: ['train', 'val', 'test'].map(name => +document.getElementById('splitter-' + name + '-slider').value),
  bar: document.getElementById('splitter-bar-train').textContent,
  name: document.getElementById('splitter-table-name').placeholder,
})"""
FACTS = "() => document.getElementById('splitter-facts').textContent"
# What was drawn from the check, its height and the room it keeps (its inline min-height), and the top of the start
# button below it: the facts line, or a part's row count.
ROOM = """id => ({
  height: document.getElementById(id).offsetHeight,
  kept: document.getElementById(id).style.minHeight,
  below: document.querySelector('[data-start]').getBoundingClientRect().top,
})"""
REFUSED = "field => document.querySelector('[data-start]').title.startsWith(field + ':')"
WEIGHTED = [1.0] * 100 + [0.0] * 5


def test_the_page_shows_what_a_split_would_make_and_starts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(105, weights=[1.0] * 100 + [0.0] * 5))
    monkeypatch.setattr(sdk_labels, "find_label_column", lambda table: None)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function("() => document.querySelector('[data-start]').disabled")
        assert page.start_button()[2] == "Choose a table to enable Split Table."
        shown = page.frame.evaluate(SHOWN)
        assert (shown["percents"], shown["bar"], shown["facts"]) == ([70, 20, 10], "70%", "")
        assert shown["fields"] == ["train_pct"], "the ratio; the other modes' fields are away"

        page.set("#splitter-table-url", URL)
        page.frame.wait_for_function("() => document.getElementById('splitter-facts').textContent")
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["74 rows", "21 rows", "10 rows"]
        assert shown["facts"] == "The table has 105 rows."

        page.set("#splitter-mode", "stratified")
        page.frame.wait_for_function("() => document.querySelector('[data-start]').disabled")
        refused = "Split: The table has no categorical label column to stratify by: choose random"
        assert page.start_button() == (True, refused, refused)
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["facts"]) == (["", "", ""], ""), "no facts of a split that can't be made"
        assert shown["help"].startswith("Each part gets the same class shares")

        page.set("#splitter-mode", "weighted_subset")
        page.set("#splitter-keep-count", "40")
        page.frame.wait_for_function("() => document.getElementById('splitter-facts').textContent")
        shown = page.frame.evaluate(SHOWN)
        assert shown["fields"] == ["keep_count", "table_name"]
        assert shown["facts"] == "The table has 105 rows. 100 rows weighted. Makes weighted_subset_40: 40 rows."
        assert shown["name"] == "weighted_subset_40", "the empty name field shows the name the check found"

        page.set("#splitter-mode", "random")
        page.set("#splitter-test-slider", "0")
        assert page.frame.evaluate(SHOWN)["percents"] == [70, 30, 0], "validation takes what test gives up"
        page.set("#splitter-train-slider", "1")
        assert page.frame.evaluate(SHOWN)["percents"] == [1, 98, 1], "each within its range, and 100 together"
        page.set("#splitter-train-slider", "80")
        page.frame.wait_for_function("() => document.getElementById('splitter-train-rows').textContent === '84 rows'")
        page.frame.click("[data-start]")
        page.frame.wait_for_function("() => !document.querySelector('[data-start]').disabled")
        assert page.started() == [
            {
                "table_url": URL,
                "mode": "random",
                "group_column": "",
                "keep_count": 40,
                "counts": "",
                "table_name": "",
                "train_pct": 80,
                "val_pct": 19,
                "test_pct": 1,
                "seed": 42,
            }
        ], "the run body is the page's fields, nothing else"
        assert page.errors == []


def test_a_refusal_names_its_field_and_the_name_field_shows_the_names(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(105, weights=WEIGHTED))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#splitter-table-url", URL)
        page.set("#splitter-mode", "weighted_subset")
        page.frame.wait_for_function(REFUSED, arg="Rows to Keep")
        assert page.start_button()[2] == "Rows to Keep: Give a number of rows"
        assert page.frame.evaluate(SHOWN)["name"] == "(Named from the mode)", "no check holds"

        page.set("#splitter-mode", "binary_sweep")
        page.set("#splitter-counts", "60, 10, 20, 30, 40, 50")
        page.frame.wait_for_function("() => document.getElementById('splitter-facts').textContent.includes('Makes')")
        shown = page.frame.evaluate(SHOWN)
        assert shown["facts"] == (
            "The table has 105 rows. 100 rows weighted. Makes 6 revisions, binary_selection_10 to binary_selection_60."
        )
        assert shown["name"] == "binary_selection"
        page.set("#splitter-table-url", "")
        assert page.frame.evaluate(SHOWN)["name"] == "(Named from the mode)"
        assert page.errors == []


def test_a_value_left_in_another_modes_field_doesnt_hold_up_a_split(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(105, weights=WEIGHTED))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#splitter-table-url", URL)
        page.set("#splitter-mode", "binary_sweep")
        page.set("#splitter-counts", "abc")
        page.frame.wait_for_function(REFUSED, arg="Counts")
        page.set("#splitter-mode", "weighted_subset")
        page.set("#splitter-keep-count", "0")
        page.set("#splitter-table-name", "a/b")
        page.frame.wait_for_function("() => document.querySelector('[data-start]').disabled")
        page.set("#splitter-mode", "random")
        page.frame.wait_for_function("() => !document.querySelector('[data-start]').disabled")
        assert page.start_button() == (False, "", "")
        assert page.frame.evaluate(FACTS) == "The table has 105 rows."
        assert page.errors == []


def test_the_facts_line_keeps_its_room_while_counts_are_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(105, weights=WEIGHTED))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        one_line = page.frame.evaluate(ROOM, "splitter-facts")["height"]
        page.set("#splitter-table-url", URL)
        page.set("#splitter-mode", "binary_sweep")
        page.set("#splitter-counts", "10, 20, 30, 40, 50, 60")
        page.frame.wait_for_function("() => document.getElementById('splitter-facts').textContent.includes('Makes')")
        room = page.frame.evaluate(ROOM, "splitter-facts")
        assert room["height"] > one_line, "the line wraps in the harness's 300px frame"

        page.set("#splitter-counts", "10, 20, 30, 40, 50, 60, 6")
        asking = page.frame.evaluate(ROOM, "splitter-facts")
        assert page.frame.evaluate(FACTS) == ""
        assert (asking["height"], asking["below"]) == (room["height"], room["below"]), "while the check is asked"
        page.frame.wait_for_function("() => document.getElementById('splitter-facts').textContent.includes('_6 ')")
        room = page.frame.evaluate(ROOM, "splitter-facts")
        assert room["kept"] == "", "the check answered: the room is the line's own"

        page.set("#splitter-counts", "10, 20, 30, 40, 50, 60, 60")
        page.frame.wait_for_function(REFUSED, arg="Counts")
        refused = page.frame.evaluate(ROOM, "splitter-facts")
        assert (refused["height"], refused["below"]) == (room["height"], room["below"]), "through a refusal on the way"

        page.set("#splitter-table-url", "")
        assert page.frame.evaluate(ROOM, "splitter-facts")["kept"] == "", "no table is never checked: no room kept"
        assert page.errors == []


def test_a_parts_row_count_keeps_its_room(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(30, {"video": [i // 3 for i in range(30)]}))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#splitter-table-url", URL)
        page.set("#splitter-mode", "grouped")
        page.set("#splitter-group-column", "video")
        page.frame.wait_for_function("() => document.getElementById('splitter-train-rows').textContent.includes(',')")
        room = page.frame.evaluate(ROOM, "splitter-train-rows")
        percent = page.frame.evaluate("() => document.getElementById('splitter-train-pct').offsetHeight")
        assert room["height"] > percent, "'21 rows, 7 groups' wraps in its column"

        page.set("#splitter-train-slider", "60")
        asking = page.frame.evaluate(ROOM, "splitter-train-rows")
        assert (asking["height"], asking["below"]) == (room["height"], room["below"]), "at a slider step"
        page.frame.wait_for_function("() => document.getElementById('splitter-train-rows').textContent.includes(',')")
        room = page.frame.evaluate(ROOM, "splitter-train-rows")

        page.set("#splitter-group-column", "vide")
        page.frame.wait_for_function(REFUSED, arg="Group Column")
        refused = page.frame.evaluate(ROOM, "splitter-train-rows")
        assert (refused["height"], refused["below"]) == (room["height"], room["below"]), "at a refused keystroke"
        assert page.errors == []


def test_the_bar_lines_up_with_the_sliders(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(105))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.hub.evaluate("() => { document.querySelector('iframe').style.width = '900px'; }")
        edges = page.frame.evaluate("""() => {
          const bar = document.querySelector('.splitter-bar-wrap').getBoundingClientRect();
          const slider = document.getElementById('splitter-train-slider'), style = getComputedStyle(slider);
          const box = slider.getBoundingClientRect();
          const left = box.left - parseFloat(style.marginLeft), right = box.right + parseFloat(style.marginRight);
          return [bar.left, bar.right, left, right];
        }""")
        assert edges[:2] == edges[2:]
