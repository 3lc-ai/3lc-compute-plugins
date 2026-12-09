# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split: one request model for its page, its job and its MCP tool; the check says what a split makes."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
splitter = pytest.importorskip("tlc_plugin_splitter")
np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

from tlc_plugin_sdk.harness import PluginHarness, request_page_problems  # noqa: E402
from tlc_plugin_sdk.page_harness import open_page  # noqa: E402
from tlc_plugin_sdk.request import RequestProblems, validate_request  # noqa: E402
from tlc_plugin_sdk.shared import labels as sdk_labels  # noqa: E402

from tlc_plugin_splitter import split  # noqa: E402
from tlc_plugin_splitter.request import SplitRequest  # noqa: E402

PLUGIN_DIR = Path(splitter.__file__).parent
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
    request = _request(mode="binary_sweep", counts="100, 500 1000", table_name=" sel ")
    assert (request.counts, request.table_name) == ([100, 500, 1000], "sel")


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


@pytest.fixture
def browser() -> Iterator[Any]:
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch()
        yield browser
        browser.close()


# What the page shows of a split: each part's rows beside its slider, the facts line, and the mode's fields.
SHOWN = """() => ({
  rows: ['train', 'val', 'test'].map(name => document.getElementById('splitter-' + name + '-rows').textContent),
  facts: document.getElementById('splitter-facts').textContent,
  help: document.getElementById('splitter-mode-help').textContent,
  fields: [...document.querySelectorAll('[data-modes]')].filter(el => el.style.display !== 'none')
    .map(el => el.querySelector('[name]').name),
  percents: ['train', 'val', 'test'].map(name => +document.getElementById('splitter-' + name + '-slider').value),
  bar: document.getElementById('splitter-bar-train').textContent,
})"""


def test_the_page_shows_what_a_split_would_make_and_starts_it(browser: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(105, weights=[1.0] * 100 + [0.0] * 5))
    monkeypatch.setattr(sdk_labels, "find_label_column", lambda table: None)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(browser, harness) as page:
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
