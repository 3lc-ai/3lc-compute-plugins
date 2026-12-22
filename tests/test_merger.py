# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Merge: one request model for its page, its job and its MCP tool; the check says what a merge makes."""

from __future__ import annotations

import sys
import threading
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
merger = pytest.importorskip("tlc_plugin_merger")

from tlc_plugin_sdk import JobContext  # noqa: E402
from tlc_plugin_sdk.harness import PluginHarness  # noqa: E402
from tlc_plugin_sdk.request import RequestProblems, validate_request  # noqa: E402

from tlc_plugin_merger import merge  # noqa: E402
from tlc_plugin_merger.request import MIN_TABLES, MergeRequest  # noqa: E402

PLUGIN_DIR = Path(merger.__file__).parent
TABLES = "s3://b/projects/p/datasets/d/tables/"
A, B, C, D, E = (TABLES + name for name in "abcde")


class _Rows:
    """A table's rows schema: the kind of values each column holds, and whether the rows can be written."""

    def __init__(self, kinds: dict[str, str], writable: bool) -> None:
        self.values = kinds
        self.writable = writable


class _Table:
    """A table of some rows and columns, in a project's dataset; each column holds numbers unless ``kinds`` says."""

    def __init__(
        self,
        url: str,
        rows: int = 10,
        columns: tuple[str, ...] = ("image", "label"),
        dataset: str = "d",
        kinds: dict[str, str] | None = None,
        writable: bool = True,
    ) -> None:
        self.url = url
        self.rows = rows
        self.columns = list(columns)
        self.rows_schema = _Rows({column: (kinds or {}).get(column, "number") for column in columns}, writable)
        self.project_name = "p"
        self.dataset_name = dataset

    def __len__(self) -> int:
        return self.rows


def _unify_schemas(name: str, schemas: list[Any], **kwargs: Any) -> Any:
    """tlc's rule for a joined table's schema, on the fake's schemas: a column's kinds must be the same, and so must
    the rows' writable flag. As tlc does, the first schema it is given gets what was unified."""
    assert kwargs == {"strict": False, "try_superset_value_map": True}
    first = schemas[0]
    if not isinstance(first, _Rows):
        if len(set(schemas)) > 1:
            msg = f"Schema '{name}' has different value types"
            raise ValueError(msg)
        return first
    if len({schema.writable for schema in schemas}) > 1:
        msg = f"Schema '{name}' has different writable flags"
        raise ValueError(msg)
    first.values = {
        key: _unify_schemas(f"{name}.{key}", [schema.values[key] for schema in schemas], **kwargs)
        for key in first.values
    }
    return first


def _fake_tlc(monkeypatch: pytest.MonkeyPatch, *tables: _Table) -> dict[str, Any]:
    """Replace ``tlc`` with these tables (any other can't be opened); what ``join_tables`` was asked is returned."""
    joined: dict[str, Any] = {}
    by_url = {table.url: table for table in tables}

    def join_tables(tables: list[_Table], **kwargs: Any) -> Any:
        joined.update(kwargs, tables=[table.url for table in tables])
        place = f"s3://b/projects/{kwargs['project_name']}/datasets/{kwargs['dataset_name']}/tables/"
        return types.SimpleNamespace(url=place + kwargs["table_name"])

    fake = types.SimpleNamespace(
        Table=types.SimpleNamespace(from_url=lambda url: by_url[str(url)], join_tables=join_tables)
    )
    helper = types.SimpleNamespace(SchemaHelper=types.SimpleNamespace(_unify_schemas=_unify_schemas))
    monkeypatch.setitem(sys.modules, "tlc", fake)
    monkeypatch.setitem(sys.modules, "tlc.helpers", types.ModuleType("tlc.helpers"))
    monkeypatch.setitem(sys.modules, "tlc.helpers.schema_helper", helper)
    return joined


def _request(*urls: str, **fields: Any) -> MergeRequest:
    return MergeRequest.model_validate({"table_urls": list(urls or (A, B)), **fields})


def _refusal(request: MergeRequest) -> RequestProblems:
    with pytest.raises(RequestProblems) as caught:
        merge.plan_merge(request)
    return caught.value


def _problem(request: MergeRequest) -> dict[str, str]:
    (problem,) = _refusal(request).problems
    return problem


# ── The request ──────────────────────────────────────────────────────────────────────────────────────────


def test_a_request_is_its_tables_in_order() -> None:
    request = _request(C, A, B)
    assert (request.table_urls, request.dataset_name, request.table_name) == ([C, A, B], "", "")


@pytest.mark.parametrize(
    ("fields", "sentence"),
    [
        ({"table_urls": [A]}, "table_urls: Add another table to merge"),
        ({"table_urls": [A, " "]}, "table_urls: Every table needs a URL: remove the empty one"),
        ({"table_urls": [A, B], "table_name": "a/b"}, "table_name: A 3LC name cannot hold “/”; give a name without it"),
        (
            {"table_urls": [A, B], "dataset_name": ".."},
            "dataset_name: A 3LC name cannot hold “.”; give a name without it",
        ),
    ],
)
def test_a_request_that_cant_be_a_merge_says_what_to_do(fields: dict[str, Any], sentence: str) -> None:
    with pytest.raises(RequestProblems) as caught:
        validate_request(MergeRequest, fields)
    assert str(caught.value) == sentence


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    body = {"table_urls": [A, B], "project_name": "P", "title": "x", "run_target": {"target": "local"}, "_identity": {}}
    assert validate_request(MergeRequest, body) == _request()
    with pytest.raises(RequestProblems, match="merge_type"):
        validate_request(MergeRequest, {"table_urls": [A, B], "merge_type": "union"})


def test_the_name_is_the_one_given_or_made_from_the_tables() -> None:
    urls = [A, B, C, D, E]
    assert [_request(*urls[:n]).output_name() for n in (2, 3, 4, 5)] == [
        "a_b_merged",
        "a_b_c_merged",
        "a_and_3_more_merged",
        "a_and_4_more_merged",
    ]
    assert _request(table_name="both").output_name() == "both"
    assert _request("C:\\data\\t1", TABLES + "initial/").output_name() == "t1_initial_merged"


def test_the_title_names_the_new_table_and_how_many_go_into_it() -> None:
    assert _request().title() == "a_b_merged · 2 tables"
    assert _request(A, B, C, table_name="all").title() == "all · 3 tables"


# ── What a merge makes ───────────────────────────────────────────────────────────────────────────────────


def test_the_check_says_what_the_merge_makes(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A, 10), _Table(B, 5, columns=("label", "image")), _Table(C, 1, dataset="other"))
    assert merge.plan_merge(_request(B, A, C)).facts() == {
        "rows": 16,
        "columns": 2,
        "rows per table": [5, 10, 1],
        "project": "p",
        "dataset": "d",
        "table name": "b_a_c_merged",
    }
    plan = merge.plan_merge(_request(C, A, dataset_name="mine", table_name="both"))
    assert (plan.dataset, plan.name) == ("mine", "both")
    assert merge.plan_merge(_request(C, A)).dataset == "other", "the first table's dataset"


def test_a_table_that_cant_be_opened_is_named_by_its_position(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B, 5))
    refusal = _refusal(_request(A, C, B, D))
    assert refusal.problems == [
        {"field": "table_urls", "message": "Table 2 (c) can't be opened: remove it, or choose a table that exists"}
    ]
    assert refusal.facts == {"rows per table": [10, None, 5, None]}, "every table is opened before the refusal"


class _Unreadable(_Table):
    """A table that opens but whose columns can't be read."""

    @property
    def columns(self) -> list[str]:
        msg = "the schema can't be completed"
        raise OSError(msg)

    @columns.setter
    def columns(self, value: list[str]) -> None:
        pass


def test_a_table_whose_columns_cant_be_read_cant_be_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Unreadable(B))
    refusal = _refusal(_request())
    assert refusal.problems[0]["message"].startswith("Table 2 (b) can't be opened")
    assert refusal.facts == {"rows per table": [10, None]}


def test_each_listed_table_is_opened_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B))
    opened: list[str] = []
    table = sys.modules["tlc"].Table
    from_url = table.from_url
    monkeypatch.setattr(table, "from_url", lambda url: opened.append(str(url)) or from_url(url))
    assert merge.plan_merge(_request(A, B, A)).rows == [10, 10, 10]
    assert opened == [A, B]


def test_columns_that_are_not_in_every_table_are_named_with_the_tables_that_lack_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_tlc(
        monkeypatch,
        _Table(A, 1, columns=("x", "y", "z")),
        _Table(B, 2, columns=("x", "y", "z")),
        _Table(C, 3, columns=("x", "w", "y")),
        _Table(D, 4, columns=("y", "x")),
    )
    refusal = _refusal(_request(A, B, C, D))
    assert refusal.problems == [
        {
            "field": "table_urls",
            "message": "Choose tables with the same columns. These are not in every table: "
            "z (not in table 3, 4), w (not in table 1, 2, 4)",
        }
    ], "in the order the tables first name them"
    assert refusal.facts == {"rows per table": [1, 2, 3, 4]}
    assert refusal.page == {
        "columns not in every table": [
            {"column": "z", "not in table": [3, 4]},
            {"column": "w", "not in table": [1, 2, 4]},
        ],
    }, "for the page's grid, not the approval card: a wide table differs in many"


def test_a_refusal_names_a_few_columns_and_counts_the_rest_and_the_page_gets_them_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_tlc(monkeypatch, _Table(A, columns=tuple("abcdefgh")), _Table(B, columns=("a",)))
    refusal = _refusal(_request())
    assert refusal.problems[0]["message"].endswith("f (not in table 2), and 2 more")
    assert [c["column"] for c in refusal.page["columns not in every table"]] == list("bcdefgh")


def test_columns_of_one_name_and_another_kind_are_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B), _Table(C, 3, kinds={"label": "text"}))
    refusal = _refusal(_request(A, B, C))
    assert refusal.problems == [
        {
            "field": "table_urls",
            "message": "Choose tables whose columns hold the same kinds of values. These differ: label",
        }
    ]
    assert refusal.facts == {"rows per table": [10, 10, 3]}
    assert merge.plan_merge(_request(A, B)).rows == [10, 10]


def test_a_kinds_refusal_names_every_column_the_rule_refuses_a_few_and_counts_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    columns = tuple("abcdefgh")
    _fake_tlc(
        monkeypatch, _Table(A, columns=columns), _Table(B, columns=columns, kinds=dict.fromkeys("bcdefgh", "text"))
    )
    message = _problem(_request())["message"]
    assert (
        message == "Choose tables whose columns hold the same kinds of values. These differ: b, c, d, e, f, and 2 more"
    )


def test_rows_that_differ_as_a_whole_are_refused_without_a_column(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B, writable=False))
    assert _problem(_request())["message"] == "Choose tables whose columns hold the same kinds of values"


def test_the_check_leaves_the_tables_schemas_as_it_read_them(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B))
    first = sys.modules["tlc"].Table.from_url(A)
    read = first.rows_schema.values
    merge.plan_merge(_request())
    assert first.rows_schema.values is read, "tlc's rule writes into the first schema it is given"


def test_a_table_may_be_listed_more_than_once(monkeypatch: pytest.MonkeyPatch) -> None:
    joined = _fake_tlc(monkeypatch, _Table(A, 10), _Table(B, 5))
    events = _run({"table_urls": [A, B, A]})
    assert events[-1]["event"] == "done", events[-1]
    assert (joined["tables"], joined["table_name"]) == ([A, B, A], "a_b_a_merged")
    merged = next(e["value"] for e in events if e["event"] == "output" and e["name"] == "merged")
    assert merged["rows"] == 25


def test_a_first_table_in_no_dataset_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A, dataset=""), _Table(B, 5))
    refusal = _refusal(_request())
    assert refusal.problems[0]["message"].startswith("The first table is in no project's dataset")
    assert refusal.facts == {"rows per table": [10, 5]}
    assert merge.plan_merge(_request(B, A)).dataset == "d"


def test_the_check_answers_a_refusal_with_what_it_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B, 5, columns=("image",)))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        differ = harness.post("/check", json_body={"table_urls": [A, B]}).json()
        unopened = harness.post("/check", json_body={"table_urls": [A, C]}).json()
    assert differ["ok"] is False
    assert differ["facts"] == {"rows per table": [10, 5]}
    assert differ["page"] == {"columns not in every table": [{"column": "label", "not in table": [2]}]}
    assert unopened["facts"] == {"rows per table": [10, None]}


# ── The job ──────────────────────────────────────────────────────────────────────────────────────────────


def _run(body: dict[str, Any]) -> list[dict[str, Any]]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        return harness.run_job(body)


def test_a_merge_job_reports_its_table(monkeypatch: pytest.MonkeyPatch) -> None:
    joined = _fake_tlc(monkeypatch, _Table(A, 10), _Table(B, 5), _Table(C, 1))
    events = _run({"table_urls": [C, A, B], "project_name": "elsewhere", "project_root_url": "s3://root/"})
    assert events[-1]["event"] == "done", events[-1]
    table = "s3://b/projects/p/datasets/d/tables/c_a_b_merged"
    assert joined == {
        "tables": [C, A, B],
        "project_name": "p",
        "dataset_name": "d",
        "table_name": "c_a_b_merged",
        "root_url": "s3://root",
        "if_exists": "rename",
    }
    outputs = {e["name"]: e["value"] for e in events if e["event"] == "output"}
    assert outputs["title"] == "c_a_b_merged · 3 tables"
    assert outputs["request"] == {"table_urls": [C, A, B], "dataset_name": "", "table_name": ""}
    assert outputs["merged"] == {"name": "c_a_b_merged", "url": table, "rows": 16}
    assert outputs["summary"] == {
        "message": "Merged 3 tables into 'c_a_b_merged': 16 rows.",
        "details": {"tables": 3, "columns": 2},
    }
    assert [e["run_url"] for e in events if e["event"] == "result"] == [table]


def test_a_request_merge_refuses_fails_the_job_with_its_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    joined = _fake_tlc(monkeypatch, _Table(A), _Table(B, columns=("image",)))
    assert _run({"table_urls": [A]})[-1] == {
        "event": "error",
        "message": "table_urls: Add another table to merge",
        "job_id": "job-1",
    }
    refused = "table_urls: Choose tables with the same columns. These are not in every table: label (not in table 2)"
    assert _run({"table_urls": [A, B]})[-1]["message"] == refused
    assert joined == {}


def test_columns_of_another_kind_fail_the_job_before_it_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    joined = _fake_tlc(monkeypatch, _Table(A), _Table(B, kinds={"label": "text"}))
    terminal = _run({"table_urls": [A, B]})[-1]
    assert terminal["event"] == "error"
    assert terminal["message"] == (
        "table_urls: Choose tables whose columns hold the same kinds of values. These differ: label"
    )
    assert joined == {}


@pytest.mark.parametrize(
    ("error", "why"),
    [
        (
            OSError("Connection reset by peer: s3://b/secret"),
            "try again, and see the Compute Service's log if it fails again",
        ),
        (
            PermissionError("file write_string failed: Permission denied"),
            "the dataset d of p can't be written to; give the machine the merge runs on write access there",
        ),
    ],
)
def test_a_write_that_fails_says_what_to_do_and_none_of_the_errors_text(
    monkeypatch: pytest.MonkeyPatch, error: Exception, why: str
) -> None:
    _fake_tlc(monkeypatch, _Table(A), _Table(B))

    def fail(tables: list[_Table], **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(sys.modules["tlc"].Table, "join_tables", fail)
    assert _run({"table_urls": [A, B]})[-1] == {
        "event": "error",
        "message": f"The tables could not be merged: {why}",
        "job_id": "job-1",
    }


def _stopped_during(monkeypatch: pytest.MonkeyPatch, step: str, tmp_path: Path) -> tuple[dict[str, Any], list[Any]]:
    """Run a merge whose Stop comes while the fake ``tlc`` runs ``step``; what was joined, and the job's events."""
    joined = _fake_tlc(monkeypatch, _Table(A), _Table(B))
    cancel = threading.Event()
    table = sys.modules["tlc"].Table
    original = getattr(table, step)

    def stopped(*args: Any, **kwargs: Any) -> Any:
        cancel.set()
        return original(*args, **kwargs)

    monkeypatch.setattr(table, step, stopped)
    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", {}, tmp_path, sink=events.append, cancel_event=cancel)
    ctx.request = _request()
    merger.MergePlugin().run_job(ctx)
    return joined, events


def test_a_stop_while_the_tables_are_opened_writes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    joined, events = _stopped_during(monkeypatch, "from_url", tmp_path)
    assert joined == {}
    assert not any(e["event"] in {"result", "output"} for e in events)


def test_a_stop_during_the_join_is_too_late_and_the_table_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    joined, events = _stopped_during(monkeypatch, "join_tables", tmp_path)
    assert joined["tables"] == [A, B]
    assert [e["run_url"] for e in events if e["event"] == "result"] == [TABLES + "a_b_merged"]
    summary = next(e["value"] for e in events if e["event"] == "output" and e["name"] == "summary")
    assert summary["message"] == "The merge finished before it could be stopped: 'a_b_merged' was written."


# ── The manifest ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_actions_menu_offers_merge_for_2_to_10_tables() -> None:
    manifest = tomllib.loads((PLUGIN_DIR / "plugin.toml").read_text(encoding="utf-8"))
    assert manifest["ui"]["input_types"] == ["table"] * 10
    assert manifest["ui"]["min_input_count"] == MIN_TABLES
    assert manifest["runtime"]["data_inputs"] == [merge.TABLES]
