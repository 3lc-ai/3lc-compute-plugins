# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Merge's page: its fields are the request model's, and its list of tables is one of them, drawn as rows."""

from __future__ import annotations

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
pytest.importorskip("tlc_plugin_merger")

from test_merger import PLUGIN_DIR, TABLES, A, B, C, D, E, _fake_tlc, _Table
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.page_harness import open_page


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_lists_its_jobs_under_the_form() -> None:
    page = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
    assert page.index("data-start") < page.index('<tlc-job-list heading="Merge table jobs">')
    assert page.index("</tlc-job-list>") < page.index('<details class="plugin-help">')


# What the page shows of a merge: the listed tables with their rows' details, the line of facts, and what the empty
# output fields say.
SHOWN = """() => ({
  rows: [...document.querySelectorAll('#merger-tables .tlc-table-list-row')].map((row, i) =>
    (document.getElementById('merger-tables').value[i].split('/').pop() + ' ' + row.textContent).trim()),
  facts: document.getElementById('merger-facts').textContent,
  dataset: document.getElementById('merger-dataset-name').placeholder,
  name: document.getElementById('merger-table-name').placeholder,
})"""
FACTS = "() => document.getElementById('merger-facts').textContent"
WAITS = "() => document.querySelector('[data-start]').disabled && document.querySelector('[data-start]').title"
# What the box under the list says of the tables' columns: its line and, when they differ, its grid.
CHECK = """() => {
  const box = document.querySelector('#merger-check .merger-compat');
  const grid = box ? box.querySelector('table') : null;
  const texts = els => [...els].map(e => e.textContent);
  return {
    line: box ? box.firstChild.textContent : '',
    ok: !!box && box.classList.contains('merger-compat-ok'),
    columns: grid ? texts(grid.querySelectorAll('thead th')) : [],
    rows: grid ? [...grid.querySelectorAll('tbody tr')].map(tr => texts(tr.children).join(' ')) : [],
    lacks: grid ? [...grid.querySelectorAll('td.merger-grid-lacks')].map(td => td.getAttribute('aria-label')) : [],
  };
}"""
GRID = "() => !!document.querySelector('#merger-check table')"
MATCH = "() => !!document.querySelector('#merger-check .merger-compat-ok')"
DIFFER = "✗ Schemas don't match — a vertical join needs the same columns in every table. These differ:"


F = TABLES + "f"


def _tables(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = [
        _Table(A, 10),
        _Table(B, 1),
        _Table(C, 5, columns=("image",)),
        _Table(D, kinds={"label": "text"}),
        _Table(F, 2),
    ]
    _fake_tlc(monkeypatch, *tables)


def test_the_page_lists_the_tables_shows_what_a_merge_would_make_and_starts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(WAITS)
        assert page.start_button()[2] == "Add two or more tables to enable Merge Tables.", "the model's minItems"
        assert page.frame.evaluate("() => document.getElementById('merger-tables').getAttribute('min')") == "2"
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["facts"]) == ([], "")
        assert (shown["dataset"], shown["name"]) == ("(The first table's dataset)", "(Named from the tables)")

        page.set("#merger-tables", [A])
        assert page.start_button()[2] == "Add at least two tables."

        page.set("#merger-tables", [A, B])
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["a", "b"]
        assert shown["facts"] == "Makes p / d / a_b_merged (numbered if that name is taken): 11 rows."
        assert (shown["dataset"], shown["name"]) == ("d", "a_b_merged")
        check = page.frame.evaluate(CHECK)
        assert (check["line"], check["ok"]) == ("✓ Schemas match — 2 columns in all 2 tables", True)

        page.set("#merger-tables", [A, B, C])
        page.frame.wait_for_function(GRID)
        refused = "Tables: Choose tables with the same columns. These are not in every table: label (not in table 3)"
        assert page.start_button() == (True, refused, refused)
        shown = page.frame.evaluate(SHOWN)
        assert (shown["facts"], shown["name"]) == ("", "(Named from the tables)")
        assert page.frame.evaluate(CHECK) == {
            "line": DIFFER,
            "ok": False,
            "columns": ["label"],
            "rows": ["1 a ✓", "2 b ✓", "3 c –"],
            "lacks": ["3 c lacks label"],
        }

        page.set("#merger-tables", [A, B, D])
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.includes('kinds')")
        assert page.start_button()[2] == (
            "Tables: The tables' columns have the same names but hold different kinds of values: "
            "choose tables with compatible columns"
        )
        assert page.frame.evaluate(CHECK)["line"] == "", "the line under Merge Tables says it alone"

        page.set("#merger-tables", [B, A, F])
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(CHECK)["line"] == "✓ Schemas match — 2 columns in all 3 tables"
        page.set("#merger-tables", [B, A])
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(MATCH)
        assert page.frame.evaluate(SHOWN)["name"] == "b_a_merged"

        page.set("#merger-table-name", "both")
        page.frame.wait_for_function("() => document.getElementById('merger-facts').textContent.includes('both')")
        page.frame.click("[data-start]")
        page.frame.wait_for_function("() => !document.querySelector('[data-start]').disabled")
        assert page.started() == [{"table_urls": [B, A], "dataset_name": "", "table_name": "both"}], (
            "the run body is the page's fields, nothing else"
        )
        assert page.errors == []


# Whether the grid was ever missing once the browser had drawn, from now on.
WATCH = """() => {
  window.gridGone = false;
  new MutationObserver(() => {
    if (!document.querySelector('#merger-check table')) window.gridGone = true;
  }).observe(document.getElementById('merger-check'), { childList: true, subtree: true });
}"""


def test_the_grid_stays_while_an_output_field_is_edited_and_goes_with_a_list_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [A, C, B]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(GRID)
        page.frame.evaluate(WATCH)
        page.set("#merger-table-name", "both")
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.startsWith('Tables')")
        assert page.checked()[-1]["table_name"] == "both"
        assert page.frame.evaluate("() => window.gridGone") is False, "the same tables: the grid stays"

        page.set("#merger-tables", [A, B])
        assert page.frame.evaluate(GRID) is False, "other tables: the grid goes before the check answers"
        page.frame.wait_for_function(MATCH)
        assert page.errors == []


def test_the_grid_shows_every_column_that_differs(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A, columns=tuple("abcdefgh")), _Table(B, columns=("a",)))
    context = {"resourceType": "table", "resourceUrls": [A, B]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(GRID)
        check = page.frame.evaluate(CHECK)
        assert check["columns"] == list("bcdefgh")
        assert check["rows"] == ["1 a " + " ".join("✓" * 7), "2 b " + " ".join("–" * 7)]
        assert page.start_button()[2].endswith("f (not in table 2), and 2 more"), "the sentence names five"
        assert page.errors == []


def test_a_table_that_cant_be_opened_says_so_in_its_row(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [A, E, B]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.includes('opened')")
        assert page.frame.evaluate(SHOWN)["rows"] == ["a", "e can't be opened", "b"]
        assert page.frame.evaluate(CHECK)["line"] == ""

        page.set("#merger-tables", [E, A, B])
        assert page.frame.evaluate(SHOWN)["rows"] == ["e", "a", "b"], "an edit drops what the check found"
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.includes('opened')")
        assert page.frame.evaluate(SHOWN)["rows"] == ["e can't be opened", "a", "b"], "the mark follows its table"

        page.set("#merger-table-name", "both")
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.includes('opened')")
        assert page.frame.evaluate(SHOWN)["rows"] == ["e can't be opened", "a", "b"], "once, the check answering again"
        assert page.errors == []


def test_a_page_opened_for_tables_starts_with_them_in_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [B, A]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(SHOWN)["rows"] == ["b", "a"]
        assert page.checked()[0] == {"table_urls": [B, A], "dataset_name": "", "table_name": ""}
        assert page.errors == []


def test_a_kept_page_draws_the_list_it_gets_back(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    kept = {"table_urls": [A, B], "table_name": "both"}
    with (
        PluginHarness.from_manifest(PLUGIN_DIR) as harness,
        open_page(harness, capabilities=["keep"], state=kept) as page,
    ):
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["a", "b"]
        assert shown["facts"].startswith("Makes p / d / both (numbered if that name is taken): 11 rows")
        assert page.errors == []


def test_a_kept_page_of_tables_that_differ_draws_the_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    kept = {"table_urls": [C, A]}
    with (
        PluginHarness.from_manifest(PLUGIN_DIR) as harness,
        open_page(harness, capabilities=["keep"], state=kept) as page,
    ):
        page.frame.wait_for_function(GRID)
        assert page.frame.evaluate(CHECK)["rows"] == ["1 c –", "2 a ✓"]
        assert page.frame.evaluate(SHOWN)["rows"] == ["c", "a"]
        assert page.errors == []
