# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Merge's page: its fields are the request model's, and its list of tables is one of them, drawn as rows."""

from __future__ import annotations

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
pytest.importorskip("tlc_plugin_merger")

from test_merger import PLUGIN_DIR, A, B, C, D, E, _fake_tlc, _Table
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.page_harness import open_page


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_lists_its_jobs_under_the_form() -> None:
    page = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
    assert page.index("data-start") < page.index('<tlc-job-list heading="Merge table jobs">')
    assert page.index("</tlc-job-list>") < page.index('<details class="plugin-help">')


# What the page shows of a merge: the list's rows, the line of facts, and what the empty output fields say.
SHOWN = """() => ({
  rows: [...document.querySelectorAll('.merger-table-row')].map(row =>
    ['.merger-pos', '.merger-name', '.merger-rows'].map(part => row.querySelector(part).textContent).join(' ').trim()),
  empty: document.getElementById('merger-no-tables').style.display !== 'none',
  adding: document.getElementById('merger-add-table').value,
  added: document.getElementById('merger-add-table').tagged.map(tag => tag.url + ' ' + tag.label),
  facts: document.getElementById('merger-facts').textContent,
  dataset: document.getElementById('merger-dataset-name').placeholder,
  name: document.getElementById('merger-table-name').placeholder,
  focus: document.activeElement.className,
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


def _tables(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _Table(A, 10), _Table(B, 1), _Table(C, 5, columns=("image",)), _Table(D, kinds="texts"))


def test_the_page_lists_the_tables_shows_what_a_merge_would_make_and_starts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(WAITS)
        assert page.start_button()[2] == "Add two or more tables to enable Merge Tables."
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["empty"], shown["facts"]) == ([], True, "")
        assert (shown["dataset"], shown["name"]) == ("(The first table's dataset)", "(Named from the tables)")

        page.set("#merger-add-table", A)
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.startsWith('Tables')")
        assert page.start_button()[2] == "Tables: Add another table to merge"
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["empty"], shown["adding"]) == (["1 a"], False, ""), "the add field is free again"

        page.set("#merger-add-table", B)
        page.set("#merger-add-table", B)
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["1 a 10 rows", "2 b 1 row"], "a listed table is not added again"
        assert shown["added"] == [A + " Added", B + " Added"]
        assert shown["facts"] == "Makes p / d / a_b_merged (numbered if that name is taken): 11 rows."
        assert (shown["dataset"], shown["name"]) == ("d", "a_b_merged")
        check = page.frame.evaluate(CHECK)
        assert (check["line"], check["ok"]) == ("✓ Schemas match — 2 columns in all 2 tables", True)

        page.set("#merger-add-table", C)
        page.frame.wait_for_function(GRID)
        refused = "Tables: Choose tables with the same columns. These are not in every table: label (not in table 3)"
        assert page.start_button() == (True, refused, refused)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["1 a 10 rows", "2 b 1 row", "3 c 5 rows"], "each table's rows, also when refused"
        assert (shown["facts"], shown["name"]) == ("", "(Named from the tables)")
        assert page.frame.evaluate(CHECK) == {
            "line": DIFFER,
            "ok": False,
            "columns": ["label"],
            "rows": ["1 a ✓", "2 b ✓", "3 c –"],
            "lacks": ["3 c lacks label"],
        }

        page.frame.click(".merger-table-row:nth-child(3) .merger-remove")
        page.set("#merger-add-table", D)
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.includes('kinds')")
        assert page.start_button()[2] == (
            "Tables: The tables' columns have the same names but hold different kinds of values: "
            "choose tables with compatible columns"
        )
        assert page.frame.evaluate(SHOWN)["rows"] == ["1 a 10 rows", "2 b 1 row", "3 d 10 rows"]
        assert page.frame.evaluate(CHECK)["line"] == "", "the line under Merge Tables says it alone"

        page.frame.click(".merger-table-row:nth-child(3) .merger-remove")
        page.frame.click(".merger-table-row:nth-child(2) .merger-up")
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["1 b 1 row", "2 a 10 rows"]
        assert page.frame.evaluate(MATCH)
        assert shown["name"] == "b_a_merged"
        assert shown["focus"] == "merger-row-btn merger-down", "b is first now: the focus stays on its other arrow"

        page.set("#merger-table-name", "both")
        page.frame.wait_for_function("() => document.getElementById('merger-facts').textContent.includes('both')")
        page.frame.click("[data-start]")
        page.frame.wait_for_function("() => !document.querySelector('[data-start]').disabled")
        assert page.started() == [{"table_urls": B + "\n" + A, "dataset_name": "", "table_name": "both"}], (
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
        assert page.frame.evaluate(SHOWN)["rows"] == ["1 a 10 rows", "2 c 5 rows", "3 b 1 row"]
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.startsWith('Tables')")
        assert page.checked()[-1]["table_name"] == "both"
        assert page.frame.evaluate("() => window.gridGone") is False, "the same tables: the grid stays"

        page.frame.click(".merger-table-row:nth-child(2) .merger-remove")
        assert page.frame.evaluate(GRID) is False, "other tables: the grid goes before the check answers"
        assert page.frame.evaluate(SHOWN)["rows"] == ["1 a", "2 b"]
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
        assert page.frame.evaluate(SHOWN)["rows"] == ["1 a 10 rows", "2 e can't be opened", "3 b 1 row"]
        assert page.frame.evaluate(CHECK)["line"] == ""
        assert page.errors == []


def test_a_page_opened_for_tables_starts_with_them_in_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [B, A]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(SHOWN)["rows"] == ["1 b 1 row", "2 a 10 rows"]
        assert page.checked()[0] == {"table_urls": B + "\n" + A, "dataset_name": "", "table_name": ""}
        assert page.errors == []


def test_a_kept_page_draws_the_list_it_gets_back(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    kept = {"table_urls": A + "\n" + B, "table_name": "both"}
    with (
        PluginHarness.from_manifest(PLUGIN_DIR) as harness,
        open_page(harness, capabilities=["keep"], state=kept) as page,
    ):
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["1 a 10 rows", "2 b 1 row"]
        assert shown["facts"].startswith("Makes p / d / both (numbered if that name is taken): 11 rows")
        assert page.errors == []


def test_a_kept_page_of_tables_that_differ_draws_the_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    kept = {"table_urls": C + "\n" + A}
    with (
        PluginHarness.from_manifest(PLUGIN_DIR) as harness,
        open_page(harness, capabilities=["keep"], state=kept) as page,
    ):
        page.frame.wait_for_function(GRID)
        assert page.frame.evaluate(CHECK)["rows"] == ["1 c –", "2 a ✓"]
        assert page.frame.evaluate(SHOWN)["rows"] == ["1 c 5 rows", "2 a 10 rows"]
        assert page.errors == []
