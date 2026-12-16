# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Merge's page: its fields are the request model's, and its list of tables is one of them, drawn as rows."""

from __future__ import annotations

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
pytest.importorskip("tlc_plugin_merger")

from test_merger import PLUGIN_DIR, TABLES, A, B, C, D, E, _fake_tlc, _Table
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.page_harness import GONE_TABLE, open_page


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
DIFFER = "✗ 1 column not in every table:"
# The box under the list: its height and the room it keeps (its inline min-height); and the top of the field under
# it, which the harness, without the Hub's two columns, lays out below it as a narrow card does.
ROOM = """() => ({
  height: document.getElementById('merger-check').offsetHeight,
  kept: document.getElementById('merger-check').style.minHeight,
  below: document.getElementById('merger-dataset-name').getBoundingClientRect().top,
})"""
FACTS_HEIGHT = "() => document.getElementById('merger-facts').offsetHeight"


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
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["facts"]) == ([], "")
        assert (shown["dataset"], shown["name"]) == ("(The first table's dataset)", "(Named from the tables)")

        page.set("#merger-tables", [A, B])
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["a", "b"]
        assert shown["facts"] == "Makes p / d / a_b_merged: 11 rows."
        assert (shown["dataset"], shown["name"]) == ("d", "a_b_merged")
        check = page.frame.evaluate(CHECK)
        assert (check["line"], check["ok"]) == ("✓ Both tables have the same 2 columns", True)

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
            "Tables: Choose tables whose columns hold the same kinds of values. These differ: label"
        )
        assert page.frame.evaluate(CHECK)["line"] == "", "the line under Merge Tables says it alone"

        page.set("#merger-tables", [B, A, F])
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(CHECK)["line"] == "✓ All 3 tables have the same 2 columns"
        page.set("#merger-tables", [B, A])
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(MATCH)
        assert page.frame.evaluate(SHOWN)["name"] == "b_a_merged"

        page.set("#merger-table-name", "both")
        page.frame.wait_for_function("() => document.getElementById('merger-facts').textContent.includes('both')")
        page.frame.click("[data-start]")
        page.frame.wait_for_function("() => !document.querySelector('[data-start]').disabled")
        assert page.started() == [
            {"table_urls": [B, A], "dataset_name": "", "table_name": "both", "title": "both · 2 tables"}
        ], "the run body is the page's fields and the check's title, nothing else"
        assert page.errors == []


# Whether the grid was ever missing once the browser had drawn, from now on.
WATCH = """() => {
  window.gridGone = false;
  new MutationObserver(() => {
    if (!document.querySelector('#merger-check table')) window.gridGone = true;
  }).observe(document.getElementById('merger-check'), { childList: true, subtree: true });
}"""


def test_the_grid_stays_while_an_output_field_is_edited_and_keeps_its_room_through_a_list_edit(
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

        room = page.frame.evaluate(ROOM)
        page.set("#merger-tables", [A, B])
        assert page.frame.evaluate(GRID) is False, "other tables: the grid goes before the check answers"
        asking = page.frame.evaluate(ROOM)
        assert (asking["height"], asking["below"]) == (room["height"], room["below"]), "its room stays, and the page"
        page.frame.wait_for_function(MATCH)
        assert page.frame.evaluate(ROOM)["kept"] == "", "the check answered: the room is the box's own"
        assert page.errors == []


def test_a_list_emptied_of_its_tables_keeps_no_room(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [A, C, B]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(GRID)
        page.set("#merger-tables", [])
        room = page.frame.evaluate(ROOM)
        assert (room["height"], room["kept"]) == (0, ""), "no tables are never checked: room kept would stay"
        assert page.errors == []


def test_the_facts_line_keeps_its_room_while_a_long_name_is_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [A, B]}
    name = "a_rather_long_name_for_a_merged_table_2026"
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(FACTS)
        one_line = page.frame.evaluate(FACTS_HEIGHT)
        page.set("#merger-table-name", name)
        page.frame.wait_for_function(f"() => document.getElementById('merger-facts').textContent.includes('{name}')")
        wrapped = page.frame.evaluate(FACTS_HEIGHT)
        assert wrapped > one_line, "the name wraps the line in the harness's 300px frame"
        page.set("#merger-table-name", name + "s")
        assert page.frame.evaluate(FACTS) == ""
        assert page.frame.evaluate(FACTS_HEIGHT) == wrapped, "while the check is asked"
        page.frame.wait_for_function(f"() => document.getElementById('merger-facts').textContent.includes('{name}s')")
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


def test_a_table_the_list_marks_not_found_is_not_marked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list says "Not found" in the row of a table it doesn't find, whether it finds that before or after the
    check answered; Merge's "can't be opened" stays for a table only the check could not open."""
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#merger-tables", [A, E, B], answered=True)
        assert page.frame.evaluate(SHOWN)["rows"] == ["a", "e can't be opened", "b"]
        page.frame.evaluate(
            """url => { const list = document.getElementById('merger-tables');
              Object.defineProperty(list, 'missing', {configurable: true, get: () => [url]});
              list.dispatchEvent(new Event('change', {bubbles: true})); }""",
            E,
        )
        assert page.frame.evaluate(SHOWN)["rows"] == ["a", "e", "b"], "found missing after the check answered"
        page.frame.evaluate("() => { delete document.getElementById('merger-tables').missing; }")
        page.set("#merger-tables", [A, GONE_TABLE, B], answered=True)
        assert page.frame.evaluate(SHOWN)["rows"] == ["a", "table", "b"], "found missing before"
        assert page.errors == []
