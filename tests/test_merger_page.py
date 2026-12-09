# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Merge's page: its fields are the request model's, and its list of tables is one of them, drawn as rows."""

from __future__ import annotations

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
pytest.importorskip("tlc_plugin_merger")

from test_merger import PLUGIN_DIR, A, B, C, D, _fake_tlc, _Table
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
        assert shown["facts"] == (
            "Makes p / d / a_b_merged (numbered if that name is taken): 11 rows, the same 2 columns in all 2 tables."
        )
        assert (shown["dataset"], shown["name"]) == ("d", "a_b_merged")

        page.set("#merger-add-table", C)
        page.frame.wait_for_function(WAITS)
        refused = "Tables: Choose tables with the same columns. These are not in every table: label (not in table 3)"
        assert page.start_button() == (True, refused, refused)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["1 a", "2 b", "3 c"], "no rows of a merge that can't be made"
        assert (shown["facts"], shown["name"]) == ("", "(Named from the tables)")

        page.frame.click(".merger-table-row:nth-child(3) .merger-remove")
        page.set("#merger-add-table", D)
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.includes('kinds')")
        assert page.start_button()[2] == (
            "Tables: The tables' columns have the same names but hold different kinds of values: "
            "choose tables with compatible columns"
        )

        page.frame.click(".merger-table-row:nth-child(3) .merger-remove")
        page.frame.click(".merger-table-row:nth-child(2) .merger-up")
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["1 b 1 row", "2 a 10 rows"]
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
