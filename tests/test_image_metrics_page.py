# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image Metrics' page: its fields are the request model's, and each listed table shows its image columns."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("tlc_plugin_sdk.page_harness")
pytest.importorskip("tlc_plugin_image_metrics")

from test_image_metrics import (
    GONE,
    PHOTOS,
    PLUGIN_DIR,
    SCANS,
    SCORES,
    _fake_tlc,
    _photos,
    _scans,
    _scans_columns_cant_be_read,
    _Table,
)
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.page_harness import GONE_TABLE, open_page
from tlc_plugin_sdk.shared import config_store as sdk_config_store

from tlc_plugin_image_metrics.metrics import METRICS, RECOMMENDED


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_lists_its_jobs_under_the_form_and_its_help_under_them() -> None:
    page = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
    assert page.index("data-start") < page.index('<tlc-job-list heading="Image metrics jobs">')
    assert page.index("</tlc-job-list>") < page.index('<details class="plugin-help">')


# What the page shows: each row's image columns, the chosen metrics and their count, the facts line, and why each
# selection button is off.
SHOWN = """() => ({
  rows: [...document.querySelectorAll('#image-metrics-tables .tlc-table-list-detail')]
    .map(cell => cell.textContent.trim()),
  metrics: [...document.querySelectorAll('.image-metrics-metric-card.selected')].map(card => card.dataset.metricId),
  count: document.getElementById('image-metrics-selected-count').textContent,
  facts: document.getElementById('image-metrics-facts').textContent,
  gates: ['all', 'none', 'recommended'].map(which => document.getElementById('image-metrics-select-' + which).title),
})"""
# Each metric's card is a button that says whether its metric is chosen.
CARDS = """() => [...document.querySelectorAll('.image-metrics-metric-card')].every(card => card.tagName === 'BUTTON'
  && card.type === 'button' && card.getAttribute('aria-pressed') === String(card.classList.contains('selected')))"""
FACTS = "() => document.getElementById('image-metrics-facts').textContent"
# The facts line's height and the room it keeps, and where in the page the start button under it is.
ROOM = """() => ({
  height: document.getElementById('image-metrics-facts').offsetHeight,
  kept: document.getElementById('image-metrics-facts').style.minHeight,
  below: document.querySelector('[data-start]').getBoundingClientRect().top + window.scrollY,
})"""
WAITS = "() => document.querySelector('[data-start]').disabled && document.querySelector('[data-start]').title"
READY = "() => !document.querySelector('[data-start]').disabled"
# The preset bar has its list, and has opened the form on a draft or the defaults.
PRESETS = "() => !document.getElementById('image-metrics-presets-select').disabled"
EXACTLY_RECOMMENDED = "Nothing to select: exactly the recommended metrics are selected."


def _rows(*details: str) -> str:
    return f"() => ({SHOWN})().rows.join('|') === {'|'.join(details)!r}"


def _card(metric: str) -> str:
    return f'.image-metrics-metric-card[data-metric-id="{metric}"]'


@pytest.fixture(autouse=True)
def _no_saved_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sdk_config_store, "CONFIG_ROOT", tmp_path / "configs")


def test_the_page_shows_each_tables_image_columns_and_starts_a_job(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans(), _Table(SCORES))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(WAITS)
        shown = page.frame.evaluate(SHOWN)
        assert (shown["metrics"], shown["count"], shown["facts"]) == (RECOMMENDED, "6", "")
        assert shown["gates"] == ["", "", EXACTLY_RECOMMENDED]

        page.frame.wait_for_function(PRESETS)
        page.set("#image-metrics-tables", [PHOTOS, SCORES])
        page.frame.wait_for_function(_rows("image", "no image columns"))
        refused = "Tables: Table 2 (scores) has no image columns: remove it, or choose a table with images"
        page.frame.wait_for_function(f"() => document.querySelector('[data-start]').title === {refused!r}")
        assert page.start_button() == (True, refused, refused)
        assert page.frame.evaluate(FACTS) == "", "no facts of tables that can't be measured"

        page.set("#image-metrics-tables", [PHOTOS, GONE])
        page.frame.wait_for_function(_rows("image", "can't be opened"))

        page.set("#image-metrics-tables", [PHOTOS, SCANS])
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert shown["rows"] == ["image", "front back"]
        assert shown["facts"] == "Makes photos-metrics and scans-metrics: 8 images to measure."

        page.frame.click("#image-metrics-select-none")
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.startsWith('Metrics')")
        assert page.start_button()[2] == "Metrics: Select at least one metric"
        shown = page.frame.evaluate(SHOWN)
        assert (shown["metrics"], shown["count"]) == ([], "0")
        assert shown["gates"] == ["", "Nothing to clear: no metric is selected.", ""]

        page.frame.click("#image-metrics-select-all")
        shown = page.frame.evaluate(SHOWN)
        assert shown["count"] == str(len(METRICS))
        assert shown["gates"] == ["Nothing to select: every metric is already selected.", "", ""]

        page.frame.click("#image-metrics-select-none")
        for metric in ("entropy", "mean_red", "contrast"):
            page.frame.click(_card(metric))
        page.frame.click(_card("contrast"))
        assert page.frame.evaluate(SHOWN)["metrics"] == ["mean_red", "entropy"], "in the catalog's order"
        assert page.frame.evaluate(CARDS)
        page.set("#image-metrics-output-name-suffix", "q")
        page.frame.wait_for_function(
            "() => document.getElementById('image-metrics-facts').textContent.includes('photos-q')"
        )
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        assert page.started() == [
            {
                "table_urls": [PHOTOS, SCANS],
                "metric_ids": "mean_red\nentropy",
                "output_name_suffix": "q",
                "_config_id": "",
                "title": "d/photos and 1 more · 2 metrics",
            }
        ], "the run body is the page's fields and the check's title, nothing else"
        assert page.errors == []


def test_the_facts_line_names_many_tables_by_first_and_last_and_keeps_its_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans(), _Table(SCORES, image=["red.png", "gray.png"]))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        one_line = page.frame.evaluate(ROOM)["height"]
        page.set("#image-metrics-tables", [PHOTOS, SCANS, SCORES])
        page.frame.wait_for_function(FACTS)
        assert page.frame.evaluate(FACTS) == "Makes 3 tables, photos-metrics to scores-metrics: 10 images to measure."
        room = page.frame.evaluate(ROOM)
        assert room["height"] > one_line, "the line wraps in the harness's narrow frame"

        page.set("#image-metrics-output-name-suffix", "q")
        asking = page.frame.evaluate(ROOM)
        assert page.frame.evaluate(FACTS) == ""
        assert (asking["height"], asking["below"]) == (room["height"], room["below"]), "while the check is asked"
        page.frame.wait_for_function("() => document.getElementById('image-metrics-facts').textContent.includes('-q:')")
        room = page.frame.evaluate(ROOM)
        assert room["kept"] == "", "the check answered: the room is the line's own"

        page.frame.click("#image-metrics-select-none")
        page.frame.wait_for_function("() => document.querySelector('[data-start]').title.startsWith('Metrics:')")
        refused = page.frame.evaluate(ROOM)
        assert (refused["height"], refused["below"]) == (room["height"], room["below"]), "through a refusal"

        page.set("#image-metrics-tables", [])
        assert page.frame.evaluate(ROOM)["kept"] == "", "no table is never checked: no room kept"
        assert page.errors == []


def test_a_table_whose_columns_cant_be_read_says_so_in_its_row(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans())
    _scans_columns_cant_be_read(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        page.set("#image-metrics-tables", [PHOTOS, SCANS])
        page.frame.wait_for_function(_rows("image", "columns can't be read"))
        assert page.start_button()[2].startswith("Tables: Table 2 (scans): its columns could not be read: try again")
        assert page.errors == []


def test_a_table_the_list_marks_not_found_is_not_marked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list says "Not found" in the row of a table it doesn't find, whether it finds that before or after the
    check answered; the page's "can't be opened" stays for a table only the check could not open."""
    _fake_tlc(monkeypatch, _photos(), _scans())
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        page.set("#image-metrics-tables", [PHOTOS, GONE, SCANS], answered=True)
        assert page.frame.evaluate(SHOWN)["rows"] == ["image", "can't be opened", "front back"]
        page.frame.evaluate(
            """url => { const list = document.getElementById('image-metrics-tables');
              Object.defineProperty(list, 'missing', {configurable: true, get: () => [url]});
              list.dispatchEvent(new Event('change', {bubbles: true})); }""",
            GONE,
        )
        assert page.frame.evaluate(SHOWN)["rows"] == ["image", "", "front back"], "found missing after the answer"
        page.frame.evaluate("() => { delete document.getElementById('image-metrics-tables').missing; }")
        page.set("#image-metrics-tables", [PHOTOS, GONE_TABLE, SCANS], answered=True)
        assert page.frame.evaluate(SHOWN)["rows"] == ["image", "", "front back"], "found missing before"
        assert page.errors == []


def test_a_table_added_before_the_presets_have_loaded_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos())
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#image-metrics-tables", [PHOTOS])
        page.frame.wait_for_function(PRESETS)
        page.frame.wait_for_function(_rows("image"))
        assert page.frame.evaluate("() => document.getElementById('image-metrics-tables').value") == [PHOTOS]
        assert page.errors == []


def test_a_page_opened_for_tables_lists_them_with_their_image_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _Table(SCORES))
    context = {"resourceType": "table", "resourceUrls": [PHOTOS, SCORES]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(_rows("image", "no image columns"))
        assert page.start_button()[2].startswith("Tables: Table 2 (scores) has no image columns")
        assert page.checked()[-1]["table_urls"] == [PHOTOS, SCORES]
        assert page.errors == []


def test_a_preset_fills_the_form_and_the_run_names_it_while_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from tlc_plugin_image_metrics.config_store import ImageMetricsConfig, config_store

    _fake_tlc(monkeypatch, _photos(), _scans())
    preset = ImageMetricsConfig(
        name="Sharp", metric_ids=["sharpness", "entropy"], output_name_suffix="sharp", table_urls=[SCANS]
    )
    saved = config_store().save_config(preset)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        page.frame.select_option("#image-metrics-presets-select", saved.id)
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["metrics"], shown["count"]) == (["front back"], ["sharpness", "entropy"], "2")
        assert shown["facts"] == "Makes scans-sharp: 6 images to measure."

        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        page.frame.click(_card("contrast"))
        page.frame.wait_for_function(READY)
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        first, edited = page.started()
        assert first == {
            "table_urls": [SCANS],
            "metric_ids": "sharpness\nentropy",
            "output_name_suffix": "sharp",
            "_config_id": saved.id,
            # The runtime names the job by the check's title. The check ran before the preset was picked, so the
            # title has no preset name; the job's own title, from the request, has it.
            "title": "d/scans · 2 metrics",
        }
        assert (edited["metric_ids"], edited["_config_id"]) == ("sharpness\ncontrast\nentropy", ""), "a changed form"
        assert page.errors == []


def test_a_preset_saved_without_tables_leaves_the_listed_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    from tlc_plugin_image_metrics.config_store import config_store

    _fake_tlc(monkeypatch, _photos())
    # As Image Metrics 0.2 saved a preset: its metrics and suffix, no tables.
    store = config_store().directory
    old = {"id": "old", "name": "Sharp", "metric_ids": ["sharpness"], "output_name_suffix": "sharp", "created": ""}
    (store / "old.json").write_text(json.dumps(old), encoding="utf-8")
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        page.set("#image-metrics-tables", [PHOTOS])
        page.frame.wait_for_function(_rows("image"))
        page.frame.select_option("#image-metrics-presets-select", "old")
        page.frame.wait_for_function(f"() => ({SHOWN})().count === '1'")
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["metrics"]) == (["image"], ["sharpness"])
        assert page.frame.evaluate("() => document.getElementById('image-metrics-tables').value") == [PHOTOS]
        assert page.frame.evaluate("() => document.getElementById('image-metrics-presets-select').value") == "old"
        assert page.errors == []


# Whether Reset shows: "hidden" while the form is as the page started.
RESET = "() => document.querySelector('.plugin-page-reset').style.visibility"
# The preset bar's drafts in this browser: the tables of each.
DRAFTS = """() => Object.keys(localStorage).filter(key => key.startsWith('tlc-preset-draft:'))
  .map(key => JSON.parse(localStorage.getItem(key)).values.table_urls)"""


def test_a_kept_page_keeps_its_form_and_reset_drops_the_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos())
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, capabilities=["keep"]) as page:
        page.frame.wait_for_function(PRESETS)
        assert page.frame.evaluate(RESET) == "hidden", "a page as it started"
        page.set("#image-metrics-tables", [PHOTOS])
        page.frame.click(_card("mean_red"))
        page.set("#image-metrics-output-name-suffix", "q")
        page.hub.wait_for_function("() => window.kept && window.kept.output_name_suffix === 'q'")
        kept = page.kept()
        assert kept is not None
        assert {key: kept[key] for key in ("table_urls", "metric_ids", "output_name_suffix")} == {
            "table_urls": [PHOTOS],
            "metric_ids": "brightness\nsharpness\nnoise_estimate\ncontrast\nsaturation\nmean_red\nentropy",
            "output_name_suffix": "q",
        }
        assert page.frame.evaluate(RESET) == ""
        page.frame.wait_for_function(f"() => ({DRAFTS})().length")
        assert page.frame.evaluate(DRAFTS) == [[PHOTOS]]

        page.frame.click(".plugin-page-reset")
        assert page.frame.evaluate(DRAFTS) == [], "Reset starts the page over, not on its draft"
        assert page.errors == []


def test_a_kept_page_comes_back_as_it_was_left(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans())
    kept = {"table_urls": [SCANS], "metric_ids": "entropy", "output_name_suffix": "q"}
    context = {"resourceType": "table", "resourceUrls": [PHOTOS]}
    with (
        PluginHarness.from_manifest(PLUGIN_DIR) as harness,
        open_page(harness, context=context, capabilities=["keep"], state=kept) as page,
    ):
        page.frame.wait_for_function(PRESETS)
        page.frame.wait_for_function(FACTS)
        shown = page.frame.evaluate(SHOWN)
        assert (shown["rows"], shown["metrics"], shown["count"]) == (["front back"], ["entropy"], "1")
        assert shown["facts"] == "Makes scans-q: 6 images to measure."
        assert (
            page.frame.evaluate("() => document.getElementById('image-metrics-presets-select').value") == "__custom__"
        ), "the preset bar opened on the form as it came back: the defaults, changed"
        assert page.frame.evaluate(RESET) == ""
        assert page.errors == []
