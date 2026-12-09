# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image Metrics' page: its tables are the Hub's table list, each row with the table's image columns."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("tlc_plugin_sdk.page_harness")
pytest.importorskip("tlc_plugin_image_metrics")

from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.page_harness import GONE_TABLE, open_page
from tlc_plugin_sdk.shared import config_store as sdk_config_store

import tlc_plugin_image_metrics

PLUGIN_DIR = Path(tlc_plugin_image_metrics.__file__).parent
PHOTOS = "s3://bucket/projects/p/datasets/d/tables/photos"
SCORES = "s3://bucket/projects/p/datasets/d/tables/scores"
LABELS = "s3://bucket/projects/p/datasets/d/tables/labels"
UNREADABLE = "s3://bucket/projects/p/datasets/d/tables/unreadable"
IMAGE_COLUMNS = {PHOTOS: ["image", "mask"]}

# Each row's detail, in the list's order.
DETAILS = "() => [...document.querySelectorAll('#im-tables .tlc-table-list-detail')].map(cell => cell.textContent)"
RUN = "() => [document.getElementById('im-run-btn').disabled, document.getElementById('im-run-why').textContent]"
# The tables in the form the preset bar keeps as its draft.
DRAFTED = """() => Object.keys(localStorage).filter(key => key.startsWith('tlc-preset-draft:'))
  .map(key => JSON.parse(localStorage.getItem(key)).values.table_urls.join())"""


def test_a_table_without_image_columns_stays_listed_and_keeps_compute_metrics_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sdk_config_store, "CONFIG_ROOT", tmp_path / "configs")
    monkeypatch.setattr(tlc_plugin_image_metrics, "_detect_image_columns", _detect)
    context = {"resourceType": "table", "resourceUrls": [PHOTOS, SCORES]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.wait_for_function(f"() => ({DETAILS})().join('|') === 'image mask|No image columns'")
        page.frame.wait_for_function("() => document.querySelectorAll('.im-metric-card.selected').length")
        assert page.frame.evaluate(RUN) == [True, "Remove scores to enable Compute Metrics: it has no image columns."]

        page.set("#im-tables", [PHOTOS, GONE_TABLE])
        assert page.frame.evaluate(RUN) == [True, "table was not found. Remove it from the list."]

        # A table listed while the page waits for its columns: Compute Metrics turns off when they come.
        page.set("#im-tables", [PHOTOS, LABELS])
        page.frame.wait_for_function(f"() => ({RUN})()[1].startsWith('Remove labels')")

        # Columns the plugin can't read are the job's to find: they don't keep Compute Metrics off.
        page.set("#im-tables", [PHOTOS, UNREADABLE])
        page.frame.wait_for_function(f"() => ({DETAILS})().join('|') === 'image mask|detected at run'")
        assert page.frame.evaluate(RUN) == [False, ""]

        page.set("#im-tables", [PHOTOS])
        assert page.frame.evaluate(RUN) == [False, ""]
        page.frame.wait_for_function(f"() => ({DRAFTED})().includes({PHOTOS!r})")
        page.frame.click("#im-run-btn")
        page.frame.wait_for_function("() => document.getElementById('im-log').textContent.includes('Queued')")
        [body] = page.started()
        assert {key: body[key] for key in ("table_url", "image_columns", "output_name")} == {
            "table_url": PHOTOS,
            "image_columns": ["image", "mask"],
            "output_name": "photos-metrics",
        }
        detected = [path for _, path, _ in page.requests if path.startswith("/detect-columns")]
        assert len(detected) == 5, "each table's columns are asked for once"
        assert page.errors == []


def _detect(url: str) -> list[str]:
    if url == UNREADABLE:
        message = "the table can't be read"
        raise OSError(message)
    return IMAGE_COLUMNS.get(url, [])
