# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The tables a real import writes, per format: rows, columns, classes and the alias in the rows.

Opt-in, since importing 3LC activates its license:
TLC_RUN_IMPORTER_INTEGRATION_TESTS=1 pytest tests/test_importer_tables.py
They write only temporary local projects.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from _importer_data import class_folders, coco_dataset, detection_csv, picture, yolo_dataset
from tlc_plugin_sdk.harness import PluginHarness

import tlc_plugin_importer as imp
from tlc_plugin_importer import csv_wizard

pytestmark = pytest.mark.skipif(
    os.environ.get("TLC_RUN_IMPORTER_INTEGRATION_TESTS") != "1",
    reason="Opt-in integration tests require a configured 3LC license",
)

PLUGIN_DIR = Path(imp.__file__).parent


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path.resolve() / "pets"


@pytest.fixture
def body(tmp_path: Path) -> dict[str, Any]:
    """What every import here shares: a project in a temporary root, and an alias of this test's own."""
    return {
        "project_name": "Pets",
        "dataset_name": "pets",
        "project_root_url": str(tmp_path.resolve() / "projects"),
        "alias_token": "IMPORT_TEST_" + uuid4().hex.upper(),
    }


def _import(body: dict[str, Any]) -> Any:
    """Run the import and open the table it reports."""
    import tlc

    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        events = harness.run_job(body, timeout=120)
    assert events[-1]["event"] == "done", events[-1]
    (url,) = [event["run_url"] for event in events if event["event"] == "result"]
    return tlc.Table.from_url(url)


def _classes(table: Any, column: str) -> dict[int, str]:
    """The classes of a column: its own value map, or the one its instances' labels have."""

    def find(schema: Any) -> Any:
        found = getattr(getattr(schema, "value", None), "map", None)
        if found:
            return found
        return next(filter(None, (find(child) for child in (getattr(schema, "values", None) or {}).values())), None)

    return {int(value): entry.internal_name for value, entry in find(table.rows_schema.values[column]).items()}


def _stored(table: Any, column: str = "image") -> list[str]:
    """A column as the table's file holds it, aliases unresolved."""
    return [row[column] for row in table.table_rows]


def test_a_yolo_table(body: dict[str, Any], data: Path) -> None:
    yaml = yolo_dataset(data)
    table = _import({**body, "format": "yolo", "dataset_yaml": str(yaml), "split": "train", "task": "detection"})
    assert table.row_count == 2
    assert {"image", "bbs"} <= set(table.columns)
    assert _classes(table, "bbs") == {0: "cat", 1: "dog"}
    token = body["alias_token"]
    assert sorted(_stored(table)) == [f"<{token}>/images/train/train0.jpg", f"<{token}>/images/train/train1.jpg"]
    assert str(table.url).endswith("/Pets/datasets/pets/tables/initial")


def test_a_coco_table(body: dict[str, Any], data: Path) -> None:
    annotations = coco_dataset(data)
    images = data / "images" / "val2017"
    table = _import({
        **body,
        "format": "coco",
        "annotations_file": str(annotations / "instances_val2017.json"),
        "image_folder": str(images),
        "task": "detection",
        "alias_folder": str(images),
    })
    assert table.row_count == 2
    assert {"image", "bbs"} <= set(table.columns)
    assert set(_classes(table, "bbs").values()) == {"cat", "dog"}
    token = body["alias_token"]
    assert sorted(_stored(table)) == [f"<{token}>/val0.jpg", f"<{token}>/val1.jpg"]


def test_an_image_folder_table(body: dict[str, Any], data: Path) -> None:
    folder = class_folders(data)
    table = _import({**body, "format": "folder", "folder_path": str(folder), "alias_folder": str(folder)})
    assert table.row_count == 4
    assert set(table.columns) >= {"image", "label"}
    assert _classes(table, "label") == {0: "cat", 1: "dog"}
    token = body["alias_token"]
    assert sorted(_stored(table)) == [
        f"<{token}>/{name}" for name in ("cat/cat0.jpg", "cat/cat1.jpg", "dog/dog0.jpg", "dog/dog1.jpg")
    ]


def test_an_unlabeled_table(body: dict[str, Any], data: Path) -> None:
    picture(data / "one.jpg")
    picture(data / "deep" / "two.png")
    table = _import({**body, "format": "unlabeled", "folder_path": str(data), "modality": "detection"})
    assert table.row_count == 2
    assert set(table.columns) >= {"image", "bounding_boxes", "weight"}
    assert {row["weight"] for row in table.table_rows} == {0.0}
    token = body["alias_token"]
    assert _stored(table) == [f"<{token}>/deep/two.png", f"<{token}>/one.jpg"]


def test_a_csv_detection_table(body: dict[str, Any], data: Path) -> None:
    csv, folder = detection_csv(data)
    table = _import({**body, "format": "csv_detection", "csv_path": str(csv), "image_folder": str(folder)})
    assert table.row_count == 2
    assert set(table.columns) >= {"image", "bounding_boxes", "weight"}
    assert _classes(table, "bounding_boxes") == {0: "cat", 1: "dog"}
    token = body["alias_token"]
    assert _stored(table) == [f"<{token}>/a.png", f"<{token}>/b.jpg"]


def test_a_csv_table(body: dict[str, Any], data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    picture(data / "a.jpg")
    picture(data / "b.jpg")
    text = f"image,kind,grade,score\n{data / 'a.jpg'},dog,3,0.5\n{data / 'b.jpg'},cat,1,0.25\n"
    monkeypatch.setitem(csv_wizard._parsed_csv_files, "session-1", {"bytes": text.encode(), "filename": "pets.csv"})
    table = _import({
        **body,
        "format": "csv",
        "session_id": "session-1",
        "mode": "create_new",
        "selected_columns": [
            {"index": 0, "name": "image", "type": "image_url", "categorical": False, "labels": {}},
            {"index": 1, "name": "kind", "type": "string", "categorical": True, "labels": {}},
            {"index": 2, "name": "grade", "type": "int", "categorical": True, "labels": {"1": "low", "3": "high"}},
            {"index": 3, "name": "score", "type": "float", "categorical": False, "labels": {}},
        ],
    })
    assert table.row_count == 2
    assert list(table.columns) == ["image", "kind", "grade", "score"]
    assert _classes(table, "kind") == {0: "cat", 1: "dog"}
    rows = list(table.table_rows)
    assert [row["kind"] for row in rows] == [1, 0]
    assert _classes(table, "grade") == {1: "low", 3: "high"}
    assert [row["grade"] for row in rows] == [3, 1]
    assert [row["score"] for row in rows] == [0.5, 0.25]
    token = body["alias_token"]
    assert _stored(table) == [f"<{token}>/a.jpg", f"<{token}>/b.jpg"]
