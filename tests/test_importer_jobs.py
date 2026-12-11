# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""An import job, per format, as a worker runs it: what it asks of 3LC, what it reports, and what it refuses.

The run bodies are the ones the Import page starts. ``tlc`` is a stand-in here; the tables a real import
writes are in ``test_importer_tables.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _importer_data import (
    ROOT,
    FakeTlc,
    class_folders,
    coco_dataset,
    detection_csv,
    picture,
    yolo_dataset,
)
from tlc_plugin_sdk.harness import PluginHarness

import tlc_plugin_importer as imp
from tlc_plugin_importer import csv_wizard

PLUGIN_DIR = Path(imp.__file__).parent


def _run(body: dict[str, Any]) -> list[dict[str, Any]]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        return harness.run_job(body)


def _error(body: dict[str, Any]) -> str:
    """The sentence a refused or failed import ends with."""
    terminal = _run(body)[-1]
    assert terminal["event"] == "error", terminal
    return str(terminal["message"])


def _results(events: list[dict[str, Any]]) -> list[str]:
    return [event["run_url"] for event in events if event["event"] == "result"]


def _metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {event["label"]: event["value"] for event in events if event["event"] == "metric"}


def _summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    (summary,) = [event["value"] for event in events if event["event"] == "output" and event["name"] == "summary"]
    return dict(summary)


def _body(format_name: str, **fields: Any) -> dict[str, Any]:
    """A run body as a released page sends it: the format's fields, the names, and the alias card's values."""
    return {
        "format": format_name,
        "project_name": "Pets",
        "dataset_name": "pets",
        "table_name": "",
        "description": "",
        "alias_enabled": "true",
        "alias_token": "PETS",
        "alias_folder": "",
        "project_root_url": "",
        **fields,
    }


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A folder for the test's dataset, by its real path (a YAML's root is resolved)."""
    return tmp_path.resolve() / "pets"


# ── YOLO ────────────────────────────────────────────────────────────────


def test_a_yolo_import_makes_the_split_it_names(fake_tlc: FakeTlc, data: Path) -> None:
    yaml = yolo_dataset(data)
    events = _run(_body("yolo", dataset_yaml=str(yaml), split="val", task="detection", dataset_name="pets_val"))
    assert events[-1]["event"] == "done", events[-1]
    assert fake_tlc.made == [
        (
            "yolo",
            {
                "images_url": str(data / "images" / "val"),
                "categories": {0: "cat", 1: "dog"},
                "task": "detect",
                "root_url": None,
                "project_name": "Pets",
                "dataset_name": "pets_val",
                "table_name": "initial",
                "description": None,
                "allow_fetch_remote_data": True,
            },
        )
    ]
    assert _results(events) == [f"{ROOT}/Pets/datasets/pets_val/tables/initial"]
    # The alias covers the dataset's root, so one alias serves every split.
    assert [(a["project_name"], a["read_folder"], a["alias_token"]) for a in fake_tlc.aliases] == [
        ("Pets", str(data), "PETS")
    ]


@pytest.mark.parametrize(
    ("task", "asked"), [("detection", "detect"), ("segmentation", "segment"), ("pose", "pose"), ("obb", "obb")]
)
def test_a_yolo_import_asks_for_its_task(fake_tlc: FakeTlc, data: Path, task: str, asked: str) -> None:
    yaml = yolo_dataset(data)
    _run(_body("yolo", dataset_yaml=str(yaml), split="train", task=task))
    assert [kwargs["task"] for _, kwargs in fake_tlc.made] == [asked]


def test_a_yolo_import_takes_the_names_and_the_place_it_is_given(fake_tlc: FakeTlc, data: Path) -> None:
    yaml = yolo_dataset(data)
    _run(
        _body(
            "yolo",
            dataset_yaml=f"  {yaml}  ",
            split="train",
            task="detection",
            table_name="first",
            description="Cats and dogs",
            project_root_url="s3://other/projects/",
        )
    )
    ((_, kwargs),) = fake_tlc.made
    assert (kwargs["table_name"], kwargs["description"], kwargs["root_url"]) == (
        "first",
        "Cats and dogs",
        "s3://other/projects",
    )
    assert fake_tlc.aliases[0]["root_url"] == "s3://other/projects"


def test_a_yolo_split_the_yaml_lacks_fails_the_import(fake_tlc: FakeTlc, data: Path) -> None:
    yaml = yolo_dataset(data, splits=("train",))
    message = _error(_body("yolo", dataset_yaml=str(yaml), split="test", task="detection"))
    assert message == "splits: Choose from the splits found: train"
    assert fake_tlc.made == []


# ── COCO ────────────────────────────────────────────────────────────────


def test_a_coco_import_reads_the_file_and_the_images_it_names(fake_tlc: FakeTlc, data: Path) -> None:
    annotations = coco_dataset(data)
    events = _run(
        _body(
            "coco",
            annotations_file=str(annotations / "instances_train2017.json"),
            image_folder=str(data / "images" / "train2017"),
            task="segmentation",
            dataset_name="pets_train",
        )
    )
    assert events[-1]["event"] == "done", events[-1]
    assert fake_tlc.made == [
        (
            "coco",
            {
                "annotations_file": str(annotations / "instances_train2017.json"),
                "image_folder": str(data / "images" / "train2017"),
                "task": "segment",
                "root_url": None,
                "project_name": "Pets",
                "dataset_name": "pets_train",
                "table_name": "initial",
                "description": None,
            },
        )
    ]
    assert fake_tlc.aliases[0]["read_folder"] == str(data / "images" / "train2017")


def test_a_coco_folder_with_one_file_is_that_file(fake_tlc: FakeTlc, data: Path) -> None:
    # A released page sent a folder when its detection had not run; that version took the one file in it with
    # the dataset name and the images folder given, and put the alias on that folder.
    annotations = coco_dataset(data, splits=("train",))
    given = data / "copy" / "train2017"
    for name in ("train0.jpg", "train1.jpg"):
        picture(given / name)
    _run(_body("coco", annotations_file=str(annotations), image_folder=str(given), task="detection"))
    ((_, kwargs),) = fake_tlc.made
    assert (kwargs["annotations_file"], kwargs["dataset_name"], kwargs["image_folder"]) == (
        str(annotations / "instances_train2017.json"),
        "pets",
        str(given),
    )
    assert fake_tlc.aliases[0]["read_folder"] == str(given)


def test_a_coco_image_folder_that_is_not_there_fails_before_the_alias(fake_tlc: FakeTlc, data: Path) -> None:
    annotations = coco_dataset(data)
    message = _error(
        _body(
            "coco",
            annotations_file=str(annotations / "instances_train2017.json"),
            image_folder=str(data / "nowhere"),
            task="detection",
        )
    )
    assert message.startswith(f"Images Folder '{data / 'nowhere'}' was not found, or cannot be read, on ")
    assert fake_tlc.aliases == [] and fake_tlc.made == []


# ── Image folder, unlabeled images ──────────────────────────────────────


def test_a_folder_import_reads_the_folder(fake_tlc: FakeTlc, data: Path) -> None:
    folder = class_folders(data)
    events = _run(_body("folder", folder_path=str(folder), alias_folder=str(folder)))
    assert events[-1]["event"] == "done", events[-1]
    assert fake_tlc.made == [
        (
            "folder",
            {
                "root": str(folder),
                "root_url": None,
                "project_name": "Pets",
                "dataset_name": "pets",
                "table_name": "initial",
                "description": None,
            },
        )
    ]
    assert _results(events) == [f"{ROOT}/Pets/datasets/pets/tables/initial"]
    assert _summary(events)["details"]["rows"] == 5
    assert _metrics(events) == {}
    assert [(a["read_folder"], a["alias_folder"]) for a in fake_tlc.aliases] == [(str(folder), str(folder))]


@pytest.mark.parametrize(
    ("modality", "column", "schema"),
    [
        ("classification", "label", ("categorical", ["unlabeled"])),
        ("detection", "bounding_boxes", ("boxes", ["unlabeled"])),
        ("instance_segmentation", "segmentations", ("polygons", ["unlabeled"])),
    ],
)
def test_an_unlabeled_import_makes_empty_annotations_at_weight_zero(
    fake_tlc: FakeTlc,
    data: Path,
    modality: str,
    column: str,
    schema: Any,
) -> None:
    picture(data / "one.jpg", (8, 4))
    picture(data / "deep" / "two.png", (8, 4))
    (data / "notes.txt").write_text("not an image", encoding="utf-8")
    events = _run(_body("unlabeled", folder_path=str(data), modality=modality))
    assert events[-1]["event"] == "done", events[-1]
    (writer,) = fake_tlc.writers
    assert list(writer["schema"]) == ["image", column, "weight"]
    assert writer["schema"][column] == schema
    assert [row["image"] for row in writer["rows"]] == [str(data / "deep" / "two.png"), str(data / "one.jpg")]
    assert {row["weight"] for row in writer["rows"]} == {0.0}
    empty = {
        "classification": 0,
        "detection": ("empty boxes", {"image_width": 8, "image_height": 4}),
        "instance_segmentation": ("empty polygons", {"image_width": 8, "image_height": 4}),
    }[modality]
    assert writer["rows"][0][column] == empty
    assert _summary(events)["details"]["rows"] == 2


def test_an_unlabeled_folder_without_images_fails_the_import(fake_tlc: FakeTlc, data: Path) -> None:
    data.mkdir(parents=True)
    message = _error(_body("unlabeled", folder_path=str(data), modality="detection"))
    assert message == f"No images found in {data}: choose a folder that holds images"
    assert fake_tlc.writers == []


# ── CSV detection ───────────────────────────────────────────────────────


def test_a_csv_detection_import_scales_the_boxes_to_each_image(fake_tlc: FakeTlc, data: Path) -> None:
    csv, folder = detection_csv(data)
    events = _run(_body("csv_detection", csv_path=str(csv), image_folder=str(folder)))
    assert events[-1]["event"] == "done", events[-1]
    (writer,) = fake_tlc.writers
    assert writer["schema"]["bounding_boxes"] == ("boxes", ["cat", "dog"])
    assert [row["image"] for row in writer["rows"]] == [str(folder / "a.png"), str(folder / "b.jpg")]
    first, second = (row["bounding_boxes"].kwargs for row in writer["rows"])
    # Normalized x0 y0 x1 y1 times the image's 10 x 20; a row with fewer than four numbers is left out.
    assert first["bounding_boxes"].tolist() == [[1.0, 2.0, 5.0, 10.0], [2.0, 4.0, 4.0, 8.0]]
    assert first["labels"].tolist() == [1, 0]
    assert (first["x_max"], first["y_max"]) == (10.0, 20.0)
    assert second["bounding_boxes"].tolist() == [[0.0, 0.0, 10.0, 20.0]]
    assert {row["weight"] for row in writer["rows"]} == {1.0}
    # The count of boxes is the CSV's rows, the short one and the missing image's included.
    assert _summary(events)["message"] == "Created table 'initial' with 2 images and 5 bounding boxes."


def test_a_csv_detection_import_without_rows_fails(fake_tlc: FakeTlc, data: Path) -> None:
    csv, folder = detection_csv(data)
    csv.write_text("ImageId,class,bbox\n", encoding="utf-8")
    message = _error(_body("csv_detection", csv_path=str(csv), image_folder=str(folder)))
    assert message == "The CSV file is empty: choose one with a row per box"


def test_a_csv_detection_import_without_its_columns_says_which_it_needs(fake_tlc: FakeTlc, data: Path) -> None:
    csv, folder = detection_csv(data)
    csv.write_text("image,label\na,cat\n", encoding="utf-8")
    message = _error(_body("csv_detection", csv_path=str(csv), image_folder=str(folder)))
    assert message == "The CSV needs the columns ImageId, class, bbox: choose a CSV that has them"
    assert fake_tlc.writers == []


# ── CSV / Excel wizard ──────────────────────────────────────────────────


def _upload(monkeypatch: pytest.MonkeyPatch, text: str, session: str = "session-1") -> str:
    """Hold ``text`` as the wizard's uploaded file, as ``/csv/parse`` does."""
    monkeypatch.setitem(csv_wizard._parsed_csv_files, session, {"bytes": text.encode(), "filename": "pets.csv"})
    return session


def _column(index: int, name: str, kind: str, categorical: bool = False, labels: dict[str, str] | None = None) -> Any:
    return {"index": index, "name": name, "type": kind, "categorical": categorical, "labels": labels or {}}


def test_a_csv_import_makes_a_table_of_the_chosen_columns(
    fake_tlc: FakeTlc,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _upload(monkeypatch, "image,kind,age,score,note\n/data/pets/a.jpg,dog,3,0.5,x\n/data/pets/b.jpg,cat,,,\n")
    events = _run({
        "format": "csv",
        "session_id": session,
        "mode": "create_new",
        "selected_columns": [
            _column(0, "image", "image_url"),
            _column(1, "kind", "string", categorical=True),
            _column(2, "age", "int"),
            _column(3, "score", "float"),
        ],
        "project_name": "Pets",
        "dataset_name": "pets",
        "table_name": "",
        "description": "",
        "alias_enabled": True,
        "alias_token": "PETS",
        "alias_folder": "",
        "project_root_url": "",
    })
    assert events[-1]["event"] == "done", events[-1]
    (writer,) = fake_tlc.writers
    assert writer["schema"] == {
        "image": ("image", {"sample_type": "url"}),
        "kind": ("categorical", ["cat", "dog"]),
        "age": "int",
        "score": "float",
    }
    assert writer["rows"] == [
        {"image": "/data/pets/a.jpg", "kind": 1, "age": 3, "score": 0.5},
        {"image": "/data/pets/b.jpg", "kind": 0, "age": 0, "score": 0.0},
    ]
    assert (writer["project_name"], writer["dataset_name"], writer["table_name"]) == ("Pets", "pets", "initial")
    # The alias covers the folder the image column's paths share.
    assert [a["read_folder"] for a in fake_tlc.aliases] == ["/data/pets"]
    assert _metrics(events) == {"rows": 2, "project": "Pets", "dataset": "pets"}
    assert session not in csv_wizard._parsed_csv_files


def test_an_integer_class_column_names_the_values_its_rows_hold(
    fake_tlc: FakeTlc,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _upload(monkeypatch, "grade\n3\n1\n3\n\n")
    _run({
        "format": "csv",
        "session_id": session,
        "selected_columns": [_column(0, "grade", "int", categorical=True, labels={"1": "low", "3": "high: top"})],
        "project_name": "Pets",
        "dataset_name": "pets",
    })
    (writer,) = fake_tlc.writers
    # Keyed by value, not by position: a list would name 1 "high" and leave 3 without a class.
    assert writer["schema"]["grade"] == ("categorical", {0: "class_0", 1: "low", 3: "high_ top"})
    assert [row["grade"] for row in writer["rows"]] == [3, 1, 3, 0]


def test_a_columns_unique_count_is_of_all_its_values() -> None:
    text = "id\n" + "\n".join(f"{n:03d}" for n in range(300)) + "\n007\n"
    (column,) = csv_wizard._parse_csv_file(text.encode(), "ids.csv")["columns"]
    assert column["unique_count"] == 300
    assert column["unique_values"] == [f"{n:03d}" for n in range(csv_wizard.MAX_UNIQUE_VALUES)]


def test_a_csv_import_without_its_upload_says_where_the_file_is(fake_tlc: FakeTlc) -> None:
    message = _error({"format": "csv", "session_id": "gone", "selected_columns": [_column(0, "a", "string")]})
    assert message.startswith("The uploaded file is not held by the importer on ")
    assert "cannot run on a GPU node" in message


def test_a_csv_import_whose_write_fails_says_what_to_do(fake_tlc: FakeTlc, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _upload(monkeypatch, "a\n1\n")
    fake_tlc.fail = FileExistsError("tables/initial")
    message = _error({
        "format": "csv",
        "session_id": session,
        "selected_columns": [_column(0, "a", "int")],
        "project_name": "Pets",
        "dataset_name": "pets",
    })
    assert message == (
        "The table 'pets/initial' may already exist from an earlier import. "
        "Try changing the dataset name or table name, or delete the existing table first."
    )


def test_an_upload_that_is_no_table_says_how_to_save_it() -> None:
    boundary = "pets-boundary"
    content = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="data"; filename="pets.xlsx"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\nnot a workbook\r\n--{boundary}--\r\n"
    ).encode()
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        response = harness.call(
            "POST",
            "/csv/parse",
            content=content,
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        )
    assert response.json()["error"] == (
        "The file can't be read as CSV or Excel: save it as a UTF-8 .csv or an .xlsx and upload it again"
    )


def test_a_csv_import_without_columns_fails(fake_tlc: FakeTlc, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _upload(monkeypatch, "a\n1\n")
    assert _error({"format": "csv", "session_id": session, "selected_columns": []}) == (
        "No columns selected: tick at least one column"
    )


# ── What every format refuses ───────────────────────────────────────────


def test_a_source_that_is_not_there_fails_before_the_alias(fake_tlc: FakeTlc, data: Path) -> None:
    message = _error(_body("folder", folder_path=str(data / "nowhere")))
    assert message.startswith(f"Folder Path '{data / 'nowhere'}' was not found, or cannot be read, on ")
    assert "The path must exist on the machine the import runs on" in message
    assert fake_tlc.aliases == [] and fake_tlc.made == []


@pytest.mark.parametrize(
    ("format_name", "fields", "message"),
    [
        ("folder", {}, "Give the folder of images (folder_path)"),
        ("yolo", {}, "Give the dataset's YAML file (dataset_yaml)"),
        ("coco", {}, "Give the annotations: a JSON file or a folder of them (annotations_file)"),
        ("csv_detection", {"image_folder": "/data"}, "Give the CSV of boxes (csv_path)"),
        ("csv_detection", {"csv_path": "/data/b.csv"}, "Give the folder of the images (image_folder)"),
        ("folder", {"folder_path": "/data", "project_name": ""}, "Give the project to import into (project)"),
        (
            "unlabeled",
            {"folder_path": "/data", "modality": ""},
            "modality: Input should be 'classification', 'detection' or 'instance_segmentation'",
        ),
    ],
)
def test_an_empty_required_field_fails_the_import(
    fake_tlc: FakeTlc,
    format_name: str,
    fields: dict[str, str],
    message: str,
) -> None:
    assert _error(_body(format_name, **fields)) == message


def test_a_path_that_is_not_absolute_fails_the_import(fake_tlc: FakeTlc) -> None:
    message = _error(_body("folder", folder_path="pets/images"))
    assert message == "folder_path: Give an absolute path or a bucket URL, not 'pets/images'"


def test_a_body_without_a_format_or_with_an_unknown_one_fails(fake_tlc: FakeTlc) -> None:
    assert _error({"project_name": "Pets"}) == "format: Field required"
    assert _error(_body("parquet")) == (
        "format: Input should be 'yolo', 'coco', 'folder', 'unlabeled', 'csv_detection' or 'csv'"
    )


def test_an_alias_that_cannot_be_registered_stops_the_import(
    fake_tlc: FakeTlc,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tlc_plugin_sdk.shared import aliases

    monkeypatch.setattr(aliases, "register_source_alias", lambda *a, **kw: {"error": "Failed to register alias"})
    message = _error(_body("folder", folder_path=str(class_folders(data))))
    assert message.startswith("Failed to register alias. Import stopped before creating a table.")
    assert fake_tlc.made == []


def test_a_table_that_exists_says_what_to_change(fake_tlc: FakeTlc, data: Path) -> None:
    fake_tlc.fail = FileExistsError("Table already exists at s3://bucket/projects/Pets")
    message = _error(_body("folder", folder_path=str(class_folders(data))))
    assert "Try changing the dataset name or table name, or delete the existing table first." in message
