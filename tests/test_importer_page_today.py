# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Import page in a browser: what it shows for a source, and the run bodies it starts, per format."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _importer_data import class_folders, coco_dataset, detection_csv, yolo_dataset
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.page_harness import PluginPage, open_page

import tlc_plugin_importer as imp

PLUGIN_DIR = Path(imp.__file__).parent


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path.resolve() / "pets"


@pytest.fixture
def page() -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as opened:
        opened.frame.wait_for_selector(".format-card")
        yield opened
        assert opened.errors == []


def _choose(page: PluginPage, format_name: str) -> None:
    page.frame.click(f'.format-card[data-format="{format_name}"]')
    page.frame.wait_for_selector("#import-submit-btn")


def _why(page: PluginPage) -> str:
    return str(page.frame.inner_text("#import-submit-why"))


def _import(page: PluginPage, count: int) -> list[dict[str, Any]]:
    """Press Import and return the bodies of the ``count`` jobs it starts."""
    page.frame.wait_for_function("() => !document.getElementById('import-submit-btn').disabled")
    page.frame.click("#import-submit-btn")
    page.frame.wait_for_function("() => document.getElementById('import-submit-btn').dataset.busy === '1'")
    page.hub.wait_for_timeout(200)
    started = page.started()
    assert len(started) == count, started
    return started


def _alias(token: str, folder: Path | str) -> dict[str, str]:
    return {"alias_enabled": "true", "alias_token": token, "alias_folder": str(folder), "project_root_url": ""}


def test_the_formats_are_offered_as_cards(page: PluginPage) -> None:
    cards = page.frame.eval_on_selector_all(".format-card", "cards => cards.map(card => card.dataset.format)")
    assert cards == ["yolo", "coco", "folder", "unlabeled", "csv_detection", "csv"]


def test_yolo_shows_the_yamls_splits_and_starts_a_job_for_each_ticked(page: PluginPage, data: Path) -> None:
    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    _choose(page, "yolo")
    assert _why(page) == "Fill in Dataset YAML to enable Import YOLO Dataset."
    assert page.frame.inner_text("#yolo-splits-panel") == "Splits\nEnter a YAML path above to auto-detect splits."
    page.set("#import-dataset_yaml", str(yaml))
    page.frame.wait_for_selector(".yolo-split-cb")
    assert page.frame.inner_text("#yolo-splits-panel").split("\n") == [
        "Splits to Import",
        "Train",
        "Val",
        "Test",
        "Each checked split will be imported as a separate dataset.",
        "Detected: 2 classes — cat, dog",
    ]
    # The dataset's base name is the YAML's, and the alias covers its root.
    assert page.frame.input_value("#import-dataset_name") == "pets"
    assert page.frame.inner_text('label[for="import-dataset_name"]') == "Dataset Base Name"
    assert _why(page) == "Fill in Project Name to enable Import YOLO Dataset."
    page.set("#import-project_name", "Pets")
    page.frame.uncheck('.yolo-split-cb[value="test"]')
    shared = {
        "format": "yolo",
        "dataset_yaml": str(yaml),
        "task": "detection",
        "project_name": "Pets",
        "table_name": "",
        "description": "",
        **_alias("PETS", data),
        "submitted_sources": {"dataset_yaml": str(yaml)},
    }
    assert _import(page, 2) == [
        {**shared, "split": "train", "dataset_name": "pets_train"},
        {**shared, "split": "val", "dataset_name": "pets_val"},
    ]


def test_yolo_waits_for_a_yaml_it_can_read_and_a_ticked_split(page: PluginPage, data: Path) -> None:
    yaml = yolo_dataset(data)
    _choose(page, "yolo")
    page.set("#import-project_name", "Pets")
    page.set("#import-dataset_yaml", str(data / "missing.yaml"))
    page.frame.wait_for_function(
        "() => /Could not read/.test(document.getElementById('yolo-splits-panel').textContent)"
    )
    assert _why(page) == "Choose a YAML file that can be read to enable Import YOLO Dataset."
    page.set("#import-dataset_yaml", str(yaml))
    page.frame.wait_for_selector(".yolo-split-cb")
    page.frame.uncheck('.yolo-split-cb[value="train"]')
    page.frame.uncheck('.yolo-split-cb[value="val"]')
    assert _why(page) == "Tick at least one split to enable Import YOLO Dataset."
    assert page.frame.is_disabled("#import-submit-btn")


def test_coco_shows_a_folders_splits_and_starts_a_job_for_each(page: PluginPage, data: Path) -> None:
    annotations = coco_dataset(data)
    _choose(page, "coco")
    page.set("#import-annotations_file", str(annotations))
    page.frame.wait_for_selector(".coco-split-cb")
    assert page.frame.inner_text("#coco-splits-panel").split("\n") == [
        "Splits to Import",
        "Train",
        "Val",
        "Each checked split will be imported as a separate dataset.",
        "instances_train2017.json → images/train2017",
        "instances_val2017.json → images/val2017",
    ]
    assert page.frame.input_value("#import-dataset_name") == "pets"
    # Each split brings its own images folder, so the field is hidden.
    assert not page.frame.is_visible("#import-image_folder")
    page.set("#import-project_name", "Pets")
    # The alias covers the dataset's root, above every split's images, also after the project is typed:
    # an alias on the first split's folder would send the other splits' images there.
    shared = {
        "format": "coco",
        "task": "detection",
        "project_name": "Pets",
        "table_name": "",
        "description": "",
        **_alias("PETS", data),
    }
    train, val = (
        {
            "annotations_file": str(annotations / f"instances_{split}2017.json"),
            "image_folder": str(data / "images" / f"{split}2017"),
        }
        for split in ("train", "val")
    )
    assert _import(page, 2) == [
        {**shared, **train, "dataset_name": "pets_train", "submitted_sources": train},
        {**shared, **val, "dataset_name": "pets_val", "submitted_sources": val},
    ]


def test_coco_takes_one_file_with_the_images_folder_beside_it(page: PluginPage, data: Path) -> None:
    annotations = coco_dataset(data)
    file = annotations / "instances_val2017.json"
    _choose(page, "coco")
    page.set("#import-annotations_file", str(file))
    page.frame.wait_for_function("() => document.getElementById('import-image_folder').value")
    assert page.frame.input_value("#import-image_folder") == str(data / "images" / "val2017")
    assert not page.frame.is_visible("#coco-splits-panel")
    page.set("#import-project_name", "Pets")
    sources = {"annotations_file": str(file), "image_folder": str(data / "images" / "val2017")}
    assert _import(page, 1) == [
        {
            "format": "coco",
            **sources,
            "task": "detection",
            "project_name": "Pets",
            "dataset_name": "pets_val",
            "table_name": "",
            "description": "",
            # One file's alias covers its images.
            **_alias("VAL2017", data / "images" / "val2017"),
            "submitted_sources": sources,
        }
    ]


def test_coco_says_what_a_path_without_annotations_needs(page: PluginPage, data: Path) -> None:
    data.mkdir(parents=True)
    _choose(page, "coco")
    page.set("#import-annotations_file", str(data))
    page.frame.wait_for_function("() => document.getElementById('coco-splits-panel').textContent")
    assert page.frame.inner_text("#coco-splits-panel") == (
        f"No JSON files found in {data} Point at a specific .json file, or a folder containing .json files directly "
        "(e.g. instances_train2017.json), or train/val/test subfolders each with _annotations.coco.json."
    )
    page.set("#import-project_name", "Pets")
    page.set("#import-dataset_name", "pets")
    page.set("#import-image_folder", str(data))
    assert _why(page) == "Choose an Annotations Path with COCO annotations to enable Import COCO Dataset."


@pytest.mark.parametrize(
    ("format_name", "extra", "label"),
    [("folder", {}, "Image Folder"), ("unlabeled", {"modality": "classification"}, "Unlabeled Images")],
)
def test_a_folder_format_starts_one_job_with_the_folder(
    page: PluginPage, data: Path, format_name: str, extra: dict[str, str], label: str
) -> None:
    folder = class_folders(data)
    _choose(page, format_name)
    assert _why(page) == f"Fill in Folder Path to enable Import {label}."
    page.set("#import-folder_path", str(folder))
    page.set("#import-project_name", "Pets")
    assert _why(page) == f"Fill in Dataset Name to enable Import {label}."
    page.set("#import-dataset_name", "pets")
    assert _import(page, 1) == [
        {
            "format": format_name,
            "folder_path": str(folder),
            **extra,
            "project_name": "Pets",
            "dataset_name": "pets",
            "table_name": "",
            "description": "",
            **_alias("PETS", folder),
            "submitted_sources": {"folder_path": str(folder)},
        }
    ]


def test_csv_detection_starts_one_job_with_the_csv_and_the_images(page: PluginPage, data: Path) -> None:
    csv, folder = detection_csv(data)
    _choose(page, "csv_detection")
    page.set("#import-csv_path", str(csv))
    page.set("#import-image_folder", str(folder))
    page.set("#import-project_name", "Pets")
    page.set("#import-dataset_name", "boxes")
    page.set("#import-table_name", "first")
    page.set("#import-description", "Boxes of pets")
    sources = {"csv_path": str(csv), "image_folder": str(folder)}
    assert _import(page, 1) == [
        {
            "format": "csv_detection",
            **sources,
            "project_name": "Pets",
            "dataset_name": "boxes",
            "table_name": "first",
            "description": "Boxes of pets",
            **_alias("IMAGES", folder),
            "submitted_sources": sources,
        }
    ]
