# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Import page in a browser: what it draws from the check, its own widgets, and the bodies it starts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from _importer_data import class_folders, coco_dataset, coco_file, detection_csv, yolo_dataset
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.lint import lint_plugin
from tlc_plugin_sdk.page_harness import PluginPage, open_page

import tlc_plugin_importer as imp
from tlc_plugin_importer.formats import machine_name
from tlc_plugin_importer.request import COCO_TASKS, REQUIRED_SOURCES

PLUGIN_DIR = Path(imp.__file__).parent
UI = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_passes_the_plugin_lint() -> None:
    assert lint_plugin(PLUGIN_DIR) == []


def test_the_page_marks_each_formats_sources_as_the_request_requires_them() -> None:
    """The page says which sources a format needs so the start button can ask for them by their labels."""
    marked: dict[str, set[str]] = {name: set() for name in REQUIRED_SOURCES}
    for field, formats in re.findall(r'name="(\w+)"[^>]*data-required="([^"]*)"', UI):
        for name in formats.split():
            marked[name].add(field)
    assert marked == {name: set(fields) for name, fields in REQUIRED_SOURCES.items()}
    # The tasks a COCO import does not know are offered for YOLO alone.
    yolo_only = re.findall(r'<option value="(\w+)" data-modes="yolo">', UI)
    assert yolo_only == [task for task in ("detection", "segmentation", "pose", "obb") if task not in COCO_TASKS]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path.resolve() / "pets"


@pytest.fixture
def page() -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as opened:
        yield opened
        assert opened.errors == []


def _choose(page: PluginPage, format_name: str) -> None:
    page.frame.click(f'.format-card[data-format="{format_name}"]')


def _why(page: PluginPage, text: str) -> None:
    """Wait for the line under Import to read ``text``: the check answers a moment after an edit."""
    try:
        page.frame.wait_for_function(
            "text => document.querySelector('[data-start-why]').textContent === text", arg=text, timeout=5000
        )
    except Exception:
        assert page.start_button()[2] == text


def _text(page: PluginPage, selector: str) -> list[str]:
    return [line for line in str(page.frame.inner_text(selector)).split("\n") if line]


# The splits group: its label, the list of splits to tick the runtime draws, and the lines under it.
SPLITS = ".form-group:has(> #importer-splits)"
LISTED = ".tlc-check-list-item"


def _tick(split: str) -> str:
    return f'{LISTED} input[value="{split}"]'


def _splits(page: PluginPage) -> list[str]:
    """The splits listed to tick, as a person sees them."""
    shown: list[str] = page.frame.eval_on_selector_all(
        LISTED, "rows => rows.filter(row => row.offsetParent).map(row => row.textContent)"
    )
    return shown


def _import(page: PluginPage) -> dict[str, Any]:
    """Press Import and return the body of the one job it starts."""
    _why(page, "")
    page.frame.click("[data-start]")
    page.frame.wait_for_function("() => !document.querySelector('[data-start]').disabled")
    (body,) = page.started()
    return dict(body)


def _body(format_name: str, **fields: str) -> dict[str, str]:
    """A start's body: every field of the form, the host's project and project root, and the check's title."""
    return {
        "format": format_name,
        "dataset_yaml": "",
        "annotations_file": "",
        "csv_path": "",
        "image_folder": "",
        "folder_path": "",
        "annotation_type": "",
        "splits": "",
        "task": "detection",
        "modality": "classification",
        "project": "Pets",
        "dataset_name": "",
        "table_name": "",
        "description": "",
        "alias_token": "PETS",
        "alias_folder": "",
        "alias_source_folder": "",
        "project_name": "Pets",
        "project_root_url": "",
        **fields,
    }


def _alias(folder: Path | str) -> dict[str, str]:
    return {"alias_folder": str(folder), "alias_source_folder": str(folder)}


def test_the_formats_are_buttons_that_say_which_is_chosen(page: PluginPage) -> None:
    def cards() -> list[list[str]]:
        found: list[list[str]] = page.frame.eval_on_selector_all(
            ".format-card",
            "cards => cards.map(c => [c.tagName, c.type, c.dataset.format, c.getAttribute('aria-pressed')])",
        )
        return found

    names = ["yolo", "coco", "folder", "unlabeled", "csv_detection", "csv"]
    assert cards() == [["BUTTON", "button", name, "false"] for name in names]
    assert not page.frame.is_visible("#importer-form") and not page.frame.is_visible("#importer-csv-area")
    _choose(page, "coco")
    assert [card[3] for card in cards()] == ["false", "true", "false", "false", "false", "false"]
    assert page.frame.is_visible("#importer-form")
    _choose(page, "csv")
    assert page.frame.is_visible("#importer-csv-area") and not page.frame.is_visible("#importer-form")


def test_yolo_lists_the_yamls_splits_and_starts_one_job_for_those_ticked(page: PluginPage, data: Path) -> None:
    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    _choose(page, "yolo")
    _why(page, "Fill in Dataset YAML to enable Import.")
    assert _text(page, SPLITS) == ["Splits to Import", "Enter a YAML path above to auto-detect splits."]
    page.set("#importer-dataset-yaml", str(yaml))
    assert _text(page, SPLITS) == ["Splits to Import", "Loading splits…"]
    page.frame.wait_for_selector(LISTED)
    assert _text(page, SPLITS) == [
        "Splits to Import",
        "Select all",
        "Deselect all",
        "3 / 3 splits selected",
        "train",
        "val",
        "test",
        "Each checked split will be imported as a separate dataset.",
        "Detected: 2 classes — cat, dog",
    ]
    # The datasets are named after the YAML, and the alias covers its root.
    assert page.frame.get_attribute("#importer-dataset-name", "placeholder") == "pets"
    assert page.frame.inner_text('label[for="importer-dataset-name"]') == "Dataset Base Name"
    assert page.frame.inner_text("#importer-makes") == "Makes the datasets pets_train, pets_val, pets_test."
    assert page.frame.input_value("#importer-alias-folder") == str(data)
    _why(page, "Fill in Project Name to enable Import.")
    page.set("#importer-project", "Pets")
    page.frame.uncheck(_tick("test"))
    page.frame.wait_for_function(
        "() => document.getElementById('importer-makes').textContent === 'Makes the datasets pets_train, pets_val.'"
    )
    assert _import(page) == _body(
        "yolo", dataset_yaml=str(yaml), splits="train\nval", title="pets · YOLO · train, val", **_alias(data)
    )


def test_yolo_waits_for_a_yaml_it_can_read_and_a_ticked_split(page: PluginPage, data: Path) -> None:
    yaml = yolo_dataset(data)
    _choose(page, "yolo")
    page.set("#importer-project", "Pets")
    # A YAML that is not on the Compute Service's machine can only be read by a node the import runs on.
    page.set("#importer-dataset-yaml", str(data / "missing.yaml"))
    _why(
        page,
        f"Dataset YAML was not found on {machine_name()}: choose a path that exists there, "
        "or set Run on to the node that holds it, to enable Import.",
    )
    assert page.start_button()[0]
    assert _text(page, SPLITS) == [
        "Splits to Import",
        "The splits are read where the import runs: every split is imported.",
    ]
    broken = data / "broken.yaml"
    broken.write_text("[1, 2", encoding="utf-8")
    page.set("#importer-dataset-yaml", str(broken))
    _why(
        page,
        "Dataset YAML: The file can't be read as a YOLO dataset YAML: expected ',' or ']', but got '<stream end>' "
        "on line 1; correct it, or choose another YAML file",
    )
    assert _splits(page) == []
    page.set("#importer-dataset-yaml", str(yaml))
    page.frame.wait_for_selector(LISTED)
    page.frame.uncheck(_tick("train"))
    page.frame.uncheck(_tick("val"))
    _why(page, "Tick at least one split to enable Import.")
    assert page.start_button()[0]
    page.frame.check(_tick("val"))
    assert _import(page) == _body(
        "yolo", dataset_yaml=str(yaml), splits="val", title="pets · YOLO · val", **_alias(data)
    )


def test_coco_lists_a_folders_splits_and_starts_one_job(page: PluginPage, data: Path) -> None:
    annotations = coco_dataset(data)
    _choose(page, "coco")
    assert page.frame.is_visible("#importer-image-folder")
    page.set("#importer-image-folder", str(data / "elsewhere"))
    page.set("#importer-annotations-file", str(annotations))
    page.frame.wait_for_selector(LISTED)
    assert _text(page, SPLITS) == [
        "Splits to Import",
        "Select all",
        "Deselect all",
        "2 / 2 splits selected",
        "train",
        "val",
        "Each checked split will be imported as a separate dataset.",
        "instances_train2017.json → images/train2017",
        "instances_val2017.json → images/val2017",
    ]
    assert page.frame.inner_text("#importer-makes") == "Makes the datasets pets_train, pets_val."
    # Each split brings its own images folder, so the field is hidden and emptied; one kind of annotations is
    # no choice.
    assert not page.frame.is_visible("#importer-image-folder")
    assert page.frame.input_value("#importer-image-folder") == ""
    assert not page.frame.is_visible("#importer-annotation-type-choice")
    page.set("#importer-project", "Pets")
    # The alias covers the dataset's root, above every split's images, also after the project is typed.
    assert _import(page) == _body(
        "coco",
        annotations_file=str(annotations),
        splits="train\nval",
        title="annotations · COCO · train, val",
        **_alias(data),
    )


def test_coco_takes_one_file_with_the_images_folder_found_beside_it(page: PluginPage, data: Path) -> None:
    annotations = coco_dataset(data)
    file, images = annotations / "instances_val2017.json", data / "images" / "val2017"
    _choose(page, "coco")
    page.set("#importer-annotations-file", str(file))
    page.frame.wait_for_function(
        "() => document.getElementById('importer-makes').textContent === 'Makes the dataset pets_val.'"
    )
    assert page.frame.get_attribute("#importer-image-folder", "placeholder") == str(images)
    assert page.frame.is_visible("#importer-image-folder")
    assert _splits(page) == []
    page.set("#importer-project", "Pets")
    # One file's alias covers its images.
    assert _import(page) == _body(
        "coco", annotations_file=str(file), alias_token="VAL2017", title="instances_val2017 · COCO", **_alias(images)
    )


def test_coco_offers_the_kinds_of_annotations_a_folder_holds(page: PluginPage, data: Path) -> None:
    annotations = coco_dataset(data)
    coco_file(annotations / "captions_val2017.json", ["val0.jpg", "val1.jpg"])
    _choose(page, "coco")
    page.set("#importer-project", "Pets")
    page.set("#importer-annotations-file", str(annotations))
    page.frame.wait_for_selector(LISTED)
    options = page.frame.eval_on_selector_all(
        "#importer-annotation-type-choice option", "options => options.map(option => option.textContent)"
    )
    assert options == ["captions (1 split)", "instances (2 splits)"]
    assert page.frame.input_value("#importer-annotation-type-choice") == "instances"
    assert _splits(page) == ["train", "val"]
    page.frame.select_option("#importer-annotation-type-choice", "captions")
    page.frame.wait_for_function(f"() => document.querySelectorAll('{LISTED}').length === 1")
    assert _splits(page) == ["val"]
    body = _body(
        "coco",
        annotations_file=str(annotations),
        annotation_type="captions",
        splits="val",
        title="annotations · COCO · val",
        **_alias(data),
    )
    assert _import(page) == body


def test_coco_asks_for_the_images_folder_of_files_that_bring_none(page: PluginPage, data: Path) -> None:
    coco_file(data / "bare" / "instances_val2017.json", ["val0.jpg"])
    _choose(page, "coco")
    page.set("#importer-annotations-file", str(data / "bare"))
    # The project is asked for before what the check refuses is said.
    _why(page, "Fill in Project Name to enable Import.")
    page.set("#importer-project", "Pets")
    _why(page, "Images Folder: Give the folder of the images: none was found beside instances_val2017.json")
    assert page.frame.is_visible("#importer-image-folder")
    page.set("#importer-image-folder", str(data / "images"))
    body = _import(page)
    assert (body["annotations_file"], body["image_folder"]) == (str(data / "bare"), str(data / "images"))


def test_coco_drops_a_kind_of_annotations_the_folder_no_longer_holds(page: PluginPage, data: Path) -> None:
    annotations = coco_dataset(data)
    captions = annotations / "captions_val2017.json"
    coco_file(captions, ["val0.jpg", "val1.jpg"])
    _choose(page, "coco")
    page.set("#importer-project", "Pets")
    page.set("#importer-annotations-file", str(annotations))
    page.frame.wait_for_selector(LISTED)
    page.frame.select_option("#importer-annotation-type-choice", "captions")
    page.frame.wait_for_function(f"() => document.querySelectorAll('{LISTED}').length === 1")
    captions.unlink()
    page.set("#importer-description", "Pets")
    page.frame.wait_for_function(f"() => document.querySelectorAll('{LISTED}').length === 2")
    body = _import(page)
    assert (body["annotation_type"], body["splits"]) == ("", "train\nval")


def test_coco_says_what_a_path_without_annotations_needs(page: PluginPage, data: Path) -> None:
    data.mkdir(parents=True)
    _choose(page, "coco")
    page.set("#importer-project", "Pets")
    page.set("#importer-annotations-file", str(data))
    page.frame.wait_for_function("() => /No COCO/.test(document.querySelector('[data-start-why]').textContent)")
    assert page.start_button()[2].startswith("Annotations Path: No COCO annotations were found here on ")
    assert page.start_button()[0]


@pytest.mark.parametrize(
    ("format_name", "extra", "title"),
    [
        ("folder", {}, "pets · Image folder"),
        ("unlabeled", {"modality": "detection"}, "pets · Unlabeled images"),
    ],
)
def test_a_folder_format_starts_one_job_with_the_folder(
    page: PluginPage, data: Path, format_name: str, extra: dict[str, str], title: str
) -> None:
    folder = class_folders(data)
    _choose(page, format_name)
    _why(page, "Fill in Folder Path to enable Import.")
    assert page.frame.is_visible("#importer-modality") == (format_name == "unlabeled")
    page.set("#importer-folder-path", str(folder))
    _why(page, "Fill in Project Name to enable Import.")
    page.set("#importer-project", "Pets")
    page.frame.wait_for_function(
        "() => document.getElementById('importer-makes').textContent === 'Makes the dataset pets.'"
    )
    assert page.frame.inner_text('label[for="importer-dataset-name"]') == "Dataset Name"
    for field, value in extra.items():
        page.frame.select_option(f"#importer-{field}", value)
    assert _import(page) == _body(format_name, folder_path=str(folder), title=title, **extra, **_alias(folder))


def test_csv_detection_starts_one_job_with_the_csv_and_the_images(page: PluginPage, data: Path) -> None:
    csv, folder = detection_csv(data)
    _choose(page, "csv_detection")
    _why(page, "Fill in CSV File to enable Import.")
    page.set("#importer-csv-path", str(csv))
    _why(page, "Fill in Images Folder to enable Import.")
    page.set("#importer-image-folder", str(folder))
    page.set("#importer-project", "Pets")
    page.set("#importer-dataset-name", "boxes")
    page.set("#importer-table-name", "first")
    page.set("#importer-description", "Boxes of pets")
    page.frame.wait_for_function(
        "() => document.getElementById('importer-makes').textContent === 'Makes the dataset boxes.'"
    )
    assert _import(page) == _body(
        "csv_detection",
        csv_path=str(csv),
        image_folder=str(folder),
        dataset_name="boxes",
        table_name="first",
        description="Boxes of pets",
        alias_token="IMAGES",
        title="boxes · CSV detection",
        **_alias(folder),
    )


def test_another_format_takes_none_of_the_last_ones_sources(page: PluginPage, data: Path) -> None:
    yaml = yolo_dataset(data)
    folder = class_folders(data / "by-class")
    _choose(page, "yolo")
    page.set("#importer-project", "Pets")
    page.set("#importer-dataset-yaml", str(yaml))
    page.frame.wait_for_selector(LISTED)
    page.frame.select_option("#importer-task", "pose")
    _choose(page, "coco")
    # A COCO import knows no pose labels.
    assert page.frame.input_value("#importer-task") == "detection"
    assert _splits(page) == []
    _choose(page, "folder")
    page.set("#importer-folder-path", str(folder))
    page.frame.wait_for_function(
        "() => document.getElementById('importer-makes').textContent === 'Makes the dataset by-class.'"
    )
    assert _import(page) == _body(
        "folder", folder_path=str(folder), alias_token="BY_CLASS", title="by-class · Image folder", **_alias(folder)
    )


def test_the_alias_follows_the_source_until_it_is_edited(page: PluginPage, data: Path) -> None:
    folder = class_folders(data)
    _choose(page, "folder")
    page.set("#importer-project", "Pets")
    assert page.frame.input_value("#importer-alias-token") == "PETS"
    page.set("#importer-folder-path", str(folder / "cat"))
    page.frame.wait_for_function(
        f"() => document.getElementById('importer-alias-folder').value === {str(folder / 'cat')!r}"
    )
    assert page.frame.input_value("#importer-alias-token") == "CAT"
    # A source root a person names stays through another source; the name is suggested from it.
    page.set("#importer-alias-folder", str(folder))
    assert page.frame.input_value("#importer-alias-token") == "PETS"
    page.set("#importer-folder-path", str(folder / "dog"))
    page.frame.wait_for_function(
        "() => document.getElementById('importer-makes').textContent === 'Makes the dataset dog.'"
    )
    body = _import(page)
    assert (body["alias_folder"], body["alias_source_folder"], body["alias_token"]) == (
        str(folder),
        str(folder / "dog"),
        "PETS",
    )
    # Cleared, it follows the source again.
    page.set("#importer-alias-folder", "")
    assert page.frame.input_value("#importer-alias-folder") == str(folder / "dog")
    assert page.frame.input_value("#importer-alias-token") == "DOG"


def test_the_page_opens_in_the_project_it_was_opened_from(data: Path) -> None:
    folder = class_folders(data)
    context = {"projectName": "Pets"}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        assert page.frame.input_value("#importer-project") == "Pets"
        _choose(page, "folder")
        page.set("#importer-folder-path", str(folder))
        page.frame.wait_for_function("() => /Makes/.test(document.getElementById('importer-makes').textContent)")
        assert _import(page) == _body("folder", folder_path=str(folder), title="pets · Image folder", **_alias(folder))
        assert page.errors == []


def test_a_kept_form_comes_back_with_its_ticks_and_its_edited_alias(data: Path) -> None:
    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        with open_page(harness, capabilities=["keep"]) as page:
            _choose(page, "yolo")
            page.set("#importer-project", "Pets")
            page.set("#importer-dataset-yaml", str(yaml))
            page.frame.wait_for_selector(LISTED)
            page.frame.uncheck(_tick("val"))
            page.set("#importer-alias-folder", str(data.parent))
            page.set("#importer-alias-token", "MINE")
            page.hub.wait_for_function("() => kept && kept.alias_token === 'MINE'")
            kept = page.kept()
            assert kept is not None and page.errors == []
        # The wizard's fields and the project-root select are no part of the kept form.
        assert not [key for key in kept if "csv" in key and key != "csv_path"]
        assert "importer-project-root" not in kept
        assert kept["splits"] == "train\ntest"
        with open_page(harness, capabilities=["keep"], state=kept) as page:
            page.frame.wait_for_selector(LISTED)
            ticked = page.frame.eval_on_selector_all(f"{LISTED} input", "boxes => boxes.map(box => box.checked)")
            assert ticked == [True, False, True]
            assert page.frame.get_attribute('.format-card[data-format="yolo"]', "aria-pressed") == "true"
            expected = _body(
                "yolo",
                dataset_yaml=str(yaml),
                splits="train\ntest",
                alias_token="MINE",
                title="pets · YOLO · train, test",
                alias_folder=str(data.parent),
                alias_source_folder=str(data),
            )
            assert _import(page) == expected
            assert page.errors == []


PETS_CSV = "image,kind,grade\n/data/pets/a.jpg,dog,3\n/data/pets/b.jpg,cat,1\n"


@pytest.fixture
def wizard_page() -> Any:
    """The page, with the wizard's upload carried to the plugin.

    The page harness passes what the page asks of Compute as JSON, which holds no file: the upload is answered
    here, with the file the tests upload.
    """
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as opened:

        def upload(route: Any) -> None:
            asked = json.loads(route.request.post_data or "{}")
            if not isinstance(asked.get("body"), dict):
                route.fallback()
                return
            boundary = "pets-boundary"
            content = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="data"; filename="pets.csv"\r\n'
                f"Content-Type: text/csv\r\n\r\n{PETS_CSV}\r\n--{boundary}--\r\n"
            ).encode()
            response = harness.call(
                "POST",
                "/csv/parse",
                content=content,
                headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            )
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

        opened.hub.route("https://hub.test/compute", upload)
        yield opened
        assert opened.errors == []


def _upload_pets(page: PluginPage, tmp_path: Path) -> None:
    """Upload a small CSV in the wizard's first step and wait for its preview."""
    file = tmp_path / "pets.csv"
    file.write_text(PETS_CSV, encoding="utf-8")
    _choose(page, "csv")
    page.frame.set_input_files("#importer-csv-file-input", str(file))
    page.frame.wait_for_selector("#importer-csv-preview-area", state="visible")


def test_the_wizard_shows_an_uploaded_files_columns_and_starts_a_table_of_those_ticked(
    wizard_page: PluginPage, tmp_path: Path
) -> None:
    page = wizard_page
    _upload_pets(page, tmp_path)
    assert page.frame.inner_text("#importer-csv-file-info") == "pets.csv — 2 rows, 3 columns"
    assert page.frame.inner_text("#importer-csv-row-count") == "(2 rows, showing first 2)"
    page.frame.click("#importer-csv-next-1")
    why = "Tick at least one column to enable Next: Output & Execute."
    assert page.frame.inner_text("#importer-csv-next-2-why") == why
    names = page.frame.eval_on_selector_all(
        "#importer-csv-col-list .importer-csv-col-name", "els => els.map(el => el.textContent)"
    )
    assert names == ["image", "kind", "grade"]
    page.frame.check('[data-col-toggle="0"]')
    page.frame.select_option('[data-col-type="0"]', "image_url")
    page.frame.check('[data-col-toggle="2"]')
    page.frame.check('[data-col-cat="2"]')
    page.frame.fill('[data-col-label="2-3"]', "high")
    page.frame.dispatch_event('[data-col-label="2-3"]', "change")
    page.frame.click("#importer-csv-next-2")
    assert page.frame.inner_text("#importer-csv-execute-why") == "Enter a project name to enable Import."
    page.set("#importer-csv-project", "Pets")
    page.set("#importer-csv-dataset", "pets")
    page.frame.wait_for_function("() => !document.getElementById('importer-csv-execute-btn').disabled")
    page.frame.click("#importer-csv-execute-btn")
    page.hub.wait_for_timeout(200)
    (body,) = page.started()
    session = body.pop("session_id")
    assert session and body == {
        "format": "csv",
        "mode": "create_new",
        "selected_columns": [
            {"index": 0, "name": "image", "type": "image_url", "categorical": False, "labels": {}},
            {"index": 2, "name": "grade", "type": "int", "categorical": True, "labels": {"3": "high"}},
        ],
        "project_name": "Pets",
        "dataset_name": "pets",
        "table_name": "",
        "description": "",
        "alias_token": "PETS",
        "alias_folder": "",
        "project_root_url": "",
    }


def test_the_wizard_adds_columns_to_a_table(wizard_page: PluginPage, tmp_path: Path) -> None:
    page = wizard_page
    _upload_pets(page, tmp_path)
    page.frame.click("#importer-csv-next-1")
    page.frame.click("#importer-csv-sel-all")
    page.frame.click("#importer-csv-next-2")
    page.frame.click('.importer-csv-mode-btn[data-mode="extend_existing"]')
    assert page.frame.inner_text("#importer-csv-execute-why") == "Enter the source table URL to enable Import."
    page.set("#importer-csv-extend-url", "s3://b/projects/Pets/datasets/pets/tables/initial")
    page.frame.wait_for_function("() => !document.getElementById('importer-csv-execute-btn').disabled")
    page.frame.click("#importer-csv-execute-btn")
    page.hub.wait_for_timeout(200)
    (body,) = page.started()
    assert body.pop("session_id")
    assert [column["name"] for column in body.pop("selected_columns")] == ["image", "kind", "grade"]
    assert body == {
        "format": "csv",
        "mode": "extend_existing",
        "table_url": "s3://b/projects/Pets/datasets/pets/tables/initial",
        "output_table_name": "extended",
        "description": "",
    }
