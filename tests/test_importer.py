# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Import: one request model for its page, its job and its MCP tool; the check says what an import makes."""

from __future__ import annotations

import threading
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from _importer_data import FakeTlc, class_folders, coco_dataset, coco_file, detection_csv, picture, yolo_dataset
from tlc_plugin_sdk import JobContext
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.request import Checked, RequestProblems, validate_request

import tlc_plugin_importer as imp
from tlc_plugin_importer.formats import machine_name
from tlc_plugin_importer.plan import SOURCE_LABELS, Item, plan_import
from tlc_plugin_importer.request import REQUIRED_SOURCES, ImportRequest

PLUGIN_DIR = Path(imp.__file__).parent
#: What the check says of the YAML "[1, 2".
BROKEN_YAML = (
    "The file can't be read as a YOLO dataset YAML: expected ',' or ']', but got '<stream end>' on line 1; "
    "correct it, or choose another YAML file"
)


def _image_folder(item: Item) -> str:
    """The images folder the plan gave the call that makes an item's table."""
    assert isinstance(item.make, partial)
    return item.make.keywords["image_folder"]


def _request(**fields: Any) -> ImportRequest:
    request = validate_request(ImportRequest, fields)
    assert isinstance(request, ImportRequest)
    return request


def _refusal(**fields: Any) -> RequestProblems:
    with pytest.raises(RequestProblems) as refused:
        plan_import(_request(**fields))
    return refused.value


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path.resolve() / "pets"


# ── The request ─────────────────────────────────────────────────────────


def test_a_request_needs_only_its_format_and_its_source() -> None:
    request = _request(format="folder", folder_path="/data/pets")
    assert request.model_dump() == {
        "format": "folder",
        "dataset_yaml": "",
        "annotations_file": "",
        "image_folder": "",
        "folder_path": "/data/pets",
        "csv_path": "",
        "splits": [],
        "annotation_type": "",
        "task": "detection",
        "modality": "classification",
        "project": "",
        "dataset_name": "",
        "table_name": "",
        "description": "",
        "alias_token": "",
        "alias_folder": "",
        "alias_source_folder": "",
    }


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    request = _request(format="folder", folder_path="/data/pets", project_name="Pets", project_root_url="s3://b/p")
    assert request.project == ""
    with pytest.raises(RequestProblems, match="colour: Extra inputs are not permitted"):
        _request(format="folder", folder_path="/data/pets", colour="red")


def test_the_pages_values_are_taken_as_it_types_them() -> None:
    request = _request(format="yolo", dataset_yaml="  ~/pets/pets.yaml ", splits="train\n\n val \n")
    assert request.dataset_yaml == str(Path("~/pets/pets.yaml").expanduser())
    assert request.splits == ["train", "val"]
    assert _request(format="folder", folder_path=" s3://b/data/pets/ ").folder_path == "s3://b/data/pets"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"format": "yolo"}, "Give the dataset's YAML file (dataset_yaml)"),
        ({"format": "coco", "annotations_file": "/d/a.json", "task": "pose"}, "A COCO import reads detection or"),
        ({"format": "folder", "folder_path": "pets"}, "folder_path: Give an absolute path or a bucket URL, not 'pets'"),
        (
            {"format": "folder", "folder_path": "/d", "dataset_name": "a/b"},
            "dataset_name: A 3LC name cannot hold “/”; give a name without it",
        ),
        (
            {"format": "folder", "folder_path": "/d", "table_name": ".."},
            "table_name: A 3LC name cannot hold “.”; give a name without it",
        ),
    ],
)
def test_each_format_asks_for_its_own_fields(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(RequestProblems) as refused:
        _request(**fields)
    assert str(refused.value).startswith(message)


def test_a_released_pages_body_is_still_taken() -> None:
    """The Import page of released versions starts one job per split, with keys the model has no field for."""
    request = _request(
        format="yolo",
        dataset_yaml="/data/pets.yaml",
        split="val",
        task="detection",
        project_name="Pets",
        dataset_name="pets_val",
        table_name="",
        description="",
        alias_enabled="true",
        alias_token="PETS",
        alias_folder="/data",
    )
    assert (request.splits, request.names_as_given, request.alias_off) == (["val"], True, False)
    assert _request(format="folder", folder_path="/d", alias_enabled="false").alias_off
    assert not _request(format="folder", folder_path="/d").names_as_given


def test_the_title_names_the_dataset_the_format_and_the_splits() -> None:
    assert _request(format="yolo", dataset_yaml="/data/pets.yaml").title() == "pets · YOLO"
    assert _request(format="yolo", dataset_yaml="/d/p.yaml", dataset_name="cats", splits=["train", "val"]).title() == (
        "cats · YOLO · train, val"
    )
    assert _request(format="folder", folder_path="/data/pets").title() == "pets · Image folder"
    wizard = _request(format="csv", session_id="abc", output_table_name="extended")
    assert wizard.title() == "extended · CSV / Excel"


def test_the_wizards_import_needs_the_file_its_page_uploaded() -> None:
    with pytest.raises(ValueError, match="A CSV / Excel import runs only from the Import page"):
        _request(format="csv", project="Pets", dataset_name="pets")


def test_the_wizards_own_values_are_not_reported_with_the_job() -> None:
    request = _request(format="csv", session_id="abc", selected_columns=[{"index": 0, "name": "a", "type": "int"}])
    assert request.selected_columns and "session_id" not in request.model_dump()


# ── The plan: YOLO ──────────────────────────────────────────────────────


def test_a_yolo_import_makes_a_dataset_for_every_split_the_yaml_lists(data: Path) -> None:
    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    plan = plan_import(_request(format="yolo", dataset_yaml=str(yaml)))
    assert [(item.split, item.dataset, item.source) for item in plan.items] == [
        ("train", "pets_train", str(data / "images" / "train")),
        ("val", "pets_val", str(data / "images" / "val")),
        ("test", "pets_test", str(data / "images" / "test")),
    ]
    assert plan.facts() == {
        "dataset name": "pets",
        "datasets": ["pets_train", "pets_val", "pets_test"],
        "alias root": str(data),
        "splits": ["train", "val", "test"],
        "classes": 2,
        "class names": ["cat", "dog"],
    }
    assert plan.page() == {"splits": ["train", "val", "test"]}, "the page lists them to tick"


def test_a_yolo_import_takes_the_splits_and_the_name_it_is_given(data: Path) -> None:
    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    plan = plan_import(_request(format="yolo", dataset_yaml=str(yaml), splits=["test", "train"], dataset_name="cats"))
    assert [item.dataset for item in plan.items] == ["cats_train", "cats_test"]
    assert plan.facts()["splits"] == ["train", "val", "test"]  # what was found, not what was asked for


def test_a_released_pages_one_split_goes_into_the_dataset_it_names(data: Path) -> None:
    yaml = yolo_dataset(data)
    plan = plan_import(_request(format="yolo", dataset_yaml=str(yaml), split="val", dataset_name="pets_val"))
    assert [(item.split, item.dataset) for item in plan.items] == [("val", "pets_val")]


def test_a_split_the_yaml_lacks_is_refused_with_the_splits_found(data: Path) -> None:
    refusal = _refusal(format="yolo", dataset_yaml=str(yolo_dataset(data)), splits=["train", "test"])
    assert refusal.problems == [{"field": "splits", "message": "Choose from the splits found: train, val"}]
    assert refusal.facts["splits"] == ["train", "val"] and refusal.facts["dataset name"] == "pets"
    assert refusal.page == {"splits": ["train", "val"]}, "the page lists them to tick again"


def test_a_yaml_that_cannot_be_read_or_lists_no_split_is_refused(data: Path) -> None:
    refusal = _refusal(format="yolo", dataset_yaml=str(data / "missing.yaml"))
    (problem,) = refusal.problems
    assert problem["field"] == "dataset_yaml"
    assert problem["message"].startswith("The file can't be read as a YOLO dataset YAML on ")
    assert problem["message"].endswith(": choose a YAML file that exists there")
    data.mkdir(parents=True)
    # A file that is there and is no YOLO dataset YAML says what is wrong in it.
    for text, why in [
        ("train: images\nval: [a\nnames: [cat]\n", "expected ',' or ']', but got ':' on line 3"),
        ("- train\n- val\n", "it holds no keys such as train, val and names"),
        (b"\x89PNG\r\n\x1a\n\xff", "it is not a text file"),
    ]:
        broken = data / "broken.yaml"
        broken.write_bytes(text if isinstance(text, bytes) else text.encode())
        refusal = _refusal(format="yolo", dataset_yaml=str(broken))
        message = f"The file can't be read as a YOLO dataset YAML: {why}; correct it, or choose another YAML file"
        assert refusal.problems == [{"field": "dataset_yaml", "message": message}]
    (data / "empty.yaml").write_text("names: [cat]\n", encoding="utf-8")
    refusal = _refusal(format="yolo", dataset_yaml=str(data / "empty.yaml"))
    assert refusal.problems == [
        {"field": "dataset_yaml", "message": "The YAML lists no train, val or test split: choose one that does"}
    ]
    assert refusal.facts["splits"] == []


# ── The plan: COCO ──────────────────────────────────────────────────────


def test_a_coco_folder_makes_a_dataset_for_every_split_with_its_own_images(data: Path) -> None:
    annotations = coco_dataset(data)
    plan = plan_import(_request(format="coco", annotations_file=str(annotations)))
    assert [(item.split, item.dataset, item.source) for item in plan.items] == [
        ("train", "pets_train", str(annotations / "instances_train2017.json")),
        ("val", "pets_val", str(annotations / "instances_val2017.json")),
    ]
    assert [_image_folder(item) for item in plan.items] == [
        str(data / "images" / "train2017"),
        str(data / "images" / "val2017"),
    ]
    assert plan.facts() == {
        "dataset name": "pets",
        "datasets": ["pets_train", "pets_val"],
        # Above every split's images: one alias serves them all.
        "alias root": str(data),
        "annotation types": {"instances": 2},
        "annotation type": "instances",
        "splits": ["train", "val"],
        "files": ["instances_train2017.json → images/train2017", "instances_val2017.json → images/val2017"],
        "takes an images folder": False,
    }
    assert plan.page() == {"splits": ["train", "val"]}
    chosen = plan_import(_request(format="coco", annotations_file=str(annotations), splits=["val"]))
    assert [item.dataset for item in chosen.items] == ["pets_val"]


def test_one_coco_file_goes_into_the_dataset_named_or_one_named_after_its_split(data: Path) -> None:
    file = coco_dataset(data) / "instances_val2017.json"
    plan = plan_import(_request(format="coco", annotations_file=str(file)))
    assert [(item.split, item.dataset) for item in plan.items] == [("val", "pets_val")]
    assert _image_folder(plan.items[0]) == str(data / "images" / "val2017")
    facts = plan.facts()
    assert (facts["alias root"], facts["images folder"]) == (str(data / "images" / "val2017"),) * 2
    assert plan.page() == {}, "one file is one dataset: no splits to tick"
    # A released page's body names the dataset with its split already.
    named = plan_import(_request(format="coco", annotations_file=str(file), dataset_name="pets_val"))
    assert [item.dataset for item in named.items] == ["pets_val"]


def test_one_coco_file_reads_the_images_folder_it_is_given(data: Path) -> None:
    file = coco_dataset(data) / "instances_val2017.json"
    plan = plan_import(_request(format="coco", annotations_file=str(file), image_folder=str(data / "other")))
    assert _image_folder(plan.items[0]) == str(data / "other")
    assert plan.alias_root == str(data / "other")


def test_a_coco_file_without_images_beside_it_asks_for_the_folder(data: Path) -> None:
    file = coco_file(data / "labels" / "boxes.json", ["a.jpg"])
    refusal = _refusal(format="coco", annotations_file=str(file))
    assert refusal.problems == [
        {"field": "image_folder", "message": "Give the folder of the images: none was found beside boxes.json"}
    ]
    plan = plan_import(_request(format="coco", annotations_file=str(file), image_folder=str(data)))
    # A file that names no split is known by its own name, and its dataset by the folder above.
    assert [(item.split, item.dataset) for item in plan.items] == [("boxes", "pets")]


def test_a_coco_folder_of_several_annotation_types_imports_instances_or_the_type_asked_for(data: Path) -> None:
    annotations = coco_dataset(data)
    coco_file(annotations / "captions_train2017.json", ["train0.jpg"])
    plan = plan_import(_request(format="coco", annotations_file=str(annotations)))
    assert plan.facts()["annotation types"] == {"captions": 1, "instances": 2}
    assert [item.dataset for item in plan.items] == ["pets_train", "pets_val"]
    captions = plan_import(_request(format="coco", annotations_file=str(annotations), annotation_type="captions"))
    assert [item.source for item in captions.items] == [str(annotations / "captions_train2017.json")]
    refusal = _refusal(format="coco", annotations_file=str(annotations), annotation_type="keypoints")
    assert refusal.problems == [
        {"field": "annotation_type", "message": "Choose from the annotation types found: captions, instances"}
    ]
    assert refusal.facts["annotation types"] == {"captions": 1, "instances": 2}


def test_a_path_without_coco_annotations_is_refused_with_what_to_point_at(data: Path) -> None:
    data.mkdir(parents=True)
    (problem,) = _refusal(format="coco", annotations_file=str(data)).problems
    assert problem["field"] == "annotations_file"
    assert problem["message"].startswith("No COCO annotations were found here on ")
    assert "choose a .json file, a folder of .json files" in problem["message"]


# ── The plan: folders and the CSV of boxes ──────────────────────────────


def test_a_folder_or_a_csv_names_its_dataset_and_is_not_read_by_the_check(data: Path) -> None:
    """The check runs on the Compute Service's host; the job may read the folder on a node."""
    for format_name in ("folder", "unlabeled"):
        plan = plan_import(_request(format=format_name, folder_path=str(data / "nowhere")))
        assert plan.facts() == {
            "dataset name": "nowhere",
            "datasets": ["nowhere"],
            "alias root": str(data / "nowhere"),
        }
    plan = plan_import(_request(format="csv_detection", csv_path="/data/boxes.csv", image_folder="/data/images"))
    assert plan.facts() == {"dataset name": "boxes", "datasets": ["boxes"], "alias root": "/data/images"}
    named = plan_import(_request(format="folder", folder_path="/data/pets", dataset_name="cats"))
    assert named.facts()["datasets"] == ["cats"]


def test_the_wizards_import_has_no_plan() -> None:
    assert imp.ImportPlugin().check(_request(format="csv", session_id="abc")) == Checked(facts={}, page={})


@pytest.mark.parametrize(("format_name", "field"), [("yolo", "dataset_yaml"), ("coco", "annotations_file")])
def test_the_check_only_says_so_when_the_listed_source_is_not_on_its_machine(
    data: Path, format_name: str, field: str
) -> None:
    """The check runs on the Compute Service's host; a node the import runs on may hold the source."""
    request = _request(format=format_name, **{field: str(data / "nowhere")})
    assert imp.ImportPlugin().check(request) == {"not found on": machine_name()}


def test_the_check_refuses_a_listed_source_that_is_there_and_cannot_be_read(data: Path) -> None:
    data.mkdir(parents=True)
    broken = data / "broken.yaml"
    broken.write_text("[1, 2", encoding="utf-8")
    with pytest.raises(RequestProblems) as refused:
        imp.ImportPlugin().check(_request(format="yolo", dataset_yaml=str(broken)))
    assert refused.value.problems == [{"field": "dataset_yaml", "message": BROKEN_YAML}]


def test_a_coco_file_or_a_folder_whose_files_bring_no_images_takes_an_images_folder(data: Path) -> None:
    annotations = coco_dataset(data)
    one = plan_import(_request(format="coco", annotations_file=str(annotations / "instances_val2017.json")))
    assert one.facts()["takes an images folder"] is True
    bare = data / "lone" / "annotations"  # no images folder beside it
    coco_file(bare / "instances_val2017.json", ["val0.jpg"])
    refusal = _refusal(format="coco", annotations_file=str(bare))
    (problem,) = refusal.problems
    assert problem["field"] == "image_folder"
    assert problem["message"] == "Give the folder of the images: none was found beside instances_val2017.json"
    assert refusal.facts["takes an images folder"] is True
    assert refusal.page == {}
    given = plan_import(_request(format="coco", annotations_file=str(bare), image_folder=str(data / "images")))
    assert [_image_folder(item) for item in given.items] == [str(data / "images")]


def test_a_coco_folder_alias_covers_the_images_folder_it_is_given(data: Path) -> None:
    bare = data / "lone" / "annotations"  # two files, no images folder beside either
    coco_file(bare / "instances_train2017.json", ["train0.jpg"])
    coco_file(bare / "instances_val2017.json", ["val0.jpg"])
    given = data / "mnt" / "images"
    plan = plan_import(_request(format="coco", annotations_file=str(bare), image_folder=str(given)))
    assert [_image_folder(item) for item in plan.items] == [str(given)] * 2
    assert plan.alias_root == str(given), "the folder the images are read from, not the one above the annotations"


def test_a_coco_folder_alias_covers_both_the_images_found_and_the_folder_given(data: Path) -> None:
    annotations = data / "annotations"
    coco_file(annotations / "instances_train2017.json", ["train0.jpg"])
    picture(data / "train2017" / "train0.jpg")  # found beside the annotations
    coco_file(annotations / "instances_val2017.json", ["val0.jpg"])  # none found: the folder given serves it
    given = data.parent / "elsewhere"
    plan = plan_import(_request(format="coco", annotations_file=str(annotations), image_folder=str(given)))
    assert [_image_folder(item) for item in plan.items] == [
        str(data / "train2017"),
        str(given),
    ]
    assert plan.alias_root == str(data.parent), "the folder both share"


def test_one_coco_file_in_a_folder_is_named_and_read_as_given(data: Path) -> None:
    annotations = coco_dataset(data, splits=("train",))
    plan = plan_import(
        _request(format="coco", annotations_file=str(annotations), dataset_name="pets", image_folder=str(data / "c"))
    )
    assert [(item.dataset, _image_folder(item)) for item in plan.items] == [("pets", str(data / "c"))]
    assert plan.alias_root == str(data / "c")
    suggested = plan_import(_request(format="coco", annotations_file=str(annotations)))
    assert [(item.dataset, _image_folder(item)) for item in suggested.items] == [
        ("pets_train", str(data / "images" / "train2017"))
    ]
    assert suggested.alias_root == str(data / "images" / "train2017")


def test_the_sources_a_format_requires_each_have_a_label() -> None:
    assert {name for names in REQUIRED_SOURCES.values() for name in names} | {"image_folder"} == set(SOURCE_LABELS)


# ── The job ─────────────────────────────────────────────────────────────


def _run(body: dict[str, Any]) -> list[dict[str, Any]]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        return harness.run_job(body)


def _outputs(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {event["name"]: event["value"] for event in events if event["event"] == "output"}


def test_an_import_of_several_splits_is_one_job_that_reports_every_table(fake_tlc: FakeTlc, data: Path) -> None:
    yaml = yolo_dataset(data)
    events = _run({"format": "yolo", "dataset_yaml": str(yaml), "project": "Pets", "table_name": "first"})
    assert events[-1]["event"] == "done", events[-1]
    assert [kwargs["dataset_name"] for _, kwargs in fake_tlc.made] == ["pets_train", "pets_val"]
    outputs = _outputs(events)
    assert outputs["title"] == "pets · YOLO"
    assert outputs["tables"] == [
        {
            "split": split,
            "dataset": f"pets_{split}",
            "name": "first",
            "url": f"s3://bucket/projects/Pets/datasets/pets_{split}/tables/first",
            "rows": 3,
        }
        for split in ("train", "val")
    ]
    # Open opens the first table, from the moment it lands.
    assert [event["run_url"] for event in events if event["event"] == "result"] == [outputs["tables"][0]["url"]]
    assert outputs["summary"] == {
        "message": "Imported 2 datasets into Pets: pets_train (3 rows), pets_val (3 rows).",
        "details": {"project": "Pets", "datasets": 2, "rows": 6},
    }
    # One alias for the import, on the dataset's root.
    assert [alias["read_folder"] for alias in fake_tlc.aliases] == [str(data)]


def test_an_import_of_one_table_says_what_its_format_found(fake_tlc: FakeTlc, data: Path) -> None:
    csv, folder = detection_csv(data)
    events = _run({"format": "csv_detection", "csv_path": str(csv), "image_folder": str(folder), "project": "Pets"})
    assert _outputs(events)["summary"] == {
        "message": "Created table 'initial' with 2 images and 5 bounding boxes.",
        "details": {"project": "Pets", "dataset": "boxes", "rows": 2, "boxes": 5, "classes": 2, "skipped images": 1},
    }


def test_the_project_is_the_requests_or_the_one_a_released_page_was_opened_for(fake_tlc: FakeTlc, data: Path) -> None:
    folder = class_folders(data)
    _run({"format": "folder", "folder_path": str(folder), "project": "Mine", "project_name": "Launched"})
    released = {"format": "folder", "folder_path": str(folder), "alias_enabled": "false"}
    _run({**released, "project_name": "Launched"})
    assert [kwargs["project_name"] for _, kwargs in fake_tlc.made] == ["Mine", "Launched"]
    terminal = _run({"format": "folder", "folder_path": str(folder), "project_name": "Launched"})[-1]
    assert (terminal["event"], terminal["message"]) == ("error", "project: Give the project to import into")
    terminal = _run(released)[-1]
    assert (terminal["event"], terminal["message"]) == ("error", "Give the project to import into (project)")
    assert len(fake_tlc.made) == 2


def test_an_import_without_a_project_is_refused_by_the_check_the_tool_states_it(data: Path) -> None:
    """An import needs its project, so the check refuses one without it and the tool lists it as required."""
    folder = class_folders(data)
    body = {"format": "folder", "folder_path": str(folder)}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        refused = harness.post("/check", json_body=body).json()
        taken = harness.post("/check", json_body={**body, "project": "Pets"}).json()
        # The CSV / Excel wizard sends its project as the host's project_name.
        wizard = harness.post("/check", json_body={"format": "csv", "session_id": "abc"}).json()
    assert (refused["ok"], refused["problems"]) == (
        False,
        [{"field": "project", "message": "Give the project to import into"}],
    )
    assert taken["ok"] and wizard["ok"]
    assert "project" in ImportRequest.model_json_schema()["required"]


def test_a_split_that_fails_ends_the_import_and_keeps_the_tables_made(
    fake_tlc: FakeTlc, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    make = sys.modules["tlc"].Table.from_yolo_url

    def fail_on_val(images_url: str, **kwargs: Any) -> Any:
        if kwargs["dataset_name"] == "pets_val":
            msg = "rust panicked at 0x7f"
            raise RuntimeError(msg)
        return make(images_url, **kwargs)

    monkeypatch.setattr(sys.modules["tlc"].Table, "from_yolo_url", fail_on_val)
    events = _run({"format": "yolo", "dataset_yaml": str(yaml), "project": "Pets"})
    assert events[-1]["event"] == "error"
    assert events[-1]["message"] == "The import failed: try again, and see the Compute Service's log if it fails again"
    outputs = _outputs(events)
    assert [table["dataset"] for table in outputs["tables"]] == ["pets_train"]
    assert outputs["summary"]["message"] == (
        "Imported 1 of 3 datasets into Pets: pets_train (3 rows). pets_val failed."
    )
    assert [kwargs["dataset_name"] for _, kwargs in fake_tlc.made] == ["pets_train"]  # test was not tried


def test_a_stop_is_taken_between_tables(fake_tlc: FakeTlc, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    yaml = yolo_dataset(data, splits=("train", "val", "test"))
    stop = threading.Event()
    make = sys.modules["tlc"].Table.from_yolo_url

    def stop_after(images_url: str, **kwargs: Any) -> Any:
        stop.set()
        return make(images_url, **kwargs)

    monkeypatch.setattr(sys.modules["tlc"].Table, "from_yolo_url", stop_after)
    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", {"project_name": "Pets"}, data, sink=events.append, cancel_event=stop)
    ctx.request = _request(format="yolo", dataset_yaml=str(yaml))
    imp.ImportPlugin().run_job(ctx)
    outputs = _outputs(events)
    assert [table["dataset"] for table in outputs["tables"]] == ["pets_train"]
    assert outputs["summary"]["message"] == (
        "Imported 1 of 3 datasets into Pets: pets_train (3 rows). The import was stopped."
    )


def test_an_import_stopped_before_its_first_table_makes_and_says_nothing(fake_tlc: FakeTlc, data: Path) -> None:
    stop = threading.Event()
    stop.set()
    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", {"project_name": "Pets"}, data, sink=events.append, cancel_event=stop)
    ctx.request = _request(format="yolo", dataset_yaml=str(yolo_dataset(data)))
    imp.ImportPlugin().run_job(ctx)
    assert fake_tlc.made == [] and _outputs(events) == {}
