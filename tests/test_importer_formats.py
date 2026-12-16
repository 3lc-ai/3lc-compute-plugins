# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What an import reads of a YOLO YAML and a COCO annotations path, on disk and in a bucket."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from tlc_plugin_sdk.shared import url_utils as pu

from tlc_plugin_importer import formats

YAML = "path: s3://b/datasets/coco128\ntrain: images/train\nval: images/val\nnames: [person, bike]\n"


def _yaml(tmp_path: Path, text: str, name: str = "coco8.yaml") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_a_yamls_splits_are_the_ones_it_lists_in_the_order_they_are_imported(tmp_path: Path) -> None:
    yolo = formats.read_yolo(_yaml(tmp_path, "test: images/test\ntrain: images/train\nnames: [a, b]\n"))
    assert list(yolo.images) == ["train", "test"]
    assert yolo.name == "coco8"
    assert (yolo.categories, yolo.class_count, yolo.class_names) == ({0: "a", 1: "b"}, 2, ["a", "b"])


def test_a_yaml_names_its_dataset_without_a_split(tmp_path: Path) -> None:
    assert formats.read_yolo(_yaml(tmp_path, "train: images\n", "pets_train.yaml")).name == "pets"
    assert formats.read_yolo(_yaml(tmp_path, "path: /data/cars-val\ntrain: images\n")).name == "cars"


def test_a_yaml_without_a_split_lists_none(tmp_path: Path) -> None:
    assert formats.read_yolo(_yaml(tmp_path, "names: [a, b]\n")).images == {}


def test_a_yaml_that_counts_its_classes_names_none(tmp_path: Path) -> None:
    yolo = formats.read_yolo(_yaml(tmp_path, "train: images\nnc: 3\n"))
    assert (yolo.categories, yolo.class_count, yolo.class_names) == (None, 3, [])


def test_a_missing_yaml_and_one_that_is_no_mapping_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        formats.read_yolo(str(tmp_path / "missing.yaml"))
    with pytest.raises(formats.NotYoloYaml, match="it holds no keys such as train, val and names"):
        formats.read_yolo(_yaml(tmp_path, "- a\n- b\n"))


def test_a_yaml_in_a_bucket_resolves_to_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pu, "read_text", lambda v, **kw: YAML)
    yolo = formats.read_yolo("s3://b/datasets/coco128/data.yaml")
    assert yolo.images == {"train": "s3://b/datasets/coco128/images/train", "val": "s3://b/datasets/coco128/images/val"}
    assert (yolo.root, yolo.name, yolo.categories) == ("s3://b/datasets/coco128", "coco128", {0: "person", 1: "bike"})


def test_a_yaml_without_a_path_is_relative_to_where_it_sits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pu, "read_text", lambda v, **kw: "train: images/train\nval: ../shared/val\nnc: 2\n")
    yolo = formats.read_yolo("s3://b/ds/data.yaml")
    # A bucket path is not normalised: it is a key.
    assert (yolo.images["val"], yolo.root) == ("s3://b/ds/../shared/val", "s3://b/ds")


def test_a_local_yaml_resolves_on_disk(tmp_path: Path) -> None:
    (tmp_path / "images" / "val").mkdir(parents=True)
    yolo = formats.read_yolo(_yaml(tmp_path, "train: images/train\nval: images/val\nnames:\n  0: cat\n", "data.yaml"))
    assert yolo.images["val"] == str((tmp_path / "images" / "val").resolve())
    assert yolo.root == str(tmp_path.resolve())


def test_a_yolo_table_may_have_its_data_in_a_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """tlc refuses a YOLO table whose source is remote, on every load, unless the table was made with the flag."""
    calls: list[dict[str, Any]] = []

    def from_yolo_url(images_url: str, **kwargs: Any) -> Any:
        calls.append({"images_url": images_url, **kwargs})
        return types.SimpleNamespace(url="s3://bucket/p/datasets/d/tables/initial", row_count=3)

    monkeypatch.setitem(
        sys.modules, "tlc", types.SimpleNamespace(Table=types.SimpleNamespace(from_yolo_url=from_yolo_url))
    )
    made = formats.make_yolo(
        formats.Target("p", "d", "initial", "", "s3://bucket"),
        images_url="s3://bucket/data/test/images",
        categories=None,
        task="detection",
    )
    assert (made.url, made.rows) == ("s3://bucket/p/datasets/d/tables/initial", 3)
    assert calls[0]["images_url"] == "s3://bucket/data/test/images"
    assert calls[0]["allow_fetch_remote_data"] is True


def test_coco_images_are_found_beside_annotations_in_a_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pu, "is_folder", lambda v: v in {"s3://b/coco/images/val2017"})
    found = formats.infer_coco_images_folder("s3://b/coco/annotations/instances_val2017.json")
    assert found == "s3://b/coco/images/val2017"
    assert formats.infer_coco_images_folder("s3://b/coco/annotations/captions_train2017.json") == ""


def test_a_coco_folder_in_a_bucket_is_scanned_by_annotation_type(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pu, "is_file", lambda v: False)
    monkeypatch.setattr(pu, "is_folder", lambda v: v in {"s3://b/coco/annotations", "s3://b/coco/images/val2017"})
    monkeypatch.setattr(
        pu,
        "iter_files",
        lambda v, **kw: [
            "s3://b/coco/annotations/instances_val2017.json",
            "s3://b/coco/annotations/captions_val2017.json",
        ],
    )
    out = formats.scan_coco("s3://b/coco/annotations/")
    assert (out["name"], out["root"], out["default_type"], out["single"]) == ("coco", "s3://b/coco", "instances", False)
    assert [entry["type"] for entry in out["types"]] == ["captions", "instances"]
    assert out["splits"] == [
        {
            "split": "val",
            "file": "s3://b/coco/annotations/instances_val2017.json",
            "images_hint": "s3://b/coco/images/val2017",
        }
    ]


def test_a_coco_folder_of_split_subfolders_is_scanned(tmp_path: Path) -> None:
    for split in ("train", "test"):
        (tmp_path / "pets" / split).mkdir(parents=True)
        (tmp_path / "pets" / split / "_annotations.coco.json").write_text("{}", encoding="utf-8")
    out = formats.scan_coco(str(tmp_path / "pets"))
    assert (out["name"], out["root"], out["types"]) == ("pets", str(tmp_path / "pets"), [])
    assert [(entry["split"], entry["images_hint"]) for entry in out["splits"]] == [
        ("train", str(tmp_path / "pets" / "train")),
        ("test", str(tmp_path / "pets" / "test")),
    ]


def test_a_path_without_coco_annotations_says_so(tmp_path: Path) -> None:
    assert formats.scan_coco(str(tmp_path))["error"] == f"No JSON files found in {tmp_path}"
    assert formats.scan_coco(str(tmp_path / "gone"))["error"].startswith("Not a directory or JSON file")


def test_image_dimensions_read_a_url(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (7, 3)).save(buf, format="PNG")
    monkeypatch.setattr(pu, "read_bytes", lambda v: buf.getvalue())
    assert formats.image_dimensions("s3://b/x.png") == (7, 3)


@pytest.mark.parametrize(
    ("error", "starts"),
    [
        (FileExistsError("Table already exists at s3://b/p"), "The table 'pets/initial' may already exist"),
        (RuntimeError("io: No such file or directory (os error 2)"), "Could not find '/data/pets'."),
        (PermissionError("[Errno 13] no access"), "Permission denied reading '/data/pets'."),
        (RuntimeError("segfault in 0x7f"), "The import failed: try again"),
    ],
)
def test_a_failure_says_what_to_do_and_never_what_was_raised(error: Exception, starts: str) -> None:
    sentence = formats.failure_sentence(error, formats.Target("Pets", "pets", "initial", "", None), "/data/pets")
    assert sentence.startswith(starts)
    assert str(error) not in sentence
