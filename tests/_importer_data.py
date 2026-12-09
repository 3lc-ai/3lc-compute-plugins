# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Small datasets for the importer's tests, and a stand-in for ``tlc`` that records what an import asks of it."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from tlc_plugin_sdk.shared import aliases

#: Where the stand-in says its tables are.
ROOT = "s3://bucket/projects"


def picture(path: Path, size: tuple[int, int] = (8, 4)) -> Path:
    """Write a small image of ``size`` (width, height)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (200, 30, 30)).save(path)
    return path


def yolo_dataset(root: Path, splits: tuple[str, ...] = ("train", "val"), images: int = 2) -> Path:
    """A YOLO detection dataset of cats and dogs under ``root``; returns its YAML."""
    for split in splits:
        for index in range(images):
            picture(root / "images" / split / f"{split}{index}.jpg")
            label = root / "labels" / split / f"{split}{index}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(f"{index % 2} 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    lines = [
        f"path: {root}",
        *(f"{split}: images/{split}" for split in splits),
        "nc: 2",
        "names:",
        "  0: cat",
        "  1: dog",
    ]
    yaml = root / f"{root.name}.yaml"
    yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml


def coco_file(path: Path, image_names: list[str]) -> Path:
    """A COCO detection file naming ``image_names`` (8x4 each), one box per image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "images": [{"id": i, "file_name": name, "width": 8, "height": 4} for i, name in enumerate(image_names)],
            "annotations": [
                {"id": i, "image_id": i, "category_id": 1 + i % 2, "bbox": [1, 1, 4, 2], "area": 8, "iscrowd": 0}
                for i in range(len(image_names))
            ],
            "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        }),
        encoding="utf-8",
    )
    return path


def coco_dataset(root: Path, splits: tuple[str, ...] = ("train", "val"), images: int = 2) -> Path:
    """A COCO dataset laid out as ``annotations/instances_<split>2017.json`` and ``images/<split>2017``.

    Returns its annotations folder.
    """
    for split in splits:
        names = [f"{split}{index}.jpg" for index in range(images)]
        for name in names:
            picture(root / "images" / f"{split}2017" / name)
        coco_file(root / "annotations" / f"instances_{split}2017.json", names)
    return root / "annotations"


def class_folders(root: Path, classes: tuple[str, ...] = ("cat", "dog"), images: int = 2) -> Path:
    """A folder of images with one subfolder per class."""
    for name in classes:
        for index in range(images):
            picture(root / name / f"{name}{index}.jpg")
    return root


def detection_csv(root: Path) -> tuple[Path, Path]:
    """A CSV of boxes (ImageId, class, bbox) and its image folder: two images with boxes, one named and missing."""
    folder = root / "images"
    picture(folder / "a.png", (10, 20))
    picture(folder / "b.jpg", (10, 20))
    csv = root / "boxes.csv"
    csv.write_text(
        "ImageId,class,bbox\n"
        "a,dog,0.1 0.1 0.5 0.5\n"
        "a,cat,0.2 0.2 0.4 0.4\n"
        "b,cat,0 0 1 1\n"
        "b,cat,0.5\n"
        "gone,cat,0 0 1 1\n",
        encoding="utf-8",
    )
    return csv, folder


class FakeTlc:
    """What the importer's makers were asked: each ``Table.from_*`` call, and each ``TableWriter`` with its rows."""

    def __init__(self) -> None:
        self.made: list[tuple[str, dict[str, Any]]] = []
        self.writers: list[dict[str, Any]] = []
        self.aliases: list[dict[str, Any]] = []
        self.fail: Exception | None = None

    def url(self, kwargs: dict[str, Any]) -> str:
        """The URL the stand-in gives a table made with ``kwargs``."""
        root = kwargs.get("root_url") or ROOT
        return f"{root}/{kwargs['project_name']}/datasets/{kwargs['dataset_name']}/tables/{kwargs['table_name']}"

    def table(self, kind: str, rows: int, kwargs: dict[str, Any]) -> Any:
        if self.fail is not None:
            raise self.fail
        self.made.append((kind, kwargs))
        return types.SimpleNamespace(url=self.url(kwargs), row_count=rows)


@pytest.fixture
def fake_tlc(monkeypatch: pytest.MonkeyPatch) -> FakeTlc:
    """Stand in for ``tlc`` and for the alias registration: nothing is written, everything asked is recorded."""
    fake = FakeTlc()

    class TableWriter:
        def __init__(self, **kwargs: Any) -> None:
            if fake.fail is not None:
                raise fake.fail
            self.record = {**kwargs, "rows": []}
            fake.writers.append(self.record)

        def add_row(self, row: dict[str, Any]) -> None:
            self.record["rows"].append(row)

        def finalize(self) -> Any:
            return types.SimpleNamespace(url=fake.url(self.record), row_count=len(self.record["rows"]))

    class Geometry:
        """BoundingBoxes2D and SegmentationPolygons: the arguments, kept."""

        kind = ""

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        @classmethod
        def schema(cls, classes: list[str]) -> tuple[str, list[str]]:
            return (cls.kind, list(classes))

        @classmethod
        def create_empty(cls, **kwargs: Any) -> tuple[str, dict[str, Any]]:
            return (f"empty {cls.kind}", kwargs)

    module = types.ModuleType("tlc")
    module.Table = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_yolo_url=lambda images_url, **kw: fake.table("yolo", 3, {"images_url": images_url, **kw}),
        from_coco=lambda **kw: fake.table("coco", 4, kw),
        from_image_folder=lambda **kw: fake.table("folder", 5, kw),
    )
    module.TableWriter = TableWriter  # type: ignore[attr-defined]
    module.schemas = types.SimpleNamespace(  # type: ignore[attr-defined]
        ImageSchema=lambda **kw: ("image", kw),
        CategoricalLabelSchema=lambda classes: ("categorical", classes),
        SampleWeightSchema=lambda: "weight",
        Float32Schema=lambda: "float",
        Int32Schema=lambda: "int",
        StringSchema=lambda: "string",
    )
    module.data_types = types.SimpleNamespace(  # type: ignore[attr-defined]
        BoundingBoxes2D=type("BoundingBoxes2D", (Geometry,), {"kind": "boxes"}),
        SegmentationPolygons=type("SegmentationPolygons", (Geometry,), {"kind": "polygons"}),
    )
    monkeypatch.setitem(sys.modules, "tlc", module)

    def register_source_alias(project_name: str, read_folder: str, **kwargs: Any) -> dict[str, Any]:
        fake.aliases.append({"project_name": project_name, "read_folder": read_folder, **kwargs})
        return {"token": kwargs.get("alias_token"), "path": read_folder, "primary_created": False}

    monkeypatch.setattr(aliases, "register_source_alias", register_source_alias)
    return fake


def run_import(body: dict[str, Any], state_dir: Path, events: list[dict[str, Any]] | None = None) -> Any:
    """Run an import in this process as a worker does (validate, check, run), on a job context of the test's own.

    A refusal or a failure is raised, not reported: the test sees the ``JobFailed`` itself.
    """
    import threading

    from tlc_plugin_sdk import JobContext
    from tlc_plugin_sdk.request import validate_request

    from tlc_plugin_importer import ImportPlugin
    from tlc_plugin_importer.request import ImportRequest

    sink = (lambda event: None) if events is None else events.append
    ctx = JobContext("job-1", dict(body), state_dir, sink=sink, cancel_event=threading.Event())
    plugin = ImportPlugin()
    ctx.request = validate_request(ImportRequest, body)
    plugin.check(ctx.request)
    plugin.run_job(ctx)
    return ctx
