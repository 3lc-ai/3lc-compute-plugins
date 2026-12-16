# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The formats an import reads: what a YOLO YAML and a COCO annotations path hold, and the table each format makes."""

from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from tlc_plugin_sdk import JobFailed
from tlc_plugin_sdk.shared import url_utils as pu

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
#: The splits a dataset may have, in the order they are imported.
SPLITS = ("train", "val", "test")
#: How many of a YAML's class names the check reports.
NAMED_CLASSES = 20
#: The task tlc is asked for, by the request's task.
TLC_TASKS: dict[str, Literal["detect", "segment", "pose", "obb"]] = {
    "detection": "detect",
    "segmentation": "segment",
    "pose": "pose",
    "obb": "obb",
}
#: The columns a CSV of boxes needs.
BOX_COLUMNS = ("ImageId", "class", "bbox")
_SPLIT_SUFFIXES = ("_train", "_val", "_test", "-train", "-val", "-test")


def machine_name() -> str:
    """The name of the machine this runs on, for messages."""
    import socket

    return socket.gethostname() or "this machine"


def _base_name(name: str) -> str:
    """A dataset's name without a split at its end: the splits are added to it."""
    for suffix in _SPLIT_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


# ── YOLO ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Yolo:
    """What a YOLO dataset YAML says."""

    name: str  #: The dataset's name, without a split: the ``path``'s last part, else the YAML's own name.
    root: str  #: The folder every split is under: what the alias covers.
    images: dict[str, str]  #: Each split the YAML lists, with its images.
    categories: dict[int, str] | None  #: The class names by index; ``None`` when the YAML gives only a count.
    class_count: int

    @property
    def class_names(self) -> list[str]:
        """The first class names, for a person to recognise the dataset by."""
        return list((self.categories or {}).values())[:NAMED_CLASSES]


def _yolo_resolve(value: str, base: str) -> str:
    """Resolve a YAML path entry against *base*: absolute paths and URLs stand, the rest is relative."""
    value = str(value).strip()
    resolved = value if pu.is_absolute(value) else pu.join_path_or_url(base, value)
    return resolved if pu.is_url(resolved) else str(Path(resolved).resolve())


class NotYoloYaml(ValueError):
    """A file that is read and is no YOLO dataset YAML; its message says why, as a reason a person can act on."""


def _parse_problem(error: Exception) -> str:
    """What the YAML parser found wrong, with the line it found it on."""
    import yaml

    if isinstance(error, yaml.MarkedYAMLError) and error.problem and error.problem_mark:
        return f"{error.problem} on line {error.problem_mark.line + 1}"
    return str(error).splitlines()[0]


def read_yolo(dataset_yaml: str) -> Yolo:
    """Read a YOLO dataset YAML, a local file or a URL.

    Raises:
        NotYoloYaml: The file is read, and is not a YOLO dataset YAML: not text, not YAML, or not a mapping.
        Exception: Whatever reading the file raises.

    """
    import yaml

    try:
        cfg = yaml.safe_load(pu.read_text(dataset_yaml)) or {}
    except UnicodeDecodeError:
        msg = "it is not a text file"
        raise NotYoloYaml(msg) from None
    except yaml.YAMLError as error:
        raise NotYoloYaml(_parse_problem(error)) from None
    if not isinstance(cfg, dict):
        msg = "it holds no keys such as train, val and names"
        raise NotYoloYaml(msg)
    yaml_dir = pu.parent_of(dataset_yaml)
    path = str(cfg.get("path", "") or "")
    # The dataset root: the YAML's ``path`` (relative to the YAML's folder), else that folder.
    root = _yolo_resolve(path, yaml_dir) if path else _yolo_resolve(yaml_dir, yaml_dir)
    # Class names come as a mapping ({0: "cat"}) or a list (["cat"], in index order).
    names = cfg.get("names")
    categories: dict[int, str] | None
    if isinstance(names, dict):
        categories = {int(key): str(value) for key, value in names.items()}
    elif isinstance(names, list):
        categories = {index: str(value) for index, value in enumerate(names)}
    else:
        categories = None
    count = cfg.get("nc")
    return Yolo(
        name=_base_name(pu.name_of(path) if path else pu.stem_of(dataset_yaml)),
        root=root,
        images={split: _yolo_resolve(str(cfg[split]), root) for split in SPLITS if cfg.get(split)},
        categories=categories,
        class_count=count if isinstance(count, int) and count > 0 else len(categories or ()),
    )


# ── COCO ────────────────────────────────────────────────────────────────


def infer_coco_images_folder(ann_file: str) -> str:
    """Infer the COCO images folder from an annotation file path or URL.

    Looks for ``images/<split_suffix>`` or ``<split_suffix>/`` next to the
    annotations directory.  E.g. for ``/data/coco/annotations/instances_train2017.json``
    checks ``/data/coco/images/train2017``, then ``/data/coco/train2017``.
    """
    stem = pu.stem_of(ann_file).lower()
    parent = pu.parent_of(pu.parent_of(ann_file))  # go up from annotations/ to dataset root

    match = re.search(r"((?:train|val|validation|test)\d*)", stem)
    if match:
        suffix = match.group(1)
        if suffix.startswith("validation"):
            suffix = "val" + suffix[len("validation") :]
        candidate = pu.join_path_or_url(parent, "images", suffix)
        if pu.is_folder(candidate):
            return candidate
        candidate2 = pu.join_path_or_url(parent, suffix)
        if pu.is_folder(candidate2):
            return candidate2

    # Fallback: look for any images/ directory
    candidate3 = pu.join_path_or_url(parent, "images")
    if pu.is_folder(candidate3):
        return candidate3

    return ""


def scan_coco(annotations: str) -> dict[str, Any]:
    """Scan a COCO annotations path and return the annotation types and splits it holds.

    Accepts a directory (every JSON file in it, or ``train``/``val``/``test`` subfolders that each hold
    ``_annotations.coco.json``) or a single JSON file. JSON files are grouped by annotation type (``instances``,
    ``captions``), and their splits are read from names like ``instances_train2017.json``.

    Returns:
        ``name`` (the dataset's name, from the folder above), ``root`` (what the alias covers: the folder above
        every split's images, or one file's images folder), ``single`` (one file was given), ``types`` (each
        annotation type with its ``splits``), ``default_type`` and ``splits`` (the default type's: each a
        ``split``, its ``file`` and the ``images_hint`` found for it); or ``error`` alone when nothing was found.

    """
    ann_path = pu.normalize_path_or_url(annotations)

    if pu.suffix_of(ann_path) == ".json" and pu.is_file(ann_path):
        images_hint = infer_coco_images_folder(ann_path)
        stem = pu.stem_of(ann_path).lower()
        split_kw = ""
        for kw in ("train", "val", "test", "validation"):
            if kw in stem:
                split_kw = "val" if kw == "validation" else kw
                break
        base_name = pu.name_of(pu.parent_of(pu.parent_of(ann_path))) or pu.name_of(pu.parent_of(ann_path))
        return {
            "name": _base_name(base_name),
            "root": images_hint,
            "single": True,
            "types": [],
            "default_type": "",
            "splits": [{"split": split_kw, "file": ann_path, "images_hint": images_hint}],
            "images_hint": images_hint,
        }

    if not pu.is_folder(ann_path):
        return {"error": f"Not a directory or JSON file: {ann_path}"}

    json_files = pu.iter_files(ann_path, extensions={".json"}, recursive=False)

    # Roboflow-style layout: subfolders (train/, val/, test/) each with _annotations.coco.json + images.
    if not json_files:
        subfolder_splits: list[dict[str, str]] = []
        for kw in SPLITS:
            sub = pu.join_path_or_url(ann_path, kw)
            ann_file = pu.join_path_or_url(sub, "_annotations.coco.json")
            if pu.is_file(ann_file):
                subfolder_splits.append({"split": kw, "file": ann_file, "images_hint": sub})
        if subfolder_splits:
            return {
                "name": pu.name_of(ann_path),
                "root": ann_path,
                "single": False,
                "types": [],
                "default_type": "",
                "splits": subfolder_splits,
            }
        return {"error": f"No JSON files found in {ann_path}"}

    split_keywords = ("train", "val", "test", "validation")
    parent = pu.parent_of(ann_path)  # e.g. /data/coco/ when annotations is /data/coco/annotations/

    type_groups: dict[str, list[dict[str, str]]] = {}
    for jf in json_files:
        jf_stem = pu.stem_of(jf)
        stem = jf_stem.lower()
        matched_split = ""
        for kw in split_keywords:
            if kw in stem:
                matched_split = "val" if kw == "validation" else kw
                break
        # The annotation type is the name without its split and year.
        ann_type = re.sub(r"[_\-]?(?:train|val|validation|test)\d*", "", jf_stem, flags=re.IGNORECASE).strip("_- ")
        type_groups.setdefault(ann_type or jf_stem, []).append({
            "split": matched_split,
            "file": jf,
            "images_hint": infer_coco_images_folder(jf),
        })

    types_list = [{"type": name, "splits": type_groups[name]} for name in sorted(type_groups)]
    default_type = "instances" if "instances" in type_groups else sorted(type_groups)[0]
    return {
        "name": _base_name(pu.name_of(parent) or pu.name_of(ann_path)),
        "root": parent,
        "single": False,
        "types": types_list,
        "default_type": default_type,
        "splits": type_groups[default_type],
    }


def reconcile_coco_image_folder(annotations_file: str, image_folder: str) -> str:
    """Adjust image_folder to avoid duplicated path segments with COCO file_name values.

    COCO datasets vary in what ``file_name`` contains: some use bare filenames
    (``001.jpg``), others include subdirectory segments (``train/images/001.jpg``).
    When ``image_folder`` already includes those segments, ``Table.from_coco`` joins
    them naively and duplicates the path.  This function peeks at the annotations to
    detect and strip the overlap before the SDK call.
    """
    import json

    try:
        with open(annotations_file) as f:
            coco = json.load(f)
    except (OSError, json.JSONDecodeError):
        return image_folder

    images = coco.get("images") or []
    if not images:
        return image_folder

    sample_names: list[str] = []
    for img in images[:10]:
        fn = img.get("file_name")
        if fn:
            sample_names.append(str(fn).replace("\\", "/"))
        if len(sample_names) >= 5:
            break
    if not sample_names:
        return image_folder

    representative = PurePosixPath(sample_names[0])
    dir_parts = representative.parts[:-1]
    if not dir_parts:
        return image_folder

    folder_path = Path(image_folder)

    # If the naive join already resolves to an existing file, no adjustment needed.
    if (folder_path / sample_names[0]).exists():
        return image_folder

    # Find the longest suffix of image_folder parts that matches a prefix of the
    # file_name's directory components, and strip it.
    folder_parts = folder_path.parts
    for overlap_len in range(min(len(folder_parts), len(dir_parts)), 0, -1):
        folder_suffix = folder_parts[-overlap_len:]
        file_prefix = dir_parts[:overlap_len]
        if all(a == b for a, b in zip(folder_suffix, file_prefix)):
            if len(folder_parts) > overlap_len:
                adjusted = Path(*folder_parts[:-overlap_len])
            else:
                adjusted = Path(folder_path.anchor or ".")
            if (adjusted / sample_names[0]).exists():
                logger.info(
                    "Adjusted image_folder from '%s' to '%s' (COCO file_name paths contain '%s')",
                    image_folder,
                    adjusted,
                    "/".join(file_prefix),
                )
                return str(adjusted)

    return image_folder


# ── The table each format makes ─────────────────────────────────────────


@dataclass(frozen=True)
class Target:
    """Where a table goes."""

    project: str
    dataset: str
    table: str
    description: str
    root_url: str | None

    def names(self) -> dict[str, Any]:
        """The arguments every maker of tlc takes for the table's place."""
        return {
            "root_url": self.root_url,
            "project_name": self.project,
            "dataset_name": self.dataset,
            "table_name": self.table,
        }


@dataclass(frozen=True)
class Made:
    """A table an import wrote: its URL and rows, the sentence for it, and what else it found."""

    url: str
    rows: int
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def _made(table: Any, target: Target) -> Made:
    rows = int(table.row_count)
    return Made(str(table.url), rows, f"Imported '{target.dataset}/{target.table}': {rows} rows.")


def make_yolo(target: Target, *, images_url: str, categories: dict[int, str] | None, task: str) -> Made:
    """One split of a YOLO dataset as a table."""
    import tlc

    table = tlc.Table.from_yolo_url(
        images_url,
        categories=categories,
        task=TLC_TASKS[task],
        **target.names(),
        description=target.description or None,
        # tlc refuses a YOLO table whose source is remote unless this is set, and checks it on every
        # load, not only while building rows. The source is remote for an S3 import, and also for a
        # local import whose alias points at a bucket. The flag is saved with the table.
        allow_fetch_remote_data=True,
    )
    return _made(table, target)


def make_coco(target: Target, *, annotations_file: str, image_folder: str, task: str) -> Made:
    """One COCO annotations file and its images as a table."""
    import tlc

    tlc_task = TLC_TASKS[task]
    assert tlc_task != "obb", "the request refuses a COCO import of oriented boxes"
    table = tlc.Table.from_coco(
        annotations_file=annotations_file,
        image_folder=reconcile_coco_image_folder(annotations_file, image_folder),
        task=tlc_task,
        **target.names(),
        description=target.description or None,
    )
    return _made(table, target)


def make_folder(target: Target, *, folder: str) -> Made:
    """A folder of images, one subfolder per class, as a table."""
    import tlc

    table = tlc.Table.from_image_folder(root=folder, **target.names(), description=target.description or None)
    return _made(table, target)


def image_dimensions(path: str | Path) -> tuple[int, int]:
    """Read image dimensions (local file or URL) without decoding the pixels."""
    from PIL import Image

    location = str(path)
    source: Any = io.BytesIO(pu.read_bytes(location)) if pu.is_url(location) else location
    with Image.open(source) as img:
        size: tuple[int, int] = img.size  # (width, height)
        return size


def _unlabeled_schema(modality: str, tlc: Any) -> tuple[dict[str, Any], Any]:
    """The columns of a table of unlabeled images, and the row an image gets."""
    image, weight = tlc.schemas.ImageSchema(sample_type="url"), tlc.schemas.SampleWeightSchema()
    if modality == "classification":
        schemas = {"image": image, "label": tlc.schemas.CategoricalLabelSchema(classes=["unlabeled"]), "weight": weight}
        return schemas, lambda path: {"image": path, "label": 0, "weight": 0.0}
    column, geometry = {
        "detection": ("bounding_boxes", tlc.data_types.BoundingBoxes2D),
        "instance_segmentation": ("segmentations", tlc.data_types.SegmentationPolygons),
    }[modality]

    def row(path: str) -> dict[str, Any]:
        width, height = image_dimensions(path)
        return {"image": path, column: geometry.create_empty(image_width=width, image_height=height), "weight": 0.0}

    return {"image": image, column: geometry.schema(classes=["unlabeled"]), "weight": weight}, row


def make_unlabeled(target: Target, *, folder: str, modality: str) -> Made:
    """Every image under a folder as a row with empty annotations at weight 0.

    Raises:
        JobFailed: The folder holds no image.

    """
    import tlc

    image_paths = pu.iter_files(folder, extensions=IMAGE_EXTENSIONS)
    if not image_paths:
        msg = f"No images found in {folder}: choose a folder that holds images"
        raise JobFailed(msg)
    schemas, row = _unlabeled_schema(modality, tlc)
    writer = tlc.TableWriter(**target.names(), description=target.description, schema=schemas)
    for path in image_paths:
        writer.add_row(row(path))
    table = writer.finalize()
    message = (
        f"Created table with {len(image_paths)} images. All samples have weight=0 — they will be excluded "
        "from training until annotated and re-weighted."
    )
    return Made(str(table.url), len(image_paths), message, {"modality": modality})


def make_csv_detection(target: Target, *, csv_path: str, image_folder: str) -> Made:
    """A CSV of boxes (ImageId, class, bbox as normalized x0 y0 x1 y1) and its images as a table.

    Raises:
        JobFailed: The CSV has no rows, or lacks a column.

    """
    from collections import defaultdict

    import numpy as np
    import tlc

    reader = csv.DictReader(io.StringIO(pu.read_text(csv_path, encoding="utf-8-sig"), newline=""))
    rows = list(reader)
    if not rows:
        msg = "The CSV file is empty: choose one with a row per box"
        raise JobFailed(msg)
    if any(column not in (reader.fieldnames or ()) for column in BOX_COLUMNS):
        msg = f"The CSV needs the columns {', '.join(BOX_COLUMNS)}: choose a CSV that has them"
        raise JobFailed(msg)

    classes = sorted({r["class"].strip() for r in rows if (r.get("class") or "").strip()})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["ImageId"] or "").strip()].append(r)

    # BoundingBoxes2D stores absolute XYXY pixel coords.
    writer = tlc.TableWriter(
        **target.names(),
        description=target.description,
        schema={
            "image": tlc.schemas.ImageSchema(sample_type="url"),
            "bounding_boxes": tlc.data_types.BoundingBoxes2D.schema(classes=classes),
            "weight": tlc.schemas.SampleWeightSchema(),
        },
    )

    # One listing of the image folder (a bucket prefix would otherwise cost a request per image).
    by_name = {pu.name_of(p): p for p in pu.iter_files(image_folder, extensions={".png", ".jpg"}, recursive=False)}

    skipped = 0
    for image_id in sorted(grouped):
        img_path = by_name.get(f"{image_id}.png") or by_name.get(f"{image_id}.jpg")
        if img_path is None:
            skipped += 1
            continue
        w, h = image_dimensions(img_path)
        bboxes: list[list[float]] = []
        labels: list[int] = []
        for r in grouped[image_id]:
            parts = (r["bbox"] or "").strip().split()
            if len(parts) < 4 or (r["class"] or "").strip() not in class_to_idx:
                continue
            x0, y0, x1, y1 = (float(part) for part in parts[:4])
            bboxes.append([x0 * w, y0 * h, x1 * w, y1 * h])
            labels.append(class_to_idx[r["class"].strip()])
        boxes = tlc.data_types.BoundingBoxes2D(
            bounding_boxes=np.asarray(bboxes, dtype=np.float32).reshape(-1, 4),
            labels=np.asarray(labels, dtype=np.int32),
            x_max=float(w),
            y_max=float(h),
        )
        writer.add_row({"image": img_path, "bounding_boxes": boxes, "weight": 1.0})

    table = writer.finalize()
    image_count = len(grouped) - skipped
    bbox_count = sum(len(v) for v in grouped.values())
    return Made(
        str(table.url),
        image_count,
        f"Created table '{target.table}' with {image_count} images and {bbox_count} bounding boxes.",
        {"boxes": bbox_count, "classes": len(classes), "skipped images": skipped},
    )


def failure_sentence(error: Exception, target: Target, source: str) -> str:
    """What to tell a person when making a table raised: what to do about it, never the exception's own text."""
    lowered = f"{type(error).__name__} {error}".lower()
    if "already exists" in lowered or "fileexistserror" in lowered or "table already" in lowered:
        return (
            f"The table '{target.dataset}/{target.table}' may already exist from an earlier import. "
            "Try changing the dataset name or table name, or delete the existing table first."
        )
    if "no such file or directory" in lowered or "os error 2" in lowered or "filenotfounderror" in lowered:
        return (
            f"Could not find '{source}'. The path must exist on the machine the import runs on: "
            'this compute-service host, or the node picked under "Run on".'
        )
    if "permission denied" in lowered or "os error 13" in lowered or "permissionerror" in lowered:
        return f"Permission denied reading '{source}'. Check that the machine the import runs on can read this path."
    return "The import failed: try again, and see the Compute Service's log if it fails again"
