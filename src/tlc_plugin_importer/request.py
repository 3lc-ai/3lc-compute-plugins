# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What an import runs with: the page's fields, the job's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from tlc_plugin_sdk.request import START_ONLY, RunRequest
from tlc_plugin_sdk.shared import url_utils as pu
from tlc_plugin_sdk.shared.tables import TableName

#: What an import reads, by the name a person knows it.
FORMATS: dict[str, str] = {
    "yolo": "YOLO",
    "coco": "COCO",
    "folder": "Image folder",
    "unlabeled": "Unlabeled images",
    "csv_detection": "CSV detection",
    "csv": "CSV / Excel",
}
Format = Literal["yolo", "coco", "folder", "unlabeled", "csv_detection", "csv"]
Task = Literal["detection", "segmentation", "pose", "obb"]
Modality = Literal["classification", "detection", "instance_segmentation"]

#: The fields that name data an import reads: the manifest's ``data_inputs`` (with ``table_url``), which the
#: host may point at a copy of the data for one run.
SOURCE_FIELDS = ("dataset_yaml", "annotations_file", "image_folder", "folder_path", "csv_path")
#: The fields each format needs filled in, with what to give for each.
REQUIRED_SOURCES: dict[str, dict[str, str]] = {
    "yolo": {"dataset_yaml": "Give the dataset's YAML file (dataset_yaml)"},
    "coco": {"annotations_file": "Give the annotations: a JSON file or a folder of them (annotations_file)"},
    "folder": {"folder_path": "Give the folder of images (folder_path)"},
    "unlabeled": {"folder_path": "Give the folder of images (folder_path)"},
    "csv_detection": {
        "csv_path": "Give the CSV of boxes (csv_path)",
        "image_folder": "Give the folder of the images (image_folder)",
    },
    "csv": {},
}
#: The tasks a COCO import knows.
COCO_TASKS = ("detection", "segmentation")
#: Body keys of the Import page of released versions, taken beside the fields: ``split`` (one split, into
#: ``dataset_name`` exactly as given) and ``alias_enabled`` (``false``: no alias).
_OLDER_KEYS = ("split", "alias_enabled")
_ON = ("true", True, "1", 1)


class ImportedTable(BaseModel):
    """One table an import made."""

    split: str = Field(description="The split it holds (train, val, test or a file's name); empty without splits")
    dataset: str = Field(description="The dataset it is in")
    name: str = Field(description="The table's name")
    url: str = Field(description="The table's URL")
    rows: int = Field(description="Its rows")


class ImportRequest(RunRequest):
    """Import a dataset into a 3LC project as one table per split.

    Formats: yolo reads a dataset YAML (dataset_yaml) and makes a table for each of its train, val and test
    splits, or those named in splits; coco reads COCO annotations (annotations_file: one JSON file with its
    image_folder, or a folder of them, whose splits and image folders are found by name); folder reads a
    folder of images with one subfolder per class; unlabeled reads a folder of images and gives them empty
    annotations at weight 0; csv_detection reads a CSV with ImageId, class and bbox columns (bbox: x0 y0 x1
    y1, each 0 to 1) and the folder of its images; csv is the Import page's CSV / Excel wizard and only runs
    from that page, which uploads the file. Paths are absolute, or bucket URLs, and must exist on the
    machine the import runs on. The images are not copied: the tables refer to them through a URL alias of
    the project. Several splits become the datasets <dataset_name>_<split>. The job reports the tables it
    made as `tables`.
    """

    tool: ClassVar[str] = "import_dataset"
    tool_title: ClassVar[str] = "Import a dataset"
    outputs: ClassVar[Mapping[str, Any]] = {"tables": list[ImportedTable]}

    format: Format = Field(description="What to read; see the formats above")
    dataset_yaml: str = Field("", description="yolo: the dataset's YAML file")
    annotations_file: str = Field("", description="coco: a COCO JSON file, or a folder of them")
    image_folder: str = Field(
        "",
        description="coco, csv_detection: the folder of the images; coco: empty takes the folder found beside "
        "the annotations",
    )
    folder_path: str = Field("", description="folder, unlabeled: the folder of images")
    csv_path: str = Field("", description="csv_detection: the CSV file")
    splits: list[str] = Field(
        default_factory=list, description="yolo, coco: the splits to import; empty: every split found"
    )
    annotation_type: str = Field(
        "",
        description="coco, a folder holding several kinds of annotations (instances, captions): the kind to "
        "import; empty: instances, else the first found",
    )
    task: Task = Field("detection", description="yolo: the kind of labels; coco: detection or segmentation")
    modality: Modality = Field("classification", description="unlabeled: the empty annotations each image gets")
    project: str = Field(
        "",
        json_schema_extra={START_ONLY: "Give the project to import into"},
        description="The project to import into; it is made when it does not exist",
    )
    dataset_name: TableName = Field(
        "",
        description="The dataset to make; with several splits, the start of each dataset's name. Empty: the "
        "name of the source",
    )
    table_name: TableName = Field("", description="The table's name in its dataset; empty: initial")
    description: str = Field("", description="A description for the table")
    alias_token: str = Field("", description="The URL alias the tables use for their images; empty: the project's")
    alias_folder: str = Field("", description="The folder the alias points at; empty: the folder that holds the images")
    alias_source_folder: str = Field(
        "",
        description="The folder that holds the images as it was chosen, when the run reads a copy of it; "
        "empty: the folder the run reads",
    )
    # The CSV / Excel wizard's: left out of what a job reports that it runs with.
    session_id: str = Field("", exclude=True, description="csv: the uploaded file, as the Import page holds it")
    mode: Literal["create_new", "extend_existing"] = Field(
        "create_new", exclude=True, description="csv: make a table, or add columns to table_url"
    )
    selected_columns: list[dict[str, Any]] = Field(
        default_factory=list, exclude=True, description="csv: the columns to take, as the Import page lists them"
    )
    table_url: str = Field("", exclude=True, description="csv, extend_existing: the table to add columns to")
    output_table_name: TableName = Field("", exclude=True, description="csv, extend_existing: the new table's name")

    _names_as_given: bool = PrivateAttr(default=False)
    _alias_off: bool = PrivateAttr(default=False)
    _released: bool = PrivateAttr(default=False)

    @model_validator(mode="wrap")
    @classmethod
    def _older_bodies(cls, data: Any, handler: Any) -> ImportRequest:
        older: dict[str, Any] = {}
        if isinstance(data, Mapping):
            data = dict(data)
            older = {key: data.pop(key) for key in _OLDER_KEYS if key in data}
            if str(older.get("split") or "").strip() and not data.get("splits"):
                data["splits"] = [str(older["split"])]
        request: ImportRequest = handler(data)
        request._names_as_given = bool(str(older.get("split") or "").strip())
        request._alias_off = older.get("alias_enabled", True) not in _ON
        request._released = bool(older)
        return request

    @field_validator("splits", mode="before")
    @classmethod
    def _one_split_per_line(cls, value: object) -> object:
        # The page keeps the ticked splits as text: one per line.
        if isinstance(value, str):
            return [line.strip() for line in value.splitlines() if line.strip()]
        return value

    @field_validator(*SOURCE_FIELDS, "alias_folder", "alias_source_folder")
    @classmethod
    def _a_place(cls, value: str) -> str:
        if not value:
            return value
        try:
            return pu.normalize_path_or_url(value)
        except ValueError:
            msg = f"Give an absolute path or a bucket URL, not '{value}'"
            raise ValueError(msg) from None

    @model_validator(mode="after")
    def _fits_its_format(self) -> ImportRequest:
        for field, sentence in REQUIRED_SOURCES[self.format].items():
            if not getattr(self, field):
                raise ValueError(sentence)
        if self.format == "csv" and not self.session_id:
            msg = (
                "A CSV / Excel import runs only from the Import page, whose wizard uploads the file: choose "
                "another format (csv_detection reads a CSV of boxes from a path)"
            )
            raise ValueError(msg)
        if self.format == "coco" and self.task not in COCO_TASKS:
            msg = "A COCO import reads detection or segmentation labels: choose one of them (task)"
            raise ValueError(msg)
        return self

    @property
    def names_as_given(self) -> bool:
        """Whether the one split asked for goes into ``dataset_name`` exactly as given (a released page's body)."""
        return self._names_as_given

    @property
    def alias_off(self) -> bool:
        """Whether the body asked for no alias (a released page's ``alias_enabled``)."""
        return self._alias_off

    def start_problems(self) -> list[dict[str, str]]:
        """The start-only fields that are empty. A released page's body and the CSV / Excel wizard's name the project
        as the host's ``project_name``, which the job takes, so they start without ``project``."""
        problems = super().start_problems()
        if self._released or self.format == "csv":
            return [problem for problem in problems if problem["field"] != "project"]
        return problems

    def source(self) -> str:
        """The place the import reads: the first source its format needs."""
        return next((getattr(self, field) for field in REQUIRED_SOURCES[self.format]), "")

    def title(self) -> str:
        """The dataset, the format and the splits, so two jobs side by side are told apart."""
        name = self.dataset_name or pu.stem_of(self.source()) or self.output_table_name
        parts = [name, FORMATS[self.format], ", ".join(self.splits)]
        return " · ".join(part for part in parts if part)
