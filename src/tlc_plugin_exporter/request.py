# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What an export runs with: the page's fields, the job's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, NamedTuple, get_args

from pydantic import BaseModel, Field, field_validator, model_validator
from tlc_plugin_sdk.request import RunRequest
from tlc_plugin_sdk.shared.tables import table_label
from tlc_plugin_sdk.shared.url_utils import normalize_path_or_url

Format = Literal["yolo", "coco", "csv", "xlsx"]
FORMAT_NAMES: frozenset[str] = frozenset(get_args(Format))


class ExportFormat(NamedTuple):
    """What a format is called, the extension of the file it writes, and the file's name in a folder."""

    label: str
    extension: str
    file: str


#: Each format. YOLO writes a folder, so it has neither an extension nor a file.
FORMATS: Mapping[str, ExportFormat] = {
    "yolo": ExportFormat("YOLO", "", ""),
    "coco": ExportFormat("COCO", ".json", "annotations.json"),
    "csv": ExportFormat("CSV", ".csv", "export.csv"),
    "xlsx": ExportFormat("Excel", ".xlsx", "export.xlsx"),
}
#: The fields only some formats use, and those formats; every other field is every format's. A request drops the
#: fields its format doesn't use, so a value left in one (the page sends them all) neither refuses nor reaches the job.
FIELD_MODES: Mapping[str, frozenset[str]] = {
    "columns": frozenset({"csv", "xlsx"}),
    "separator": frozenset({"csv"}),
    "split": frozenset({"yolo"}),
    "image_strategy": frozenset({"yolo"}),
}


class Exported(BaseModel):
    """What an export wrote."""

    format: Format = Field(description="The format written")
    path: str = Field(description="The file written; for yolo, the dataset's folder")
    rows: int | None = Field(None, description="csv, xlsx: the rows written")


class ExportRequest(RunRequest):
    """Export a 3LC table to files other tools read.

    Formats: csv and xlsx (Excel) write the table's columns, one line per row, lists and other complex values as JSON
    and URL aliases expanded to absolute paths; coco writes a COCO annotations JSON file, the images staying where
    they are; yolo writes a YOLO dataset folder (dataset.yaml, images/<split>, labels/<split>), and the train and val
    tables of one dataset go into the same folder, each by its split. coco and yolo need a table with one annotation
    column (boxes, segmentation or keypoints); yolo also an image column and class names. A csv or xlsx export to a
    bucket is written on the machine the export runs on, then uploaded. A file or split that exists is replaced. A field
    another format uses is ignored. The job reports what it wrote as `exported`.
    """

    tool: ClassVar[str] = "export_table"
    tool_title: ClassVar[str] = "Export a table"
    outputs: ClassVar[Mapping[str, Any]] = {"exported": Exported}

    table_url: str = Field(min_length=1, description="The table to export")
    format: Format = Field(description="What to write; see the formats above")
    output_path: str = Field(
        "",
        json_schema_extra={"start_only": "Choose a folder or a file to write the export to"},
        description="Where to write: an absolute path on the machine the export runs on, or a bucket URL. "
        "For csv, xlsx and coco a file ending in .csv, .xlsx or .json, or a folder to write export.csv, export.xlsx "
        "or annotations.json in; for yolo a folder whose name has no dot",
    )
    columns: list[str] = Field(
        default_factory=list,
        description="csv, xlsx: the columns to write, in this order; empty: every column, embeddings included",
    )
    separator: Literal[",", ";", "tab"] = Field(",", description="csv: what separates the columns; tab: a tab")
    split: Literal["train", "val", "test"] = Field(
        "train",
        description="yolo: the split the table is; its images and labels go under images/<split> and labels/<split>",
    )
    image_strategy: Literal["ignore", "copy", "symlink"] = Field(
        "copy",
        description="yolo: ignore writes the labels only; copy copies the images beside them; symlink links them "
        "(not on Windows)",
    )
    weight_threshold: float = Field(
        0.0, ge=0, description="Rows whose sample weight is below this are left out; 0 keeps every row"
    )

    @model_validator(mode="before")
    @classmethod
    def _only_its_formats_fields(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        name = data.get("format")
        if not isinstance(name, str) or name not in FORMAT_NAMES:
            return data
        return {key: value for key, value in data.items() if name in FIELD_MODES.get(key, FORMAT_NAMES)}

    @field_validator("columns", mode="before")
    @classmethod
    def _one_per_line(cls, value: object) -> object:
        # The page keeps the ticked columns in a text field, one per line.
        if isinstance(value, str):
            return [line for line in value.splitlines() if line.strip()]
        return value

    @field_validator("output_path")
    @classmethod
    def _a_place(cls, value: str) -> str:
        if not value:
            return value
        try:
            return normalize_path_or_url(value)
        except ValueError:
            msg = f"Give an absolute path or a bucket URL, not '{value}'"
            raise ValueError(msg) from None

    def title(self) -> str:
        """The table and the format, so two jobs side by side are told apart."""
        return f"{table_label(self.table_url)} · {FORMATS[self.format].label}"
