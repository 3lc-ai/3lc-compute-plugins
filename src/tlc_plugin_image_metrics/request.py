# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What an Image Metrics job runs with: the page's fields, the job's request and the MCP tool's arguments, in one
model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator
from tlc_plugin_sdk.request import RunRequest
from tlc_plugin_sdk.shared.tables import TableName, table_label
from tlc_plugin_sdk.shared.url_utils import normalize_url

from tlc_plugin_image_metrics.metrics import ALL_METRIC_IDS, CATEGORIES, METRIC_BY_ID, METRICS, RECOMMENDED


class MeasuredTable(BaseModel):
    """A table an Image Metrics job made: its source's rows, with a column per metric and image column."""

    name: str = Field(description="The new table's name, numbered when the name it is made from was taken")
    url: str = Field(description="The new table's URL")
    rows: int = Field(description="Its rows: the source table's")
    columns: list[str] = Field(description="The columns the measurements were written to")


def _by_category() -> str:
    """The metric ids by category, as the tool's description lists them."""
    return "; ".join(
        f"{category}: {', '.join(m.id for m in METRICS if m.category == category)}" for category in CATEGORIES
    )


class ImageMetricsRequest(RunRequest):
    """Measure the images of one or more 3LC tables and write the measurements as new tables.

    Every image column of every table (a column of image paths; a table without one is refused) is measured with
    each chosen metric. Each table gets a new table beside it, named <table>-<output_name_suffix> and numbered when
    a table of that name exists, that keeps its rows and its source history and adds a column per metric (named
    after the metric, or <image column>_<metric> when the table has several image columns); a table that already
    has such a column is refused. An image that can't be read gets no value (NaN). The tables are measured one
    after another, and the job reports each new table as `tables` as soon as it is written.
    """

    tool: ClassVar[str] = "image_metrics"
    tool_title: ClassVar[str] = "Measure image quality"
    outputs: ClassVar[Mapping[str, Any]] = {"tables": list[MeasuredTable]}

    table_urls: list[str] = Field(
        description="The tables whose images to measure, each listed once",
        # Said in the tool's schema; refused in this model's own words (_listed_once).
        json_schema_extra={"minItems": 1},
    )
    metric_ids: list[str] = Field(
        list(RECOMMENDED),
        description=f"The metrics to compute, by id. {_by_category()}",
        # Said in the tool's schema; refused in this model's own words (_known_metrics).
        json_schema_extra={"minItems": 1, "items": {"type": "string", "enum": ALL_METRIC_IDS}},
    )
    output_name_suffix: TableName = Field(
        "metrics",
        description="Appended to each table's name, after a hyphen, to name its new table",
        json_schema_extra={"minLength": 1},
    )
    config_id: str = Field(
        "",
        description="The saved preset the page's form came from, whose last use the run records; leave it empty",
    )

    @field_validator("metric_ids", mode="before")
    @classmethod
    def _one_per_line(cls, value: object) -> object:
        # The page keeps the metrics in a text field, one per line.
        if isinstance(value, str):
            return [line for line in value.splitlines() if line.strip()]
        return value

    @field_validator("table_urls")
    @classmethod
    def _listed_once(cls, value: list[str]) -> list[str]:
        if not value:
            msg = "Add a table whose images to measure"
            raise ValueError(msg)
        if any(not url for url in value):
            msg = "Every table needs a URL: remove the empty one"
            raise ValueError(msg)
        if len({normalize_url(url) for url in value}) < len(value):
            msg = "List each table once: remove the repeat"
            raise ValueError(msg)
        return value

    @field_validator("metric_ids")
    @classmethod
    def _known_metrics(cls, value: list[str]) -> list[str]:
        if not value:
            msg = "Select at least one metric"
            raise ValueError(msg)
        unknown = [mid for mid in value if mid not in METRIC_BY_ID]
        if unknown:
            msg = f"There is no metric {', '.join(unknown)}: choose the metrics from the list"
            raise ValueError(msg)
        return list(dict.fromkeys(value))

    @field_validator("output_name_suffix")
    @classmethod
    def _a_suffix(cls, value: str) -> str:
        if not value:
            msg = "Fill in a suffix for the new tables' names"
            raise ValueError(msg)
        return value

    def title(self) -> str:
        """The first table, how many more, and how many metrics, so two jobs side by side are told apart."""
        name = table_label(self.table_urls[0])
        more = len(self.table_urls) - 1
        tables = f"{name} and {more} more" if more else name
        metrics = len(self.metric_ids)
        return f"{tables} · {metrics} metric{'' if metrics == 1 else 's'}"
