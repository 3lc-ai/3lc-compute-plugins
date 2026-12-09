# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a merge runs with: the page's fields, the job's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator
from tlc_plugin_sdk.request import RunRequest

#: How many tables' names the automatic name spells out; a merge of more is named by its first table and a count.
NAMED_TABLES = 3
#: The fewest tables a merge takes.
MIN_TABLES = 2


def table_name_of(url: str) -> str:
    """A table's name: its URL's last part."""
    return url.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or url


class MergedTable(BaseModel):
    """The table a merge made."""

    name: str = Field(
        description="The new table's name, numbered when the dataset already had a table of the name asked for"
    )
    url: str = Field(description="The new table's URL")
    rows: int = Field(description="Its rows: the tables' rows together")


class MergeRequest(RunRequest):
    """Merge two or more 3LC tables into one new table by stacking their rows.

    The rows come in the order of table_urls. Every table must have the same columns; their row counts may
    differ. The new table is written to the project of the first table, in its dataset unless dataset_name
    names another, and keeps its source history. The job reports the table it made as `merged`.
    """

    tool: ClassVar[str] = "merge"
    tool_title: ClassVar[str] = "Merge tables"
    outputs: ClassVar[Mapping[str, Any]] = {"merged": MergedTable}

    table_urls: list[str] = Field(
        description="The tables to merge, two or more, in the order their rows are stacked",
        # Said in the tool's schema; refused in this model's own words (_two_or_more).
        json_schema_extra={"minItems": MIN_TABLES},
    )
    dataset_name: str = Field("", max_length=100, description="The new table's dataset; empty: the first table's")
    table_name: str = Field(
        "",
        max_length=100,
        description="The new table's name; empty: made from the tables' names, like a_b_merged",
    )

    @field_validator("table_urls", mode="before")
    @classmethod
    def _one_table_per_line(cls, value: object) -> object:
        # The page keeps its list as text: one table per line.
        if isinstance(value, str):
            return [line for line in value.splitlines() if line.strip()]
        return value

    @field_validator("table_urls")
    @classmethod
    def _two_or_more(cls, value: list[str]) -> list[str]:
        if any(not url for url in value):
            msg = "Every table needs a URL: remove the empty one"
            raise ValueError(msg)
        if len(value) < MIN_TABLES:
            msg = "Add another table to merge"
            raise ValueError(msg)
        return value

    @field_validator("dataset_name", "table_name")
    @classmethod
    def _one_name(cls, value: str) -> str:
        if value in {".", ".."} or any(c in value for c in "/\\%"):
            msg = "Give one name, not a path"
            raise ValueError(msg)
        return value

    def output_name(self) -> str:
        """The new table's name: the one given, else the tables' names joined, or the first and how many more."""
        if self.table_name:
            return self.table_name
        names = [table_name_of(url) for url in self.table_urls]
        if len(names) <= NAMED_TABLES:
            return "_".join(names) + "_merged"
        return f"{names[0]}_and_{len(names) - 1}_more_merged"

    def title(self) -> str:
        """The new table and how many tables go into it, so two jobs side by side are told apart."""
        return f"{self.output_name()} · {len(self.table_urls)} tables"
