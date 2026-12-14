# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a split runs with: the page's fields, the job's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic.json_schema import JsonDict
from tlc_plugin_sdk.request import REQUIRED_IN_MODE, WHEN, RunRequest
from tlc_plugin_sdk.shared.tables import TableName, table_label

#: The ways Split makes tables from one source table. The first three cut it into train, validation and
#: test tables; the last two keep its rows and set sample weights.
Mode = Literal["random", "stratified", "grouped", "weighted_subset", "binary_sweep"]
#: The modes that cut a table into parts by percentages.
PART_MODES = ("random", "stratified", "grouped")
#: The percentages' modes.
_PARTS_ONLY: JsonDict = {WHEN: {"mode": list(PART_MODES)}}
#: The parts a cut makes, in order.
PARTS = ("train", "val", "test")
#: The most counts a sweep takes.
MAX_COUNTS = 50


class SplitTable(BaseModel):
    """One table a split made."""

    name: str = Field(description="train, val or test; for a weight revision, the new table's name")
    url: str = Field(description="The new table's URL")
    rows: int = Field(description="Its rows; for a weight revision, the rows at a weight above 0")
    groups: int | None = Field(None, description="grouped: the groups in it")


class SplitRequest(RunRequest):
    """Split a 3LC table into train, validation and test tables, or make sample-weight revisions of it.

    Modes: random shuffles the rows, then cuts them by the percentages; stratified does the same and keeps each
    class's share in every part (the table needs a categorical label column); grouped keeps all rows with the
    same group_column value in one part, and the percentages count groups. weighted_subset makes one revision
    with keep_count of the weighted rows kept and the others at weight 0; binary_sweep makes one revision per
    entry of counts, that many rows at weight 1 and the rest at 0, each holding the smaller ones. A field another
    mode uses is ignored. The new tables reference the source's rows without copying them. The job reports the
    tables it made as `splits`.
    """

    tool: ClassVar[str] = "split"
    tool_title: ClassVar[str] = "Split a table"
    outputs: ClassVar[Mapping[str, Any]] = {"splits": list[SplitTable]}

    table_url: str = Field(min_length=1, description="The table to split")
    mode: Mode = Field("random", description="How to split; see the modes above")
    train_pct: int = Field(70, ge=1, le=98, json_schema_extra=_PARTS_ONLY, description="The train part's percentage")
    val_pct: int = Field(20, ge=1, le=98, json_schema_extra=_PARTS_ONLY, description="The validation part's percentage")
    test_pct: int = Field(10, ge=0, le=98, json_schema_extra=_PARTS_ONLY, description="The test part's percentage")
    seed: int = Field(42, ge=0, description="The random seed: the same seed and table make the same split")
    group_column: str = Field(
        "",
        max_length=200,
        json_schema_extra={WHEN: {"mode": ["grouped"]}},
        description="The column whose value keeps rows together; empty: each row alone",
    )
    keep_count: int | None = Field(
        None,
        ge=1,
        json_schema_extra={WHEN: {"mode": ["weighted_subset"]}, REQUIRED_IN_MODE: "Give a number of rows"},
        description="How many weighted rows to keep",
    )
    counts: list[int] = Field(
        default_factory=list,
        json_schema_extra={
            WHEN: {"mode": ["binary_sweep"]},
            REQUIRED_IN_MODE: "Give at least one number of rows to weight",
            "maxItems": MAX_COUNTS,
        },
        description="The rows at weight 1 in each revision",
    )
    table_name: TableName = Field(
        "",
        json_schema_extra={WHEN: {"mode": ["weighted_subset", "binary_sweep"]}},
        description="The new table's name; for binary_sweep, the start of each new table's name",
    )

    @field_validator("counts", mode="before")
    @classmethod
    def _counts(cls, value: object) -> object:
        # The page types counts as text: "10, 50 100".
        if not isinstance(value, str):
            return value
        counts = []
        for part in re.split(r"[\s,;]+", value.strip()):
            if not part:
                continue
            try:
                counts.append(int(part))
            except ValueError:
                msg = f"Give whole numbers; {part} is not one"
                raise ValueError(msg) from None
        return counts

    @field_validator("counts")
    @classmethod
    def _different_counts(cls, value: list[int]) -> list[int]:
        if len(value) > MAX_COUNTS:
            msg = f"Give {MAX_COUNTS} numbers or fewer"
            raise ValueError(msg)
        if any(count < 1 for count in value) or len(set(value)) != len(value):
            msg = "Give different numbers, each 1 or more"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _parts_add_up(self) -> SplitRequest:
        total = self.train_pct + self.val_pct + self.test_pct
        if self.mode in PART_MODES and total != 100:
            msg = f"Train, validation and test add up to {total}%, not 100%"
            raise ValueError(msg)
        return self

    def parts(self) -> list[tuple[str, int]]:
        """The parts a cut makes and their percentages; a test part only when it has one."""
        return [(name, pct) for name, pct in zip(PARTS, (self.train_pct, self.val_pct, self.test_pct)) if pct]

    def title(self) -> str:
        """The table and what is made of it, so two jobs side by side are told apart."""
        name = table_label(self.table_url)
        if self.mode == "weighted_subset":
            return f"{name} · keep {self.keep_count}"
        if self.mode == "binary_sweep":
            return f"{name} · weights {'/'.join(str(c) for c in sorted(self.counts))}"
        ratio = "/".join(str(pct) for _, pct in self.parts())
        return f"{name} · {ratio}" if self.mode == "random" else f"{name} · {ratio} {self.mode}"
