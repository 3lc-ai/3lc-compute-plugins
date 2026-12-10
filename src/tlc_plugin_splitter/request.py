# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a split runs with: the page's fields, the job's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, get_args

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from tlc_plugin_sdk.request import RunRequest
from tlc_plugin_sdk.shared.tables import TableName, table_label

#: The ways Split makes tables from one source table. The first three cut it into train, validation and
#: test tables; the last two keep its rows and set sample weights.
Mode = Literal["random", "stratified", "grouped", "weighted_subset", "binary_sweep"]
MODES: frozenset[str] = frozenset(get_args(Mode))
#: The modes that cut a table into parts by percentages.
PART_MODES: frozenset[str] = frozenset({"random", "stratified", "grouped"})
#: The fields only some modes use, and those modes; every other field is every mode's. A request drops the fields
#: its mode doesn't use, so a value left in one (the page sends them all) neither refuses nor reaches the job.
FIELD_MODES: Mapping[str, frozenset[str]] = {
    "train_pct": PART_MODES,
    "val_pct": PART_MODES,
    "test_pct": PART_MODES,
    "group_column": frozenset({"grouped"}),
    "keep_count": frozenset({"weighted_subset"}),
    "counts": frozenset({"binary_sweep"}),
    "table_name": frozenset({"weighted_subset", "binary_sweep"}),
}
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
    train_pct: int = Field(70, ge=1, le=98, description="random, stratified, grouped: the train part's percentage")
    val_pct: int = Field(20, ge=1, le=98, description="random, stratified, grouped: the validation part's percentage")
    test_pct: int = Field(10, ge=0, le=98, description="random, stratified, grouped: the test part's percentage")
    seed: int = Field(42, ge=0, description="The random seed: the same seed and table make the same split")
    group_column: str = Field(
        "", max_length=200, description="grouped: the column whose value keeps rows together; empty: each row alone"
    )
    keep_count: int | None = Field(
        None, ge=1, validate_default=True, description="weighted_subset: how many weighted rows to keep"
    )
    counts: list[int] = Field(
        default_factory=list,
        validate_default=True,
        json_schema_extra={"maxItems": MAX_COUNTS},
        description="binary_sweep: the rows at weight 1 in each revision",
    )
    table_name: TableName = Field(
        "",
        description="weighted_subset: the new table's name; binary_sweep: the start of each new table's name",
    )

    @model_validator(mode="before")
    @classmethod
    def _only_its_modes_fields(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        mode = data.get("mode", cls.model_fields["mode"].default)
        if not isinstance(mode, str) or mode not in MODES:
            return data
        return {key: value for key, value in data.items() if mode in FIELD_MODES.get(key, MODES)}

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

    @field_validator("keep_count")
    @classmethod
    def _keep_count_in_its_mode(cls, value: int | None, info: ValidationInfo) -> int | None:
        if value is None and info.data.get("mode") == "weighted_subset":
            msg = "Give a number of rows"
            raise ValueError(msg)
        return value

    @field_validator("counts")
    @classmethod
    def _counts_in_its_mode(cls, value: list[int], info: ValidationInfo) -> list[int]:
        if info.data.get("mode") != "binary_sweep":
            return value
        if not value:
            msg = "Give at least one number of rows to weight"
            raise ValueError(msg)
        if len(value) > MAX_COUNTS:
            msg = f"Give {MAX_COUNTS} numbers or fewer"
            raise ValueError(msg)
        if min(value) < 1 or len(set(value)) != len(value):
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
