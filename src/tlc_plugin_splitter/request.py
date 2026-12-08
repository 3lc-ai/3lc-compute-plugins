# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a split runs with: the page's fields, the job's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from tlc_plugin_sdk.request import RunRequest

#: The ways Split makes tables from one source table. The first three cut it into train, validation and
#: test tables; the last two keep its rows and set sample weights.
Mode = Literal["random", "stratified", "grouped", "weighted_subset", "binary_sweep"]
#: The modes that cut a table into parts by percentages.
PART_MODES: frozenset[str] = frozenset({"random", "stratified", "grouped"})
#: The parts a cut makes, in order.
PARTS = ("train", "val", "test")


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
    entry of counts, that many rows at weight 1 and the rest at 0, each holding the smaller ones. The new
    tables reference the source's rows without copying them. The job reports the tables it made as `splits`.
    """

    tool: ClassVar[str] = "split"
    tool_title: ClassVar[str] = "Split a table"
    outputs: ClassVar[Mapping[str, Any]] = {"splits": list[SplitTable]}

    table_url: str = Field(min_length=1, description="The table to split")
    mode: Mode = Field("random", description="How to split: random, stratified, grouped, weighted_subset, binary_sweep")
    train_pct: int = Field(70, ge=1, le=98, description="random, stratified, grouped: the train part's percentage")
    val_pct: int = Field(20, ge=1, le=98, description="random, stratified, grouped: the validation part's percentage")
    test_pct: int = Field(10, ge=0, le=98, description="random, stratified, grouped: the test part's percentage")
    seed: int = Field(42, ge=0, description="The random seed: the same seed and table make the same split")
    group_column: str = Field(
        "", max_length=200, description="grouped: the column whose value keeps rows together; empty: each row alone"
    )
    keep_count: int | None = Field(None, ge=1, description="weighted_subset: how many weighted rows to keep")
    counts: list[int] = Field(
        default_factory=list, max_length=50, description="binary_sweep: the rows at weight 1 in each revision"
    )
    table_name: str = Field(
        "",
        max_length=100,
        description="weighted_subset: the new table's name; binary_sweep: the start of each new table's name",
    )

    @field_validator("table_url", "group_column", "table_name", mode="before")
    @classmethod
    def _stripped(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("seed", mode="before")
    @classmethod
    def _seed(cls, value: object) -> object:
        # An empty seed field is the default seed, as the page shows it.
        return 42 if value is None or value == "" else value

    @field_validator("keep_count", mode="before")
    @classmethod
    def _keep_count(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("counts", mode="before")
    @classmethod
    def _counts(cls, value: object) -> object:
        # The page types counts as text: "10, 50 100".
        if isinstance(value, str):
            return [part for part in re.split(r"[\s,;]+", value.strip()) if part]
        return value

    @model_validator(mode="after")
    def _fits_its_mode(self) -> SplitRequest:
        if self.mode in PART_MODES:
            total = self.train_pct + self.val_pct + self.test_pct
            if total != 100:
                msg = f"Train, validation and test add up to {total}%, not 100%"
                raise ValueError(msg)
        if self.mode == "weighted_subset" and self.keep_count is None:
            msg = "Say how many rows to keep (keep_count)"
            raise ValueError(msg)
        if self.mode == "binary_sweep":
            if not self.counts:
                msg = "Give at least one count of rows to weight (counts)"
                raise ValueError(msg)
            if any(count < 1 for count in self.counts) or len(set(self.counts)) != len(self.counts):
                msg = "Counts are different whole numbers of rows, each at least 1"
                raise ValueError(msg)
        if self.table_name in {".", ".."} or any(c in self.table_name for c in "/\\%"):
            msg = "A table name is one name, not a path"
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


def table_label(url: str) -> str:
    """A table's name as a person knows it: its dataset and table, from the URL's layout."""
    found = re.search(r"/datasets/([^/]+)/tables/([^/]+)", url)
    if found:
        return f"{found.group(1)}/{found.group(2)}"
    return url.rstrip("/").rsplit("/", 1)[-1] or url
