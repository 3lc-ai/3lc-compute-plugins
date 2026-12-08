# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""How Split decides: part sizes, which rows go where, and the weight revisions. Shared by the check and the job."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.request import RequestProblems

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from tlc_plugin_splitter.request import SplitRequest


def part_sizes(total: int, percents: list[int]) -> list[int]:
    """Divide ``total`` items by ``percents`` (summing to 100), every part at least one.

    Each part gets its share rounded down, and the items left over go to the parts with the largest
    remainders, the first part first on a tie: 105 rows at 70/20/10 are 74/21/10.
    """
    exact = [total * pct / 100 for pct in percents]
    sizes = [int(share) for share in exact]
    for index in sorted(range(len(sizes)), key=lambda i: (sizes[i] - exact[i], i))[: total - sum(sizes)]:
        sizes[index] += 1
    for index, size in enumerate(sizes):
        while size < 1:
            donor = max(range(len(sizes)), key=lambda i: sizes[i])
            sizes[donor] -= 1
            size += 1
        sizes[index] = size
    return sizes


@dataclass
class Plan:
    """What a split will make: each part's rows (indices into the source), and what it found deciding."""

    rows: int
    parts: dict[str, list[int]] = field(default_factory=dict)
    groups: dict[str, int] = field(default_factory=dict)
    found: dict[str, Any] = field(default_factory=dict)

    def facts(self) -> dict[str, Any]:
        """What the page shows: the source's rows, each part's rows (and groups), what the split found."""
        facts: dict[str, Any] = {"rows": self.rows, "parts": {name: len(rows) for name, rows in self.parts.items()}}
        if self.groups:
            facts["groups"] = dict(self.groups)
        facts.update(self.found)
        return facts


def _problem(message: str, field_name: str = "") -> RequestProblems:
    return RequestProblems.one(message, field_name)


def plan_parts(table: Any, request: SplitRequest) -> Plan:
    """Decide which rows go to train, val and test, for the random, stratified and grouped modes.

    Raises:
        RequestProblems: When the table can't be split so.

    """
    import numpy as np

    total = len(table)
    parts = request.parts()
    if total < len(parts):
        msg = f"The table has {total} rows: too few for {len(parts)} parts"
        raise _problem(msg, "table_url")
    rng = np.random.default_rng(request.seed)
    plan = Plan(rows=total)
    if request.mode == "grouped":
        return _plan_groups(table, request, plan)
    order = np.arange(total)
    if request.mode == "stratified":
        column = find_label_column(table)
        if column is None:
            msg = "The table has no categorical label column to stratify by: choose random"
            raise _problem(msg, "mode")
        order = _stratified_order(order, _classes(table.get_column_as_pyarrow_array(column, combine_chunks=True)), rng)
        plan.found["label column"] = column
    else:
        rng.shuffle(order)
    sizes = part_sizes(total, [pct for _, pct in parts])
    start = 0
    for (name, _), size in zip(parts, sizes):
        plan.parts[name] = sorted(order[start : start + size].tolist())
        start += size
    return plan


def _plan_groups(table: Any, request: SplitRequest, plan: Plan) -> Plan:
    """Keep every row of one group in one part; the percentages count groups, ordered by the seed."""
    column = request.group_column
    if column:
        if column not in table.rows_schema.values:
            names = ", ".join(sorted(table.rows_schema.values)[:20])
            msg = f"The table has no column {column}; its columns are {names}"
            raise _problem(msg, "group_column")
        values = table.get_column_as_pyarrow_array(column, combine_chunks=True).to_pylist()
    else:
        values = list(range(plan.rows))
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(values):
        if value is None or isinstance(value, (dict, list)) or str(value).strip() == "":
            msg = f"Row {index} has no value in {column} to group by"
            raise _problem(msg, "group_column")
        groups.setdefault(json.dumps(value, sort_keys=True), []).append(index)
    parts = request.parts()
    if len(groups) < len(parts):
        msg = f"The table has {len(groups)} groups: too few for {len(parts)} parts"
        raise _problem(msg, "group_column")
    ordered = sorted(groups, key=lambda key: hashlib.sha256(f"{request.seed}:{key}".encode()).digest())
    start = 0
    for (name, _), size in zip(parts, part_sizes(len(groups), [pct for _, pct in parts])):
        chosen = ordered[start : start + size]
        plan.parts[name] = sorted(index for key in chosen for index in groups[key])
        plan.groups[name] = size
        start += size
    if column:
        plan.found["group column"] = column
    return plan


def _classes(labels: Any) -> Any:
    """Each row's class as a number; the rows without a label are a class of their own, so every row is split."""
    import pyarrow.compute as pc

    return pc.dictionary_encode(labels).indices.fill_null(-1).to_numpy(zero_copy_only=False)


def _stratified_order(indices: npt.NDArray[np.int64], labels: Any, rng: np.random.Generator) -> Any:
    """Shuffle each class and spread it evenly over the order, so every cut of the order keeps the class shares.

    The k-th of a class's n rows sits at (k + 0.5) / n: a class of 20 among 100 rows has one row in every five.
    """
    import numpy as np

    members, positions = [], []
    for label in np.unique(labels):
        shuffled = rng.permutation(indices[labels == label])
        members.append(shuffled)
        positions.append((np.arange(len(shuffled)) + 0.5) / len(shuffled))
    order = np.argsort(np.concatenate(positions), kind="stable")
    return np.concatenate(members)[order]


def find_label_column(table: Any) -> str | None:
    """A categorical label column in the table's schema, if it has one."""
    from tlc_plugin_sdk.shared.labels import find_label_column as find

    return find(table)


def sample_weights(table: Any) -> tuple[str | None, Any]:
    """The table's sample-weight column and its values, read without decoding samples.

    No weight column means every row weighs 1. Empty cells take the column's declared default.

    Raises:
        RequestProblems: When a weight is negative, not finite, or missing without a default.

    """
    import numpy as np
    import pyarrow as pa

    column = table.weights_column_name
    if column is None:
        return None, np.ones(len(table), dtype=np.float64)
    array = table.get_column_as_pyarrow_array(column).cast(pa.float64())
    default = None
    if array.null_count:
        value_schema = table.rows_schema.values[column].value
        default = value_schema.default_value if value_schema is not None else None
    values = np.asarray(
        (array.fill_null(default) if default is not None else array).to_numpy(zero_copy_only=False), dtype=np.float64
    )
    if values.ndim != 1 or len(values) != len(table) or not np.all(np.isfinite(values)) or np.any(values < 0):
        msg = f"The table's weights ({column}) must be numbers of 0 or more on every row"
        raise _problem(msg, "table_url")
    return column, values


@dataclass
class WeightPlan:
    """The weight revisions a split will make: each one's name and its rows at a weight above 0."""

    rows: int
    weighted: int
    column: str | None
    revisions: list[tuple[str, Any]] = field(default_factory=list)

    def facts(self) -> dict[str, Any]:
        """What the page shows: the source's rows, its weighted rows, each revision's kept rows."""
        return {
            "rows": self.rows,
            "weighted rows": self.weighted,
            "parts": {name: int(keep.sum()) for name, keep in self.revisions},
        }


def plan_weights(table: Any, request: SplitRequest) -> WeightPlan:
    """Decide the weight revisions of the weighted_subset and binary_sweep modes.

    weighted_subset keeps ``keep_count`` of the rows that have a weight and sets the others to 0.
    binary_sweep orders the rows (those with a weight first) by the seed and gives each count its first
    rows weight 1, so every smaller revision is inside the larger ones.

    Raises:
        RequestProblems: When the table has fewer rows than a count asks for, or a weight column that isn't its
            sample weights (a new one would take its name).

    """
    import numpy as np

    column, weights = sample_weights(table)
    if column is None and "weight" in table.rows_schema.values:
        msg = "The table's weight column is not declared as sample weights"
        raise _problem(msg, "table_url")
    positive = np.flatnonzero(weights > 0)
    plan = WeightPlan(rows=len(weights), weighted=len(positive), column=column)
    rng = np.random.default_rng(request.seed)
    if request.mode == "weighted_subset":
        count = int(request.keep_count or 0)
        if count > len(positive):
            msg = f"Asked to keep {count} rows, but the table has {len(positive)} weighted rows"
            raise _problem(msg, "keep_count")
        excluded = rng.choice(positive, len(positive) - count, replace=False)
        keep = weights > 0
        keep[excluded] = False
        plan.revisions.append((request.table_name or f"weighted_subset_{count}", keep))
        return plan
    if max(request.counts) > len(weights):
        msg = f"Asked for {max(request.counts)} rows, but the table has {len(weights)}"
        raise _problem(msg, "counts")
    order = np.concatenate((rng.permutation(positive), rng.permutation(np.flatnonzero(weights == 0))))
    prefix = request.table_name or "binary_selection"
    for count in sorted(request.counts):
        keep = np.zeros(len(weights), dtype=bool)
        keep[order[:count]] = True
        plan.revisions.append((f"{prefix}_{count}", keep))
    return plan
