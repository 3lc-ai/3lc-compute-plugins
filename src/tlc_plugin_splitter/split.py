# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""A split's plan: which rows go where, the tables that makes, and what to say of it.

The check and the job plan the same way (:func:`plan_split`); the check answers with the plan's facts, the job makes
its tables (:func:`make_tables`) and says what it made (:func:`summary`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.request import TRY_AGAIN, RequestProblems
from tlc_plugin_sdk.shared.tables import table_name
from tlc_plugin_sdk.words import count

from tlc_plugin_splitter.request import PART_MODES, SplitRequest, SplitTable

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import numpy.typing as npt
    from tlc_plugin_sdk import JobContext

logger = logging.getLogger(__name__)


def plan_split(table: Any, request: SplitRequest) -> Plan | WeightPlan:
    """What ``request`` makes of ``table``: a cut into parts, or weight revisions.

    Raises:
        RequestProblems: When the table can't be split so.

    """
    return plan_parts(table, request) if request.mode in PART_MODES else plan_weights(table, request)


def make_tables(
    ctx: JobContext, plan: Plan | WeightPlan, write: Callable[[str], SplitTable], source: Any
) -> list[SplitTable]:
    """Each table ``plan`` makes beside ``source``, in turn, reported as ``splits`` as it is made; a stop ends it
    between two.

    The first table made is the job's result, so a split stopped or failed after it has Open. A write that fails
    says what was made before it, then fails the job with a sentence: a location that can't be written to fails the
    same way each time, and is named.
    """
    made: list[SplitTable] = []
    for name in plan.planned:
        if ctx.cancelled:
            break
        ctx.progress(percent=100 * len(made) // len(plan.planned), label=f"Making {name}")
        try:
            table = write(name)
        except Exception as error:
            logger.exception("Writing %s failed", name)
            if made:
                ctx.output("summary", summary(plan, made, failed=name))
            why = TRY_AGAIN
            if isinstance(error, PermissionError):
                why = (
                    f"the location beside {table_name(str(source.url))} can't be written to; give the machine the "
                    "split runs on write access there"
                )
            ctx.fail(f"{name} could not be written: {why}")
        made.append(table)
        if len(made) == 1:
            ctx.result(table.url)
        ctx.output("splits", made)
        logger.info("Made %s: %d rows -> %s", table.name, table.rows, table.url)
    return made


def summary(plan: Plan | WeightPlan, made: list[SplitTable], stopped: bool = False, failed: str = "") -> dict[str, Any]:
    """The job's summary: what it made and what the split found deciding it.

    A split stopped or failed before its last table says which it made; one stopped too late says so.
    """
    if len(made) < len(plan.planned):
        listed = ", ".join(f"{t.name} ({count(t.rows, 'row')})" for t in made)
        message = f"Made {len(made)} of {len(plan.planned)} tables: {listed}. "
        message += f"{failed} failed." if failed else "The split was stopped."
    elif stopped:
        message = "The split finished before it could be stopped. " + plan.message(made)
    else:
        message = plan.message(made)
    return {"message": message, "details": {"source rows": plan.rows, **plan.found}}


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
    """A cut into parts: each part's rows (indices into the source), and what the split found deciding."""

    rows: int
    parts: dict[str, list[int]] = field(default_factory=dict)
    groups: dict[str, int] = field(default_factory=dict)
    found: dict[str, Any] = field(default_factory=dict)

    def facts(self) -> dict[str, Any]:
        """What the check answers: the source's rows, each part's rows (and groups), what the split found."""
        facts: dict[str, Any] = {"rows": self.rows, "parts": {name: len(rows) for name, rows in self.parts.items()}}
        if self.groups:
            facts["groups"] = dict(self.groups)
        return {**facts, **self.found}

    @property
    def planned(self) -> list[str]:
        """The tables it makes, in order."""
        return list(self.parts)

    def make(self, ctx: JobContext, table: Any) -> list[SplitTable]:
        """One table per part: the source with every row outside the part removed."""
        everything = set(range(self.rows))

        def write(name: str) -> SplitTable:
            keep = self.parts[name]
            part = table.delete_rows(
                sorted(everything - set(keep)), table_name=name, description=f"{name} split ({len(keep)} rows)"
            )
            # delete_rows writes the part on the side, which skips a location that can't be written to.
            part.write_to_url()
            return SplitTable(name=name, url=str(part.url), rows=len(keep), groups=self.groups.get(name))

        return make_tables(ctx, self, write, table)

    def message(self, made: list[SplitTable]) -> str:
        """The job's sentence: the rows (and groups) each part got."""
        parts = ", ".join(
            f"{t.name}: {count(t.rows, 'row')}" + (f" ({count(t.groups, 'group')})" if t.groups else "") for t in made
        )
        return f"Split {self.rows} rows into {parts}."


def plan_parts(table: Any, request: SplitRequest) -> Plan:
    """Decide which rows go to train, val and test, for the random, stratified and grouped modes.

    Raises:
        RequestProblems: When the table can't be split so.

    """
    import numpy as np
    from tlc_plugin_sdk.shared.labels import find_label_column

    total = len(table)
    parts = request.parts()
    if total < len(parts):
        msg = f"The table has {total} rows: too few for {len(parts)} parts"
        raise RequestProblems.one(msg, "table_url")
    rng = np.random.default_rng(request.seed)
    plan = Plan(rows=total)
    if request.mode == "grouped":
        return _plan_groups(table, request, plan)
    order = np.arange(total)
    if request.mode == "stratified":
        column = find_label_column(table)
        if column is None:
            msg = "The table has no categorical label column to stratify by: choose random"
            raise RequestProblems.one(msg, "mode")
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
            raise RequestProblems.one(msg, "group_column")
        values = table.get_column_as_pyarrow_array(column, combine_chunks=True).to_pylist()
    else:
        values = list(range(plan.rows))
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(values):
        if value is None or isinstance(value, (dict, list)) or str(value).strip() == "":
            msg = f"Row {index} has no value in {column} to group by"
            raise RequestProblems.one(msg, "group_column")
        groups.setdefault(json.dumps(value, sort_keys=True), []).append(index)
    parts = request.parts()
    if len(groups) < len(parts):
        msg = f"The table has {len(groups)} groups: too few for {len(parts)} parts"
        raise RequestProblems.one(msg, "group_column")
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

    return pc.dictionary_encode(labels).indices.fill_null(-1).to_numpy(zero_copy_only=False)  # ty: ignore[missing-attribute]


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


#: The sample-weight column a revision adds to a table that has none.
NEW_WEIGHT_COLUMN = "weight"
#: The fact a weight plan finds: the rows at a weight above 0.
WEIGHTED_ROWS = "weighted rows"
#: The fact of the name a weighted subset's revision gets, and of the start of a sweep's revisions' names.
TABLE_NAME, NAMES_START = "table name", "table names start with"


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
        raise RequestProblems.one(msg, "table_url")
    return column, values


@dataclass
class WeightPlan:
    """Weight revisions: each one's name and its rows at a weight above 0, and the weights they start from."""

    request: SplitRequest
    column: str | None
    weights: Any
    found: dict[str, Any]
    revisions: list[tuple[str, Any]] = field(default_factory=list)
    naming: dict[str, str] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        """The source's rows."""
        return len(self.weights)

    @property
    def planned(self) -> list[str]:
        """The revisions it makes, in order."""
        return [name for name, _ in self.revisions]

    def facts(self) -> dict[str, Any]:
        """What the check answers: the source's rows, its weighted rows, each revision's kept rows, and its names."""
        parts = {name: int(keep.sum()) for name, keep in self.revisions}
        return {"rows": self.rows, "parts": parts, **self.found, **self.naming}

    def make(self, ctx: JobContext, table: Any) -> list[SplitTable]:
        """One revision per entry: its rows' sample weights changed in place of copying the table.

        weighted_subset sets the rows it leaves out to 0 and keeps every other weight; binary_sweep sets its
        rows to 1 and the rest to 0. A table without a weight column gets one, every row 1 before the edits.
        """
        import numpy as np
        import tlc
        from tlc._core.objects.tables.from_table.edited_table import EditedTable

        column, weights, override = self.column, self.weights, None
        if column is None:
            column = NEW_WEIGHT_COLUMN
            override = {"values": {column: tlc.schemas.SampleWeightSchema(default_value=1.0)}}
        keeps_weights = self.request.mode == "weighted_subset"
        keeps = dict(self.revisions)

        def write(name: str) -> SplitTable:
            keep = keeps[name]
            desired = np.where(keep, weights, 0.0) if keeps_weights else keep.astype(np.float64)
            edits: list[object] = []
            if override is not None:
                edits.extend([EditedTable.indices_to_run(list(range(len(weights)))), 1.0])
            for value in np.unique(desired[desired != weights]).tolist():
                changed = np.flatnonzero((desired == value) & (desired != weights)).tolist()
                edits.extend([EditedTable.indices_to_run(changed), float(value)])
            rows = int(keep.sum())
            revised = EditedTable(
                input_table_url=table,
                url=table.url.create_sibling(name).create_unique(),
                edits={column: {"runs_and_values": edits}} if edits else {},
                override_table_rows_schema=override,
                description=f"{rows} of {len(weights)} rows weighted (seed {self.request.seed}), the others at 0",
            )
            revised.ensure_fully_defined()
            revised.write_to_url()
            return SplitTable(name=name, url=str(revised.url), rows=rows)

        return make_tables(ctx, self, write, table)

    def message(self, made: list[SplitTable]) -> str:
        """The job's sentence: the rows kept, or the revisions made."""
        if self.request.mode == "weighted_subset":
            return f"Kept {made[0].rows} of {self.found[WEIGHTED_ROWS]} weighted rows in {made[0].name}."
        return f"Made {len(made)} weight revisions of {self.rows} rows: " + ", ".join(t.name for t in made) + "."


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
    if column is None and NEW_WEIGHT_COLUMN in table.rows_schema.values:
        msg = f"The table's {NEW_WEIGHT_COLUMN} column is not declared as sample weights"
        raise RequestProblems.one(msg, "table_url")
    positive = np.flatnonzero(weights > 0)
    plan = WeightPlan(request=request, column=column, weights=weights, found={WEIGHTED_ROWS: len(positive)})
    rng = np.random.default_rng(request.seed)
    if request.mode == "weighted_subset":
        count = request.keep_count or 0
        if count > len(positive):
            msg = f"Asked to keep {count} rows, but the table has {len(positive)} weighted rows"
            raise RequestProblems.one(msg, "keep_count")
        excluded = rng.choice(positive, len(positive) - count, replace=False)
        keep = weights > 0
        keep[excluded] = False
        plan.revisions.append((request.table_name or f"weighted_subset_{count}", keep))
        plan.naming[TABLE_NAME] = plan.revisions[0][0]
        return plan
    if max(request.counts) > len(weights):
        msg = f"Asked for {max(request.counts)} rows, but the table has {len(weights)}"
        raise RequestProblems.one(msg, "counts")
    order = np.concatenate((rng.permutation(positive), rng.permutation(np.flatnonzero(weights == 0))))
    prefix = request.table_name or "binary_selection"
    plan.naming[NAMES_START] = prefix
    for count in sorted(request.counts):
        keep = np.zeros(len(weights), dtype=bool)
        keep[order[:count]] = True
        plan.revisions.append((f"{prefix}_{count}", keep))
    return plan
