# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split plugin: split a 3LC table into train, validation and test tables, or make weight revisions of it."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import ComputePlugin, JobContext

from tlc_plugin_splitter.request import PART_MODES, SplitRequest, SplitTable

if TYPE_CHECKING:
    from tlc_plugin_splitter.split import Plan, WeightPlan

logger = logging.getLogger(__name__)


def _open(request: SplitRequest) -> Any:
    import tlc
    from tlc_plugin_sdk.request import RequestProblems
    from tlc_plugin_sdk.shared.url_utils import normalize_url

    try:
        return tlc.Table.from_url(normalize_url(request.table_url))
    except Exception as error:
        logger.info("Could not open table %s: %s", request.table_url, error)
        msg = "The table can't be opened: choose a table that exists"
        raise RequestProblems.one(msg, "table_url") from None


def _plan(table: Any, request: SplitRequest) -> Plan | WeightPlan:
    from tlc_plugin_splitter.split import plan_parts, plan_weights

    return plan_parts(table, request) if request.mode in PART_MODES else plan_weights(table, request)


def _cut(ctx: JobContext, table: Any, plan: Plan) -> list[SplitTable]:
    """One table per part: the source with every row outside the part removed."""
    made = []
    everything = set(range(plan.rows))
    for name, keep in plan.parts.items():
        if ctx.cancelled:
            break
        part = table.delete_rows(
            sorted(everything - set(keep)), table_name=name, description=f"{name} split ({len(keep)} rows)"
        )
        made.append(SplitTable(name=name, url=str(part.url), rows=len(keep), groups=plan.groups.get(name)))
        ctx.output("splits", made)
        logger.info("Created %s split: %d rows -> %s", name, len(keep), part.url)
    return made


def _reweigh(ctx: JobContext, table: Any, request: SplitRequest, plan: WeightPlan) -> list[SplitTable]:
    """One revision per plan entry: its rows' sample weights changed in place of copying the table.

    weighted_subset sets the rows it leaves out to 0 and keeps every other weight; binary_sweep sets its rows
    to 1 and the rest to 0. A table without a weight column gets one, every row 1 before the edits.
    """
    import numpy as np
    import tlc
    from tlc._core.objects.tables.from_table.edited_table import EditedTable
    from tlc_plugin_sdk.request import RequestProblems

    from tlc_plugin_splitter.split import sample_weights

    column, weights = sample_weights(table)
    override = None
    if column is None:
        if "weight" in table.rows_schema.values:
            msg = "The table's weight column is not declared as sample weights"
            raise RequestProblems.one(msg, "table_url")
        column = "weight"
        override = {"values": {column: tlc.schemas.SampleWeightSchema(default_value=1.0)}}
    made = []
    for name, keep in plan.revisions:
        if ctx.cancelled:
            break
        desired = np.where(keep, weights, 0.0) if request.mode == "weighted_subset" else keep.astype(np.float64)
        edits: list[object] = []
        if override is not None:
            edits.extend([EditedTable.indices_to_run(list(range(len(weights)))), 1.0])
        for value in np.unique(desired[desired != weights]).tolist():
            changed = np.flatnonzero((desired == value) & (desired != weights)).tolist()
            edits.extend([EditedTable.indices_to_run(changed), float(value)])
        revised = EditedTable(
            input_table_url=table,
            url=table.url.create_sibling(name).create_unique(),
            edits={column: {"runs_and_values": edits}} if edits else {},
            override_table_rows_schema=override,
            description=f"{int(keep.sum())} of {len(weights)} rows weighted (seed {request.seed}), the others at 0",
        )
        revised.ensure_fully_defined()
        revised.write_to_url()
        made.append(SplitTable(name=name, url=str(revised.url), rows=int(keep.sum())))
        ctx.output("splits", made)
    return made


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _summary(request: SplitRequest, plan: Plan | WeightPlan, made: list[SplitTable]) -> dict[str, Any]:
    """The card's summary: what was made, and what the split found deciding it (what it ran with is ``request``)."""
    if request.mode in PART_MODES:
        parts = ", ".join(
            f"{t.name}: {_count(t.rows, 'row')}" + (f" ({_count(t.groups, 'group')})" if t.groups else "") for t in made
        )
        message = f"Split {plan.rows} rows into {parts}."
    elif request.mode == "weighted_subset":
        message = f"Kept {made[0].rows} of {plan.facts()['weighted rows']} weighted rows in {made[0].name}."
    else:
        message = f"Made {len(made)} weight revisions of {plan.rows} rows: " + ", ".join(t.name for t in made) + "."
    found = plan.facts()
    found.pop("parts", None)
    return {"message": message, "details": {"source rows": found.pop("rows"), **found}}


class SplitterPlugin(ComputePlugin):
    """Split a table into train, validation and test tables, or make sample-weight revisions of it."""

    request_model = SplitRequest
    _ui_cache: str | None = None

    def get_ui_fragment(self) -> str:
        """Return the split page."""
        if self._ui_cache is None:
            self._ui_cache = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
        return self._ui_cache

    def check(self, request: SplitRequest) -> dict[str, Any]:
        """What a split of the table would make, or why it can't be made: the rows each part gets."""
        return _plan(_open(request), request).facts()

    def run_job(self, ctx: JobContext) -> None:
        """Make the tables: one per part, or one per weight revision, reporting each as ``splits``.

        Each table's rows are a metric, the first table is what Open opens (the tables are siblings in one
        project), and the summary says what was made.
        """
        from tlc_plugin_splitter.split import Plan

        request: SplitRequest = ctx.request
        ctx.progress(percent=10, label="Splitting table")
        table = _open(request)
        plan = _plan(table, request)
        made = _cut(ctx, table, plan) if isinstance(plan, Plan) else _reweigh(ctx, table, request, plan)
        if ctx.cancelled or not made:
            return
        for split in made:
            ctx.metric(split.name, split.rows)
        ctx.result(made[0].url)
        ctx.output("summary", _summary(request, plan, made))
        ctx.progress(percent=100, label="Split complete")
