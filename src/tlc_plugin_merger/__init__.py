# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Merge plugin: stack the rows of two or more 3LC tables into one new table."""

from __future__ import annotations

from typing import Any

from tlc_plugin_sdk import ComputePlugin, JobContext

from tlc_plugin_merger.merge import plan_merge
from tlc_plugin_merger.request import MergeRequest


class MergePlugin(ComputePlugin):
    """Merge two or more tables with the same columns into one, their rows stacked in the order given."""

    request_model = MergeRequest

    def check(self, request: MergeRequest) -> dict[str, Any]:
        """What a merge of the tables would make, or why it can't be made: its rows, its place and its name."""
        return plan_merge(request).facts()

    def run_job(self, ctx: JobContext) -> None:
        """Make the table the plan says, and report it as ``merged``.

        A stop that comes while the tables are opened writes nothing. The join is one call that writes the table,
        so a stop during it comes too late: the table is reported, and the summary says so.
        """
        request: MergeRequest = ctx.request
        ctx.progress(percent=0, label="Opening the tables")
        plan = plan_merge(request)
        if ctx.cancelled:
            return
        ctx.progress(percent=50, label=f"Merging {len(plan.tables)} tables")
        made = plan.make(ctx)
        ctx.output("merged", made)
        ctx.result(made.url)
        ctx.output(
            "summary",
            {
                "message": plan.message(made, stopped=ctx.cancelled),
                "details": {"tables": len(plan.tables), "columns": plan.columns},
            },
        )
