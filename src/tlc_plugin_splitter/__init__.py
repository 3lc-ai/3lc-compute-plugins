# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split plugin: split a 3LC table into train, validation and test tables, or make weight revisions of it."""

from __future__ import annotations

from typing import Any

from tlc_plugin_sdk import ComputePlugin, JobContext
from tlc_plugin_sdk.shared.tables import open_table

from tlc_plugin_splitter.request import SplitRequest
from tlc_plugin_splitter.split import plan_split, summary


class SplitterPlugin(ComputePlugin):
    """Split a table into train, validation and test tables, or make sample-weight revisions of it."""

    request_model = SplitRequest

    def check(self, request: SplitRequest) -> dict[str, Any]:
        """What a split of the table would make, or why it can't be made: the rows each part gets."""
        return plan_split(open_table(request.table_url), request).facts()

    def run_job(self, ctx: JobContext) -> None:
        """Make the tables the plan says, reporting them as ``splits`` as they are made.

        The first table made is the job's result (the tables are siblings in one project). The summary says what
        was made and what the split found deciding it; a split stopped or failed before its last table says which
        it made, and one stopped before its first says nothing.
        """
        request: SplitRequest = ctx.request
        table = open_table(request.table_url)
        plan = plan_split(table, request)
        made = plan.make(ctx, table)
        if made:
            ctx.output("summary", summary(plan, made, stopped=ctx.cancelled))
