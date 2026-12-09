# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split plugin: split a 3LC table into train, validation and test tables, or make weight revisions of it."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tlc_plugin_sdk import ComputePlugin, JobContext

from tlc_plugin_splitter.request import SplitRequest
from tlc_plugin_splitter.split import plan_split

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
        return plan_split(_open(request), request).facts()

    def run_job(self, ctx: JobContext) -> None:
        """Make the tables the plan says, reporting them as ``splits`` as they are made.

        The first table is what Open opens (the tables are siblings in one project), and the summary says what
        was made and what the split found deciding it.
        """
        request: SplitRequest = ctx.request
        table = _open(request)
        plan = plan_split(table, request)
        made = plan.make(ctx, table)
        if ctx.cancelled or not made:
            return
        ctx.result(made[0].url)
        ctx.output("summary", {"message": plan.message(made), "details": {"source rows": plan.rows, **plan.found}})
