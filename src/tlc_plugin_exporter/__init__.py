# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Export plugin: write a 3LC table as CSV, Excel, COCO or a YOLO dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tlc_plugin_sdk import ComputePlugin, JobContext
from tlc_plugin_sdk.request import Checked

from tlc_plugin_exporter.export import plan_export
from tlc_plugin_exporter.request import ExportRequest


class ExportPlugin(ComputePlugin):
    """Export a table to files other tools read: CSV, Excel, COCO annotations or a YOLO dataset."""

    request_model = ExportRequest
    _ui_cache: str | None = None

    def get_ui_fragment(self) -> str:
        """The page, with the SDK's data-source script its output chooser uses."""
        if self._ui_cache is None:
            from tlc_plugin_sdk.shared.data_source_ui import data_source_ui_script
            from tlc_plugin_sdk.shared.ui_inject import inject_scripts

            raw = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
            self._ui_cache = inject_scripts(raw, data_source_ui_script())
        return self._ui_cache

    def check(self, request: ExportRequest) -> Checked:
        """What an export would write, or why it can't: the table's rows and the file it writes, and for the page the
        table's columns and the name it suggests."""
        return plan_export(request).checked()

    def run_job(self, ctx: JobContext) -> None:
        """Write the export the plan says, and report it as ``exported``.

        A stop before the write writes nothing, and so does one before a CSV or Excel file for a bucket is uploaded;
        one later comes too late, and the summary says so.
        """
        request: ExportRequest = ctx.request
        plan = plan_export(request)
        if ctx.cancelled:
            return
        exported = plan.make(ctx)
        if exported is None:
            return
        ctx.output("exported", exported)
        ctx.output("summary", plan.summary(exported, stopped=ctx.cancelled))

    def get_route_handlers(self) -> list[Any]:
        """What the output chooser browses."""
        from tlc_plugin_sdk.shared.data_source_routes import data_source_route_handlers

        return list(data_source_route_handlers())
