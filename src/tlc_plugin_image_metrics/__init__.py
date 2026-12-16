# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image Metrics plugin: measure the images of 3LC tables and write the measurements as new tables."""

from __future__ import annotations

import contextlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tlc_plugin_sdk import ComputePlugin, JobContext

from tlc_plugin_image_metrics import routes as _routes
from tlc_plugin_image_metrics.measure import plan_metrics
from tlc_plugin_image_metrics.metrics import METRICS
from tlc_plugin_image_metrics.request import ImageMetricsRequest

#: The run body's key for the preset the page's form came from: the page's to send (a hidden field), never the
#: request's, so the tool never offers it.
PRESET_ID = "_config_id"


def _stamp_last_run(config_id: str) -> None:
    """Record that the preset ``config_id`` was used for a finished run (best-effort, as the list shows it).

    A worker on another machine has its own store, where the preset is not: the stamp then lands nowhere,
    and the run is not failed for it.
    """
    if not config_id:
        return
    with contextlib.suppress(Exception):
        from tlc_plugin_image_metrics.config_store import config_store

        config_store().update_last_run(config_id)


class ImageMetricsPlugin(ComputePlugin):
    """Measure every image of one or more tables and write the measurements as new tables."""

    request_model = ImageMetricsRequest

    _ui_cache: str | None = None

    def get_ui_fragment(self) -> str:
        """The page, with the preset bar's script and the metrics its cards are drawn from (``imMetrics``).

        The metrics are in the page, not asked for, so that the form holds the recommended ones before the runtime
        gives a kept page its form back.
        """
        if self._ui_cache is None:
            from tlc_plugin_sdk.shared.preset_ui import preset_ui_script
            from tlc_plugin_sdk.shared.ui_inject import inject_scripts

            # No "<" in the script, so no text of a metric's can end it.
            metrics = json.dumps([asdict(metric) for metric in METRICS], ensure_ascii=False).replace("<", "\\u003c")
            raw = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
            self._ui_cache = inject_scripts(raw, preset_ui_script(), f"var imMetrics = {metrics};")
        return self._ui_cache

    def check(self, request: ImageMetricsRequest) -> dict[str, Any]:
        """What the job would measure, or why it can't: each table's rows and image columns, and the new tables."""
        return plan_metrics(request).facts()

    def run_job(self, ctx: JobContext) -> None:
        """Measure the tables the plan says, one after another, reporting each new table as ``tables``.

        Its summary says what was measured and which images of each table could not be read, and why; a job stopped
        before its first table has none. A run that made every table stamps the preset it came from (:data:`PRESET_ID`).
        """
        request: ImageMetricsRequest = ctx.request
        ctx.progress(percent=0, label="Opening the tables")
        plan = plan_metrics(request)
        done = plan.make(ctx)
        if not done:
            return
        if len(done) == len(plan.tables):
            _stamp_last_run(str(ctx.params.get(PRESET_ID) or ""))
        ctx.output("summary", plan.summary(done, stopped=ctx.cancelled))

    def get_route_handlers(self) -> list[Any]:
        """Serve Image Metrics' saved presets as relative Litestar handlers."""
        return _routes.get_route_handlers()
