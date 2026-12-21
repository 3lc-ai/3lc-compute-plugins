# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Import plugin: make 3LC tables from YOLO, COCO, image folders, unlabeled images and CSV / Excel files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import ComputePlugin
from tlc_plugin_sdk.request import Checked

from tlc_plugin_importer import csv_wizard
from tlc_plugin_importer import routes as _routes
from tlc_plugin_importer.formats import machine_name
from tlc_plugin_importer.plan import (
    listed_here,
    plan_import,
    refuse_missing_sources,
    register_alias,
    unregister_primary_alias,
)
from tlc_plugin_importer.request import ImportRequest

if TYPE_CHECKING:
    from tlc_plugin_sdk.job_context import JobContext


class ImportPlugin(ComputePlugin):
    """Import a dataset into a 3LC project: one table per split, its images referred to through a URL alias."""

    request_model = ImportRequest

    _ui_cache: str | None = None

    def get_ui_fragment(self) -> str:
        """The page, with the SDK's data-source, alias and landed-table scripts its own script uses."""
        if self._ui_cache is None:
            from tlc_plugin_sdk.shared.alias_ui import alias_ui_script
            from tlc_plugin_sdk.shared.data_source_ui import data_source_ui_script
            from tlc_plugin_sdk.shared.table_landed import table_landed_script
            from tlc_plugin_sdk.shared.ui_inject import inject_scripts

            raw = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
            self._ui_cache = inject_scripts(raw, data_source_ui_script(), alias_ui_script(), table_landed_script())
        return self._ui_cache

    def check(self, request: ImportRequest) -> dict[str, Any] | Checked:
        """What an import would make, or why it can't be made: its datasets, and the splits and classes found, with
        the splits for the page to tick.

        A YOLO YAML or COCO annotations that are not on this machine may be on the node the import runs on: the
        answer then only says so, and the job reads them there.
        """
        if not listed_here(request):
            return {"not found on": machine_name()}
        plan = plan_import(request)
        return Checked(facts=plan.facts(), page=plan.page())

    def prepare_job(self, ctx: JobContext) -> None:
        """Hand the wizard's uploaded file to its job process without another network hop."""
        ctx.params.pop("_csv_upload", None)  # only an upload this worker holds is taken
        if ctx.params.get("format") == "csv":
            upload = csv_wizard._parsed_csv_files.pop(str(ctx.params.get("session_id", "")), None)
            if upload is not None:
                ctx.params["_csv_upload"] = upload

    def run_job(self, ctx: JobContext) -> None:
        """Make the tables the plan says, reporting them as ``tables`` as they are made.

        The sources are looked for and the alias is registered before any table is made, so an import that
        can't run leaves nothing behind. The first table is what Open opens.
        """
        request: ImportRequest = ctx.request
        project = request.project or str(ctx.params.get("project_name") or "").strip()
        if request.format == "csv":
            csv_wizard.run_csv_import(ctx, project)
            return
        if not project:
            ctx.fail("Give the project to import into (project)")
        refuse_missing_sources(request)
        plan = plan_import(request)
        alias = register_alias(ctx, request, project, plan.alias_root)
        try:
            plan.run(ctx, project)
        finally:
            unregister_primary_alias(alias)

    def get_route_handlers(self) -> list[Any]:
        """The page's own routes: the wizard's upload, and what the source fields browse."""
        return _routes.get_route_handlers()
