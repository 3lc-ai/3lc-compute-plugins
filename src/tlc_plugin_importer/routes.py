# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Import page's own routes: the CSV / Excel wizard's upload, and the SDK's data-source routes.

Served by the plugin's own app under ``/api/plugins/importer/``. An import itself is the plugin's job.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated, Any

from litestar import post
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.params import Body

if TYPE_CHECKING:
    from litestar.handlers import BaseRouteHandler

logger = logging.getLogger(__name__)


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build the importer's custom route handlers (fresh per call, for per-app registration)."""
    # Imported here, not at the top: the package imports this module.
    from tlc_plugin_importer.csv_wizard import MAX_HELD_UPLOADS, _parse_csv_file, _parsed_csv_files

    @post("/csv/parse", status_code=200)
    async def csv_parse(
        data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
    ) -> dict[str, Any]:
        """Upload and parse a CSV/Excel file, return column metadata + preview."""
        file_bytes = await data.read()
        filename = data.filename or "upload.csv"

        try:
            result = _parse_csv_file(file_bytes, filename)
        except Exception:
            logger.exception("Failed to parse uploaded file: %s", filename)
            error = "The file can't be read as CSV or Excel: save it as a UTF-8 .csv or an .xlsx and upload it again"
            return {"error": error, "columns": [], "preview": [], "total_rows": 0}

        # Store for later execution
        import uuid

        session_id = str(uuid.uuid4())
        _parsed_csv_files[session_id] = {"bytes": file_bytes, "filename": filename}

        if len(_parsed_csv_files) > MAX_HELD_UPLOADS:
            oldest = next(iter(_parsed_csv_files))
            del _parsed_csv_files[oldest]

        result["session_id"] = session_id
        return result

    from tlc_plugin_sdk.shared.data_source_routes import data_source_route_handlers

    return [
        csv_parse,
        *data_source_route_handlers(),
    ]
