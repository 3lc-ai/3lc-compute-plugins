# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Custom routes for the importer plugin, as relative Litestar route handlers.

Returned by ``ImportPlugin.get_route_handlers()`` and served by the plugin's own app
(in-process for host mode, reverse-proxied for venv) under ``/api/plugins/importer/``
— no static node on the main app, so nothing shadows the generic ``/run`` route. Job
submission / cancellation / queue state stay host-managed via
``/api/plugins/<id>/run`` + ``/api/plugins/jobs`` and the unified ``run_job``
contract, so this module no longer defines its own delegating ``/run``.

Most handlers are ``def`` (Litestar runs them in a threadpool) because they touch
the file-format parsers and the ``tlc`` SDK, which block. The ``/csv/parse``
multipart upload handler stays ``async def`` because it awaits ``UploadFile.read()``.
The ``/browse`` and ``/upload-temp`` routes come from the SDK's shared data-source
route helpers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated, Any

from litestar import get, post
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.params import Body

if TYPE_CHECKING:
    from litestar import Request
    from litestar.handlers import BaseRouteHandler

logger = logging.getLogger(__name__)


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build the importer's custom route handlers (fresh per call, for per-app registration)."""
    # Imported here, not at the top: the package imports this module.
    from tlc_plugin_sdk.shared.url_utils import normalize_path_or_url

    from tlc_plugin_importer import IMPORT_STEPS, formats
    from tlc_plugin_importer.csv_wizard import MAX_HELD_UPLOADS, _parse_csv_file, _parsed_csv_files

    @get("/formats", sync_to_thread=True)
    def list_formats() -> list[dict[str, Any]]:
        """Return all import format definitions (metadata + form fields)."""
        return list(IMPORT_STEPS.values())

    @get("/parse-yolo", sync_to_thread=True)
    def parse_yolo(request: Request[Any, Any, Any]) -> dict[str, Any]:
        """Parse a YOLO dataset.yaml and return available splits + metadata."""
        yaml_path = request.query_params.get("yaml_path", "")
        if not yaml_path.strip():
            return {"error": "yaml_path is required"}
        try:
            yolo = formats.read_yolo(normalize_path_or_url(yaml_path))
        except Exception as exc:
            return {"error": str(exc)}
        return {
            "name": yolo.name,
            "root": yolo.root,
            "splits": list(yolo.images),
            "num_classes": yolo.class_count,
            "class_names": yolo.class_names,
        }

    @get("/parse-coco", sync_to_thread=True)
    def parse_coco(request: Request[Any, Any, Any]) -> dict[str, Any]:
        """Scan a COCO annotations directory and return available splits."""
        annotations_dir = request.query_params.get("annotations_dir", "")
        if not annotations_dir.strip():
            return {"error": "annotations_dir is required"}
        try:
            return formats.scan_coco(normalize_path_or_url(annotations_dir))
        except Exception as exc:
            return {"error": str(exc)}

    @post("/csv/parse", status_code=200)
    async def csv_parse(
        data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
    ) -> dict[str, Any]:
        """Upload and parse a CSV/Excel file, return column metadata + preview."""
        file_bytes = await data.read()
        filename = data.filename or "upload.csv"

        try:
            result = _parse_csv_file(file_bytes, filename)
        except Exception as exc:
            logger.exception("Failed to parse uploaded file: %s", filename)
            return {"error": str(exc), "columns": [], "preview": [], "total_rows": 0}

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
        list_formats,
        parse_yolo,
        parse_coco,
        csv_parse,
        *data_source_route_handlers(),
    ]
