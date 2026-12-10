# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image Metrics' saved presets, as relative Litestar route handlers.

Returned by ``ImageMetricsPlugin.get_route_handlers()`` and served by the plugin's own app under
``/api/plugins/image-metrics/``: the preset bar's list, save and delete. Jobs, their check and their list are
the host's. Handlers are ``def`` (Litestar runs them in a threadpool) because the config store blocks.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from litestar import get, post
from litestar.params import FromPath

if TYPE_CHECKING:
    from litestar.handlers import BaseRouteHandler


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build Image Metrics' preset routes (fresh per call, for per-app registration)."""

    @get("/configs", sync_to_thread=True)
    def list_configs() -> list[dict[str, Any]]:
        from tlc_plugin_image_metrics.config_store import config_store

        store = config_store()
        return [asdict(c) for c in store.list_configs()]

    @post("/configs", status_code=200, sync_to_thread=True)
    def save_config(data: dict[str, Any]) -> dict[str, Any]:
        from tlc_plugin_image_metrics.config_store import ImageMetricsConfig, config_store

        store = config_store()
        config = store.save_config(
            ImageMetricsConfig(
                id=data.get("id", ""),
                name=data.get("name", "Untitled"),
                metric_ids=data.get("metric_ids", []),
                output_name_suffix=data.get("output_name_suffix", "metrics"),
                table_urls=[str(u) for u in (data.get("table_urls") or [])],
                created=data.get("created", ""),
                last_run=data.get("last_run"),
            )
        )
        return {"id": config.id, "created": config.created}

    @post("/configs/{config_id:str}/delete", status_code=200, sync_to_thread=True)
    def delete_config(config_id: FromPath[str]) -> dict[str, Any]:
        from tlc_plugin_image_metrics.config_store import config_store

        store = config_store()
        if store.delete_config(config_id):
            return {"deleted": True}
        return {"error": "Not found"}

    return [
        list_configs,
        save_config,
        delete_config,
    ]
