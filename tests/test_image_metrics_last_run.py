# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""A run stamps the preset it came from best-effort: a preset that isn't there never fails the run."""

from __future__ import annotations

from pathlib import Path

import pytest
from tlc_plugin_sdk.shared import config_store as sdk_config_store


def test_no_preset_or_an_unknown_one_stamps_nothing_and_raises_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tlc_plugin_image_metrics import _stamp_last_run

    monkeypatch.setattr(sdk_config_store, "CONFIG_ROOT", tmp_path)
    _stamp_last_run("")
    _stamp_last_run("not-there")
    monkeypatch.setattr(sdk_config_store, "CONFIG_ROOT", None)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("no home"))))
    _stamp_last_run("p1")  # a worker with no store: the run is not failed for it
