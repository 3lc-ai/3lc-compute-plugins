# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""An import's alias: where the project's alias points, and the folder the rows are folded from.

The alias the project keeps points at the folder as the person picked it; a run the host pointed at a copy of
the data reads the copy. ``tlc`` and the alias store are stand-ins here; ``test_importer_alias_persistence.py``
writes real ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _importer_data import FakeTlc, class_folders, run_import
from tlc_plugin_sdk import JobFailed
from tlc_plugin_sdk.shared import aliases

from tlc_plugin_importer import ImportPlugin, csv_wizard
from tlc_plugin_importer.plan import _picked_root
from tlc_plugin_importer.request import ImportRequest

_register_source_alias = aliases.register_source_alias


@pytest.fixture
def registered(fake_tlc: FakeTlc, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each alias as it would be stored: the SDK's own rule for the three folders, on a stand-in for the store."""
    calls: list[dict[str, Any]] = []

    def register(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"token": kwargs["alias_token"], "path": kwargs["image_folder"], "primary_created": False}

    monkeypatch.setattr(aliases, "register_source_alias", _register_source_alias)
    monkeypatch.setattr(aliases, "register_alias", register)
    return calls


def _folder(folder: Path | str, **fields: Any) -> dict[str, Any]:
    return {"format": "folder", "folder_path": str(folder), "project": "Fire", "alias_token": "FIRE", **fields}


def test_data_read_in_place_gets_an_alias_on_its_folder(registered: list[dict[str, Any]], tmp_path: Path) -> None:
    folder = class_folders(tmp_path / "fire")
    run_import(_folder(folder), tmp_path / "job")
    (alias,) = registered
    assert (alias["project_name"], alias["alias_token"], alias["image_folder"]) == ("Fire", "FIRE", str(folder))
    assert alias["remote_path"] is None and alias["root_url"] is None


def test_an_alias_without_a_token_takes_the_projects(registered: list[dict[str, Any]], tmp_path: Path) -> None:
    run_import({**_folder(class_folders(tmp_path / "fire")), "alias_token": "", "project": "My fire"}, tmp_path / "job")
    assert registered[0]["alias_token"] == aliases.default_alias_token("My fire")


def test_the_project_root_chosen_is_the_aliass_too(registered: list[dict[str, Any]], tmp_path: Path) -> None:
    body = {**_folder(class_folders(tmp_path / "fire")), "project_root_url": "s3://b/projects/"}
    run_import(body, tmp_path / "job")
    assert registered[0]["root_url"] == "s3://b/projects"


@pytest.mark.parametrize("picked", ["alias_source_folder", "submitted_sources"])
def test_a_copy_read_for_one_run_keeps_the_alias_on_the_picked_folder(
    registered: list[dict[str, Any]], tmp_path: Path, picked: str
) -> None:
    """The host pointed this run at a copy on the node: the rows are folded from the copy, the alias stays put."""
    copy = class_folders(tmp_path / "stage" / "fire-1a2b")
    source = {"alias_source_folder": "s3://b/data/fire"}
    if picked == "submitted_sources":
        source = {"submitted_sources": {"folder_path": "s3://b/data/fire"}}
    run_import(_folder(copy, alias_folder="s3://b/data/fire", **source), tmp_path / "job")
    assert registered[0]["image_folder"] == str(copy)  # the session's alias: the files read
    assert registered[0]["remote_path"] == "s3://b/data/fire"  # the project's alias: where they came from


def test_an_alias_above_the_source_moves_by_the_same_subfolders(
    registered: list[dict[str, Any]], tmp_path: Path
) -> None:
    copy = class_folders(tmp_path / "coco" / "images" / "train")
    body = _folder(copy, alias_folder="s3://b/coco", alias_source_folder="s3://b/coco/images/train")
    run_import(body, tmp_path / "job")
    assert registered[0]["image_folder"] == str(tmp_path / "coco")
    assert registered[0]["remote_path"] == "s3://b/coco"


def test_an_alias_above_a_copy_that_lost_the_layout_is_refused(
    registered: list[dict[str, Any]],
    fake_tlc: FakeTlc,
    tmp_path: Path,
) -> None:
    copy = class_folders(tmp_path / "stage" / "train-1a2b")
    body = _folder(copy, alias_folder="s3://b/coco", alias_source_folder="s3://b/coco/images/train")
    with pytest.raises(JobFailed, match="points at s3://b/coco, a folder above it"):
        run_import(body, tmp_path / "job")
    assert registered == [] and fake_tlc.made == []


def test_a_released_pages_body_may_ask_for_no_alias(registered: list[dict[str, Any]], tmp_path: Path) -> None:
    run_import(_folder(class_folders(tmp_path / "fire"), alias_enabled="false"), tmp_path / "job")
    assert registered == []


def test_the_echo_names_the_picked_folder_only_when_the_host_rewrote_it(tmp_path: Path) -> None:
    picked = str(tmp_path / "picked")

    def root(**fields: Any) -> str | None:
        return _picked_root(ImportRequest.model_validate({"format": "folder", **fields}))

    assert root(folder_path=picked, submitted_sources={"folder_path": picked}) is None
    assert root(folder_path=picked) is None  # no echo
    assert root(folder_path="/node/stage/x", submitted_sources={"folder_path": picked}) == picked


def test_a_csv_imports_alias_is_registered_before_its_table_is_written(
    fake_tlc: FakeTlc,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(aliases, "register_source_alias", lambda *a, **kw: {"error": "Alias registration failed"})
    upload = {"bytes": b"image\n/data/images/a.jpg\n", "filename": "images.csv"}
    monkeypatch.setitem(csv_wizard._parsed_csv_files, "session-a", upload)
    body = {
        "format": "csv",
        "session_id": "session-a",
        "selected_columns": [{"name": "image", "index": 0, "type": "image_url"}],
        "project_name": "Images",
        "dataset_name": "images",
    }
    with pytest.raises(JobFailed, match=r"Alias registration failed.*before creating a table"):
        run_import(body, tmp_path / "job")
    assert fake_tlc.writers == []


def test_an_uploaded_file_is_handed_to_its_job_and_only_by_the_worker_that_holds_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import threading

    from tlc_plugin_sdk import JobContext

    def ctx(params: dict[str, Any]) -> JobContext:
        return JobContext("job-1", params, tmp_path, sink=lambda _e: None, cancel_event=threading.Event())

    upload = {"bytes": b"image,label\na.jpg,cat", "filename": "data.csv"}
    monkeypatch.setitem(csv_wizard._parsed_csv_files, "session-a", upload)
    held = ctx({"format": "csv", "session_id": "session-a", "_csv_upload": {"bytes": b"spoof"}})
    ImportPlugin().prepare_job(held)
    assert held.params["_csv_upload"] == upload
    assert "session-a" not in csv_wizard._parsed_csv_files
    other = ctx({"format": "csv", "session_id": "unknown", "_csv_upload": upload})
    ImportPlugin().prepare_job(other)
    assert "_csv_upload" not in other.params
