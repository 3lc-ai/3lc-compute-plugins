# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Export: its request, what the check finds, what each format writes and where, and its page."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import threading
import tomllib
import types
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
exporter = pytest.importorskip("tlc_plugin_exporter")
openpyxl = pytest.importorskip("openpyxl")

from tlc_plugin_sdk import JobContext  # noqa: E402
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems  # noqa: E402
from tlc_plugin_sdk.lint import lint_plugin  # noqa: E402
from tlc_plugin_sdk.page_harness import open_page  # noqa: E402
from tlc_plugin_sdk.request import RequestProblems, validate_request  # noqa: E402

from tlc_plugin_exporter import export  # noqa: E402
from tlc_plugin_exporter.export import TRY_AGAIN, plan_export, suggested_name  # noqa: E402
from tlc_plugin_exporter.request import FORMATS, ExportRequest  # noqa: E402

PLUGIN_DIR = Path(exporter.__file__).parent
PAGE = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
URL = "s3://b/projects/proj/datasets/ds/tables/train"
OTHER = "s3://b/projects/proj/datasets/ds/tables/val"
WRITTEN: dict[str, bytes] = {}


class _Url:
    """``tlc.Url`` as the export uses it: alias expansion, and a write to a bucket."""

    def __init__(self, url: str) -> None:
        self.url = str(url)

    def expand_aliases(self, allow_unexpanded: bool = False) -> _Url:
        return _Url(self.url.replace("<DATA>", "/data"))

    def to_str(self) -> str:
        return self.url

    @property
    def extension(self) -> str:
        return PurePosixPath(self.url).suffix

    def write_bytes(self, data: bytes) -> None:
        WRITTEN[self.url] = data


def _schema(kind: str) -> Any:
    """A column schema the export's classifier reads as ``kind``."""
    values = {"values": {"bb_list": {}}} if kind == "bbox" else {}
    value = types.SimpleNamespace(type={"number": "int32"}.get(kind, ""), string_role={"image": "image"}.get(kind, ""))
    return types.SimpleNamespace(to_json=lambda: json.dumps(values), value=value)


class _Table:
    """A table of ``rows`` (dicts), with what the export reads of a ``tlc.Table``; records what it was asked to export.

    ``exportable`` is what tlc's YOLO and COCO exporters say of it: whether they can, or what they raise; ``symlinks``
    what tlc's YOLO export raises when asked whether it can link to the table's images, ``None`` when it can.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        weights: str | None = None,
        url_columns: tuple[str, ...] = (),
        kinds: dict[str, str] | None = None,
        exportable: bool | Exception = True,
    ) -> None:
        self.table_rows = rows
        self.columns = list(rows[0]) if rows else []
        self.rows_schema = types.SimpleNamespace(
            values={column: _schema((kinds or {})[column]) if kinds else None for column in self.columns}
        )
        self.weights_column_name = weights
        self._url_columns = list(url_columns)
        self.project_name, self.dataset_name, self.name = "proj", "ds", "train"
        self.exportable = exportable
        self.symlinks: Exception | None = None
        self.exports: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.table_rows)

    def export(self, output_url: str, format: str, **kwargs: Any) -> None:  # noqa: A002
        self.exports.append({"output_url": output_url, "format": format, **kwargs})
        if "://" in output_url:
            _Url(output_url + ("/dataset.yaml" if format == "yolo" else "")).write_bytes(b"written by tlc")
            return
        out = Path(output_url)
        if format == "coco":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text('{"images": []}')
        else:
            labels = out / "labels" / kwargs.get("split", "train")
            labels.mkdir(parents=True, exist_ok=True)
            (labels / "a.txt").write_text("0 0.5 0.5 1 1\n")
            (out / "dataset.yaml").write_text("names: {}\n")


class _Exporter:
    """tlc's YOLO or COCO exporter, as the check asks it."""

    @staticmethod
    def can_export(table: _Table, output_url: Any) -> bool:
        if isinstance(table.exportable, Exception):
            raise table.exportable
        return table.exportable

    @staticmethod
    def _validate_symlink_requirements(output_url: Any, table: _Table, image_column: str) -> None:
        assert image_column == "image", "the column tlc's YOLO export reads the images from"
        if table.symlinks is not None:
            raise table.symlinks


ROWS = [
    {"image": "<DATA>/a.jpg", "label": 1, "boxes": [1, 2], "weight": 1.0},
    {"image": "<DATA>/b.jpg", "label": 2, "boxes": [], "weight": 0.2},
    {"image": "/elsewhere/c.jpg", "label": None, "boxes": [3], "weight": 0.5},
]
KINDS = {"image": "image", "label": "number", "boxes": "bbox", "weight": "number", "embedding": "embedding"}


def _fake_tlc(monkeypatch: pytest.MonkeyPatch, *tables: _Table) -> None:
    """A stand-in ``tlc`` whose tables are ``tables``: the first at ``URL``, a second at ``OTHER``."""
    by_url = dict(zip([URL, OTHER], tables, strict=False))

    def from_url(url: str) -> _Table:
        if url not in by_url:
            msg = f"No table at {url}"
            raise FileNotFoundError(msg)
        return by_url[url]

    exporters = types.SimpleNamespace(
        ExporterRegistry=types.SimpleNamespace(get_exporter_for_format=lambda name: _Exporter())
    )
    constants = types.SimpleNamespace(IMAGE="image")
    fake = types.SimpleNamespace(
        Table=types.SimpleNamespace(from_url=from_url), Url=_Url, export=exporters, constants=constants
    )
    monkeypatch.setitem(sys.modules, "tlc", fake)
    monkeypatch.setitem(sys.modules, "tlc.constants", constants)
    monkeypatch.setitem(sys.modules, "tlc.export", exporters)
    monkeypatch.setitem(sys.modules, "tlc.export.exporters.yolo", types.SimpleNamespace(YoloExporter=_Exporter))
    WRITTEN.clear()


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> _Table:
    """The table every export reads, through a stand-in ``tlc``."""
    made = _Table([dict(row) for row in ROWS], weights="weight", url_columns=("image",))
    _fake_tlc(monkeypatch, made)
    return made


def _request(**fields: Any) -> ExportRequest:
    return ExportRequest.model_validate({"table_url": URL, **fields})


def _run(body: dict[str, Any]) -> list[dict[str, Any]]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        return harness.run_job(body)


def _outputs(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {e["name"]: e["value"] for e in events if e["event"] == "output"}


def _summaries(events: list[dict[str, Any]]) -> list[str]:
    return [e["value"]["message"] for e in events if e["event"] == "output" and e["name"] == "summary"]


def _export(body: dict[str, Any]) -> dict[str, Any]:
    """Run one export of the table to completion, and return what it reported."""
    events = _run({"table_url": URL, **body})
    assert events[-1]["event"] == "done", events[-1]
    return _outputs(events)


# ── The request ──────────────────────────────────────────────────────────────────────────────────────────


def test_a_request_has_the_pages_defaults() -> None:
    request = _request(format="csv")
    assert (request.output_path, request.columns, request.separator, request.weight_threshold) == ("", [], ",", 0.0)
    request = _request(format="yolo")
    assert (request.split, request.image_strategy) == ("train", "copy")


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    body = {"table_url": URL, "format": "csv", "project_name": "P", "title": "x", "run_target": {"target": "local"}}
    assert validate_request(ExportRequest, {**body, "_identity": {}}) == _request(format="csv")
    with pytest.raises(RequestProblems, match="formats"):
        validate_request(ExportRequest, {"table_url": URL, "format": "csv", "formats": []})


def test_the_body_a_released_page_sent_is_taken() -> None:
    body = {
        "format": "csv",
        "table_url": URL,
        "output_path": "/exports/x.csv",
        "project_name": "proj",
        "weight_threshold": "0.5",
        "separator": "tab",
        "columns": ["label", "image"],
    }
    request = validate_request(ExportRequest, body)
    assert isinstance(request, ExportRequest)
    assert (request.weight_threshold, request.separator, request.columns) == (0.5, "tab", ["label", "image"])


def test_the_pages_values_are_taken_as_it_types_them() -> None:
    assert _request(format="csv", columns="label\nimage\n").columns == ["label", "image"]
    assert _request(format="csv", weight_threshold="0.0").weight_threshold == 0.0


@pytest.mark.parametrize(
    ("fields", "field", "message"),
    [
        ({"output_path": "relative/out"}, "output_path", "Give an absolute path or a bucket URL, not 'relative/out'"),
        ({"weight_threshold": -1}, "weight_threshold", None),
        ({"format": "parquet"}, "format", None),
    ],
)
def test_a_value_the_export_cant_take_is_refused_by_name(
    fields: dict[str, Any], field: str, message: str | None
) -> None:
    with pytest.raises(RequestProblems) as caught:
        validate_request(ExportRequest, {"table_url": URL, "format": "csv", **fields})
    (problem,) = caught.value.problems
    assert problem["field"] == field
    if message:
        assert problem["message"] == message


def test_a_field_another_format_uses_is_ignored() -> None:
    assert _request(format="csv", split="bogus", image_strategy="x") == _request(format="csv")
    assert _request(format="yolo", columns="nope", separator="|") == _request(format="yolo")
    assert _request(format="xlsx", separator="|", columns=["a"]).columns == ["a"]


def test_the_title_names_the_table_and_the_format() -> None:
    assert _request(format="xlsx").title() == "ds/train · Excel"
    assert _request(format="yolo").title() == "ds/train · YOLO"


# ── The plan: what the check finds and refuses ───────────────────────────────────────────────────────────


def _plan(**fields: Any) -> export.Plan:
    return plan_export(_request(**fields))


def _problem(**fields: Any) -> tuple[dict[str, str], dict[str, Any]]:
    with pytest.raises(RequestProblems) as caught:
        _plan(**fields)
    (problem,) = caught.value.problems
    return problem, caught.value.page


@pytest.mark.parametrize(
    ("project", "dataset", "name", "format_name", "expected"),
    [
        ("proj", "ds", "train", "csv", "proj-ds-train.csv"),
        ("proj", "ds", "train", "xlsx", "proj-ds-train.xlsx"),
        ("proj", "ds", "train", "coco", "proj-ds-train.json"),
        ("proj", "ds", "train", "yolo", "proj-yolo"),  # one folder per project, for its train and val tables
        ("My Project", "ds", "train", "yolo", "My_Project-yolo"),
        ("v1.5", "ds", "train", "yolo", "v1_5-yolo"),  # a folder named with a dot is a file to tlc
        ("", "v1.5", "train", "yolo", "v1_5-train-yolo"),
        ("", "ds", "initial", "yolo", "ds-yolo"),
        ("", "", "", "csv", "export.csv"),
    ],
)
def test_the_suggested_name(project: str, dataset: str, name: str, format_name: str, expected: str) -> None:
    assert suggested_name(project, dataset, name, format_name) == expected


def test_the_check_says_what_a_csv_export_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = [dict(row, embedding=[0.1]) for row in ROWS]
    _fake_tlc(monkeypatch, _Table(rows, kinds=KINDS))
    checked = _plan(format="csv", output_path=str(tmp_path)).checked()
    assert checked.facts == {"rows": 3, "writes": str(tmp_path / "export.csv")}
    assert checked.page == {
        "table columns": [{"name": name, "kind": kind, "ticked": kind != "embedding"} for name, kind in KINDS.items()],
        "suggested name": "proj-ds-train.csv",
    }, "what only the page draws stays off an approval's card; every column but the embeddings starts ticked"
    assert _plan(format="xlsx", output_path=str(tmp_path / "x.xlsx")).facts()["writes"] == str(tmp_path / "x.xlsx")


def test_the_check_answers_before_the_output_is_chosen_and_a_start_asks_for_it(table: _Table) -> None:
    """The check opens the table while the output is still empty, so the chooser can suggest a name; only a start
    needs the output."""
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        heard = harness.post("/check", json_body={"table_url": URL, "format": "csv"}).json()
    choose = "Choose a folder or a file to write the export to"
    assert (heard["ok"], heard["problems"], heard["facts"]) == (
        False,
        [{"field": "output_path", "message": choose}],
        {"rows": 3},
    )
    assert heard["page"]["suggested name"] == "proj-ds-train.csv"
    assert _run({"table_url": URL, "format": "csv"})[-1] == {
        "event": "error",
        "message": f"output_path: {choose}",
        "job_id": "job-1",
    }
    assert table.exports == []


@pytest.mark.parametrize(
    ("format_name", "output", "writes", "uploaded"),
    [
        ("csv", "s3://b/exports/", "s3://b/exports/export.csv", True),
        ("csv", "s3://b/exports/fire.csv", "s3://b/exports/fire.csv", True),
        ("xlsx", "s3://my.bucket", "s3://my.bucket/export.xlsx", True),
        ("coco", "s3://my.bucket", "s3://my.bucket/annotations.json", False),  # tlc writes it there
        ("yolo", "s3://b/exports/proj-yolo", "s3://b/exports/proj-yolo", False),
    ],
)
def test_the_check_says_what_an_export_to_a_bucket_writes(
    table: _Table, format_name: str, output: str, writes: str, uploaded: bool
) -> None:
    facts = _plan(format=format_name, output_path=output).facts()
    assert (facts["writes"], facts.get("uploaded after writing", False)) == (writes, uploaded)


def test_the_check_of_an_annotation_export_lists_no_columns(table: _Table, tmp_path: Path) -> None:
    checked = _plan(format="yolo", output_path=str(tmp_path / "proj-yolo")).checked()
    assert checked.facts == {
        "rows": 3,
        "writes": str(tmp_path / "proj-yolo"),
        "folders": ["images/train", "labels/train"],
    }
    assert checked.page == {"suggested name": "proj-yolo"}
    facts = _plan(format="yolo", output_path=str(tmp_path), split="val", image_strategy="ignore").facts()
    assert facts["folders"] == ["labels/val"], "no images, when they are ignored"


def test_a_table_that_cant_be_opened_is_refused(table: _Table) -> None:
    with pytest.raises(RequestProblems) as caught:
        plan_export(ExportRequest(table_url=URL + "-gone", format="csv"))
    assert caught.value.problems == [
        {"field": "table_url", "message": "The table can't be opened: choose a table that exists"}
    ]


@pytest.mark.parametrize(
    ("fields", "field", "message"),
    [
        (
            {"format": "yolo", "output_path": "/exports/x.csv"},
            "output_path",
            "A YOLO export writes a folder: choose a folder, not a file",
        ),
        (
            {"format": "yolo", "output_path": "/exports/v1.5-yolo"},
            "output_path",
            "A YOLO export writes to a folder whose name has no dot: choose another folder",
        ),
        (
            {"format": "yolo", "output_path": "s3://my.bucket"},
            "output_path",
            "A YOLO export writes to a folder whose name has no dot: choose another folder",
        ),
        (
            {"format": "yolo", "output_path": "s3://b/proj-yolo", "image_strategy": "symlink"},
            "image_strategy",
            "Symlinks are made on the machine the export runs on, not in a bucket: choose copy or ignore",
        ),
        (
            {"format": "csv", "output_path": "/exports", "columns": ["label", "nope"]},
            "columns",
            "The table has no column nope; its columns are image, label, boxes, weight",
        ),
    ],
)
def test_a_refusal_says_what_to_do_and_keeps_what_it_found(
    table: _Table, fields: dict[str, Any], field: str, message: str
) -> None:
    problem, drawn = _problem(**fields)
    assert problem == {"field": field, "message": message}
    assert drawn["suggested name"] == suggested_name("proj", "ds", "train", fields["format"])
    assert ("table columns" in drawn) == (fields["format"] == "csv"), "the page draws its column list"


@pytest.mark.parametrize(
    ("exportable", "message"),
    [
        (False, "The table has no boxes, segmentation or keypoints to export as COCO: choose CSV or Excel"),
        (
            ValueError("Multiple annotation columns found"),
            "The table has more than one annotation column, and a COCO export writes one: choose CSV or Excel",
        ),
    ],
)
def test_an_annotation_export_of_a_table_tlc_cant_export_so_is_refused(
    table: _Table, exportable: bool | Exception, message: str
) -> None:
    table.exportable = exportable
    problem, _ = _problem(format="coco", output_path="/exports")
    assert problem == {"field": "format", "message": message}
    assert _plan(format="csv", output_path="/exports").target == "/exports/export.csv", "a table export still can"


@pytest.mark.parametrize(
    ("system", "message"),
    [
        ("Windows", "Symlinks can't be made on Windows: choose copy or ignore"),
        (
            "Linux",
            "The table's images are in a bucket, and symlinks link to files on the machine the export runs on: choose "
            "copy or ignore",
        ),
    ],
)
def test_symlinks_tlc_cant_make_are_refused_by_the_check(
    monkeypatch: pytest.MonkeyPatch, table: _Table, system: str, message: str
) -> None:
    fields = {"format": "yolo", "output_path": "/exports/proj-yolo", "image_strategy": "symlink"}
    assert _plan(**fields).target == "/exports/proj-yolo", "symlinks tlc can make"
    table.symlinks = KeyError("image")
    assert _plan(**fields).target == "/exports/proj-yolo", "tlc can't tell: its export will"
    monkeypatch.setattr(export.platform, "system", lambda: system)
    table.symlinks = ValueError("tlc's reason")
    problem, drawn = _problem(**fields)
    assert problem == {"field": "image_strategy", "message": message}
    assert drawn["suggested name"] == "proj-yolo"
    assert _plan(**{**fields, "image_strategy": "copy"}).target == "/exports/proj-yolo", "copies tlc can make"
    events = _run({"table_url": URL, **fields})
    assert events[-1]["message"] == f"image_strategy: {message}", "the job checks the same before it writes"
    assert table.exports == []


def test_an_exporter_that_cant_answer_refuses_nothing(table: _Table) -> None:
    table.exportable = RuntimeError("no schema")
    assert _plan(format="yolo", output_path="/exports/proj-yolo").target == "/exports/proj-yolo"


# ── What an export writes ────────────────────────────────────────────────────────────────────────────────


def test_a_csv_has_the_chosen_columns_in_their_order(table: _Table, tmp_path: Path) -> None:
    _export({"format": "csv", "output_path": str(tmp_path / "x.csv"), "columns": ["label", "image", "boxes"]})
    assert (tmp_path / "x.csv").read_text(encoding="utf-8") == (
        'label,image,boxes\n1,/data/a.jpg,"[1, 2]"\n2,/data/b.jpg,[]\n,/elsewhere/c.jpg,[3]\n'
    )


def test_a_csv_without_columns_has_every_column_and_takes_its_separator(table: _Table, tmp_path: Path) -> None:
    _export({"format": "csv", "output_path": str(tmp_path), "separator": "tab"})
    rows = list(csv.reader(io.StringIO((tmp_path / "export.csv").read_text(encoding="utf-8")), delimiter="\t"))
    assert rows[0] == ["image", "label", "boxes", "weight"]
    assert len(rows) == 4


def test_the_weight_threshold_leaves_out_the_lighter_rows(table: _Table, tmp_path: Path) -> None:
    _export({"format": "csv", "output_path": str(tmp_path / "x.csv"), "columns": ["label"], "weight_threshold": "0.5"})
    assert (tmp_path / "x.csv").read_text(encoding="utf-8") == 'label\n1\n""\n'


def test_an_excel_file_has_the_columns_and_rows_as_the_csv_has(table: _Table, tmp_path: Path) -> None:
    _export({"format": "xlsx", "output_path": str(tmp_path / "out"), "columns": ["image", "boxes"]})
    sheet = openpyxl.load_workbook(tmp_path / "out" / "export.xlsx").active
    assert sheet.title == "Export"
    assert [[cell.value for cell in row] for row in sheet.iter_rows()] == [
        ["image", "boxes"],
        ["/data/a.jpg", "[1, 2]"],
        ["/data/b.jpg", "[]"],
        ["/elsewhere/c.jpg", "[3]"],
    ]


def test_coco_writes_its_annotations_file_through_tlc(table: _Table, tmp_path: Path) -> None:
    _export({"format": "coco", "output_path": str(tmp_path / "coco"), "weight_threshold": 0.3})
    assert table.exports == [
        {"output_url": str(tmp_path / "coco" / "annotations.json"), "format": "coco", "weight_threshold": 0.3}
    ]
    _export({"format": "coco", "output_path": str(tmp_path / "named.json")})
    assert table.exports[-1]["output_url"] == str(tmp_path / "named.json")


def test_yolo_writes_its_dataset_folder_through_tlc_replacing_its_split(table: _Table, tmp_path: Path) -> None:
    _export({"format": "yolo", "output_path": str(tmp_path / "proj-yolo"), "split": "val", "image_strategy": "ignore"})
    assert table.exports == [
        {
            "output_url": str(tmp_path / "proj-yolo"),
            "format": "yolo",
            "split": "val",
            "image_strategy": "ignore",
            "weight_threshold": 0.0,
            "if_exists": "overwrite",
        }
    ]


@pytest.mark.parametrize(
    ("output", "written"),
    [
        ("s3://b/exports/", ["s3://b/exports/export.csv"]),
        ("s3://b/exports/fire.csv", ["s3://b/exports/fire.csv"]),
        ("s3://my.bucket", ["s3://my.bucket/export.csv"]),
    ],
)
def test_a_bucket_export_is_uploaded_where_it_was_asked(table: _Table, output: str, written: list[str]) -> None:
    _export({"format": "csv", "output_path": output, "columns": ["label"]})
    assert list(WRITTEN) == written
    assert WRITTEN[written[0]] == b'label\n1\n2\n""\n'


@pytest.mark.parametrize(("format_name", "output"), [("yolo", "s3://b/proj-yolo"), ("coco", "s3://b/x.json")])
def test_tlc_writes_an_annotation_export_to_a_bucket_itself(table: _Table, format_name: str, output: str) -> None:
    """So a YOLO dataset.yaml names the bucket's folder and keeps the splits there, and COCO's image paths are
    relative to the annotations file where it is."""
    _export({"format": format_name, "output_path": output})
    assert [call["output_url"] for call in table.exports] == [output]


# ── What the job reports ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("body", "path", "exported", "message"),
    [
        (
            {"format": "csv", "output_path": "/OUT/x.csv"},
            "/OUT/x.csv",
            {"format": "csv", "rows": 3},
            "Exported 3 rows and 4 columns.",
        ),
        (
            {"format": "csv", "output_path": "s3://b/exports", "columns": ["label"]},
            "s3://b/exports/export.csv",
            {"format": "csv", "rows": 3},
            "Exported 3 rows and 1 column.",
        ),
        (
            {"format": "coco", "output_path": "/OUT"},
            "/OUT/annotations.json",
            {"format": "coco", "rows": None},
            "Exported the table as COCO.",
        ),
        (
            {"format": "yolo", "output_path": "s3://b/proj-yolo", "split": "val"},
            "s3://b/proj-yolo",
            {"format": "yolo", "rows": None},
            "Exported the table as the YOLO val split.",
        ),
    ],
)
def test_an_export_job_reports_what_it_wrote(
    table: _Table, tmp_path: Path, body: dict[str, Any], path: str, exported: dict[str, Any], message: str
) -> None:
    out = str(tmp_path)
    body = {key: value.replace("/OUT", out) if isinstance(value, str) else value for key, value in body.items()}
    events = _run({"table_url": URL, "project_name": "proj", **body})
    assert events[-1]["event"] == "done", events[-1]
    outputs = _outputs(events)
    assert (outputs["path"], outputs["exported"]) == (path.replace("/OUT", out), exported)
    assert outputs["summary"] == {"message": message.replace("/OUT", out), "details": {"table rows": 3}}
    assert outputs["title"] == f"ds/train · {FORMATS[body['format']].label}"
    assert "project_name" not in outputs["request"]
    assert not [e for e in events if e["event"] == "result"], "an export makes no table to open"


def test_a_request_the_check_refuses_fails_the_job_with_its_sentence(table: _Table) -> None:
    events = _run({"table_url": URL, "format": "yolo", "output_path": "/exports/x.csv"})
    assert events[-1] == {
        "event": "error",
        "message": "output_path: A YOLO export writes a folder: choose a folder, not a file",
        "job_id": "job-1",
    }
    assert table.exports == []


#: What an export whose output can't be written to, or isn't there, says after its sentence.
REFUSED = "access was refused; choose an output the machine the export runs on may write to"
NOT_THERE = "the output's bucket or folder isn't there; choose another output"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OSError("Disk quota exceeded"), "The export could not be written to {target}: " + TRY_AGAIN),
        (
            PermissionError("file write_binary failed: Permission denied"),
            f"The export could not be written to {{target}}: {REFUSED}",
        ),
        (
            FileNotFoundError("file write_binary failed: not found"),
            f"The export could not be written to {{target}}: {NOT_THERE}",
        ),
        (
            ValueError("Category mismatch when adding split 'val'. All splits must have the same category mapping. "),
            "The table could not be exported as COCO to {target}: Category mismatch when adding split 'val'. All "
            "splits must have the same category mapping.",
        ),
    ],
)
def test_an_export_tlc_cant_write_fails_the_job_with_a_sentence(
    monkeypatch: pytest.MonkeyPatch, table: _Table, tmp_path: Path, error: Exception, message: str
) -> None:
    def refuse(**kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(table, "export", refuse)
    target = str(tmp_path / "annotations.json")
    events = _run({"table_url": URL, "format": "coco", "output_path": str(tmp_path)})
    assert events[-1]["message"] == message.format(target=target)
    assert _summaries(events) == [f"The export ended before it finished: {target} may hold part of it."]
    assert not {"path", "exported"} & set(_outputs(events)), "what may hold part of it is in the summary"


@pytest.mark.parametrize(
    ("strategy", "error", "why"),
    [
        ("ignore", PermissionError("denied"), REFUSED),
        ("copy", PermissionError("denied"), REFUSED + ", and check that it may read the table's images"),
        (
            "copy",
            FileNotFoundError("not found"),
            "an image of the table, or the output's bucket or folder, isn't there; check the table's images, or "
            "choose another output",
        ),
    ],
)
def test_a_yolo_export_that_copies_the_images_names_them_when_a_place_refuses_it(
    monkeypatch: pytest.MonkeyPatch, table: _Table, tmp_path: Path, strategy: str, error: Exception, why: str
) -> None:
    def refuse(**kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(table, "export", refuse)
    target = str(tmp_path / "proj-yolo")
    events = _run({"table_url": URL, "format": "yolo", "output_path": target, "image_strategy": strategy})
    assert events[-1]["message"] == f"The export could not be written to {target}: {why}"


def test_a_csv_that_cant_be_written_fails_the_job_with_a_sentence(table: _Table, tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    target = str(tmp_path / "file" / "x.csv")
    events = _run({"table_url": URL, "format": "csv", "output_path": target})
    assert events[-1]["message"] == f"The export could not be written to {target}: {TRY_AGAIN}"


def test_a_csv_for_a_folder_that_cant_be_written_to_says_so(table: _Table, tmp_path: Path) -> None:
    folder = tmp_path / "read-only"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("this user writes to read-only folders")
        events = _run({"table_url": URL, "format": "csv", "output_path": str(folder)})
    finally:
        folder.chmod(0o755)
    assert events[-1]["message"] == f"The export could not be written to {folder / 'export.csv'}: {REFUSED}"


@pytest.mark.parametrize(
    ("error", "why"),
    [
        (OSError("Connection reset"), TRY_AGAIN),
        (PermissionError("AccessDenied"), REFUSED),
        (FileNotFoundError("NoSuchBucket"), NOT_THERE),
    ],
)
def test_an_upload_that_fails_fails_the_job_with_a_sentence(
    monkeypatch: pytest.MonkeyPatch, table: _Table, error: Exception, why: str
) -> None:
    def refuse(self: _Url, data: bytes) -> None:
        raise error

    monkeypatch.setattr(_Url, "write_bytes", refuse)
    events = _run({"table_url": URL, "format": "csv", "output_path": "s3://b/exports/"})
    assert events[-1]["message"] == f"The export could not be uploaded to s3://b/exports/export.csv: {why}"
    assert _summaries(events) == [], "the bucket holds nothing of it"


def test_an_excel_cell_drops_what_excel_cant_hold(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_tlc(monkeypatch, _Table([{"note": "bell\x07 and tab\t", "long": "x" * 40000}]))
    _export({"format": "xlsx", "output_path": str(tmp_path / "x.xlsx")})
    (_, row) = openpyxl.load_workbook(tmp_path / "x.xlsx").active.iter_rows(values_only=True)
    assert row == ("bell and tab\t", "x" * 32767)


def _stopped(tmp_path: Path, table: _Table, request: ExportRequest, stop: str) -> list[dict[str, Any]]:
    """Run ``request`` with a Stop that comes ``stop``: "before" it starts, "exporting" while tlc writes, "writing"
    while the rows of a CSV are written, "uploading" while its file is uploaded."""
    cancel = threading.Event()
    if stop == "before":
        cancel.set()
    write, expand, upload = table.export, _Url.expand_aliases, _Url.write_bytes

    def then_stop(when: str, do: Any) -> Any:
        def done(*args: Any, **kwargs: Any) -> Any:
            if stop == when:
                cancel.set()
            return do(*args, **kwargs)

        return done

    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", {}, tmp_path, sink=events.append, cancel_event=cancel)
    ctx.request = request
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(table, "export", then_stop("exporting", write))
        patch.setattr(_Url, "expand_aliases", then_stop("writing", expand))
        patch.setattr(_Url, "write_bytes", then_stop("uploading", upload))
        exporter.ExportPlugin().run_job(ctx)
    return events


def test_an_export_stopped_before_it_starts_writes_and_says_nothing(table: _Table, tmp_path: Path) -> None:
    events = _stopped(tmp_path, table, _request(format="coco", output_path=str(tmp_path)), "before")
    assert table.exports == []
    assert not any(e["event"] in {"result", "output"} for e in events)


def test_an_export_stopped_while_it_writes_is_too_late(table: _Table, tmp_path: Path) -> None:
    events = _stopped(tmp_path, table, _request(format="coco", output_path=str(tmp_path)), "exporting")
    target = str(tmp_path / "annotations.json")
    assert _summaries(events) == [
        f"The export ended before it finished: {target} may hold part of it.",
        "The export finished before it could be stopped. Exported the table as COCO.",
    ], "a job killed while it writes says what it may have left"
    assert _outputs(events)["path"] == target


def test_a_csv_for_a_bucket_stopped_while_it_is_written_uploads_and_says_nothing(table: _Table, tmp_path: Path) -> None:
    events = _stopped(tmp_path, table, _request(format="csv", output_path="s3://b/exports/"), "writing")
    assert WRITTEN == {}
    assert not any(e["event"] in {"result", "output"} for e in events)


def test_a_csv_for_a_bucket_stopped_while_it_is_uploaded_is_too_late(table: _Table, tmp_path: Path) -> None:
    events = _stopped(tmp_path, table, _request(format="csv", output_path="s3://b/exports/"), "uploading")
    assert list(WRITTEN) == ["s3://b/exports/export.csv"]
    assert _summaries(events) == ["The export finished before it could be stopped. Exported 3 rows and 4 columns."]


# ── The tool and the page ────────────────────────────────────────────────────────────────────────────────


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_passes_the_plugin_lint() -> None:
    assert lint_plugin(PLUGIN_DIR) == []


def test_the_page_lists_its_jobs_under_the_form() -> None:
    assert PAGE.index("data-start") < PAGE.index('<tlc-job-list heading="Export jobs">')


def test_the_output_path_says_what_each_format_writes() -> None:
    description = ExportRequest.model_fields["output_path"].description or ""
    for spec in FORMATS.values():
        assert spec.extension in description and spec.file in description


def test_the_data_the_manifest_declares_is_the_requests() -> None:
    runtime = tomllib.loads((PLUGIN_DIR / "plugin.toml").read_text(encoding="utf-8"))["runtime"]
    assert (runtime["data_inputs"], runtime["data_outputs"]) == (["table_url"], ["output_path"])
    assert {"table_url", "output_path"} <= set(ExportRequest.model_fields)


def test_each_format_card_and_help_line_is_its_format() -> None:
    cards = dict(re.findall(r'name="format" value="(\w+)" data-extension="([^"]*)"', PAGE))
    assert cards == {name: spec.extension for name, spec in FORMATS.items()}
    for name, spec in FORMATS.items():
        if spec.file:
            assert f'data-modes="{name}">A file, or a folder to write {spec.file} in,' in PAGE


# What the page shows: the column list's ticks and count, the line under the output, the reason Export waits.
SHOWN = """() => ({
  ticked: [...document.querySelectorAll('.tlc-check-list-item input')].filter(tick => tick.checked)
    .map(tick => tick.value),
  listed: [...document.querySelectorAll('.tlc-check-list-item input')].map(tick => tick.value),
  count: document.querySelector('.tlc-check-list-count').textContent,
  note: document.querySelector('.tlc-check-list-note').hidden ? ''
    : document.querySelector('.tlc-check-list-note').textContent,
  writes: document.getElementById('exporter-writes').textContent,
  output: document.getElementById('exporter-output-path').value,
  why: document.querySelector('[data-start]').title,
  shown: [...new Set([...document.querySelectorAll('[name]')].filter(el => el.offsetParent)
    .map(el => el.getAttribute('name')))],
  buttons: [...document.querySelectorAll('.tlc-check-list-actions button')].map(button => button.title),
})"""
LISTED = "n => document.querySelectorAll('.tlc-check-list-item').length === n"
# The column list's buttons, and one column's tick.
SELECT_ALL = '.tlc-check-list-actions button:text-is("Select all")'
DESELECT_ALL = '.tlc-check-list-actions button:text-is("Deselect all")'


def _tick(name: str) -> str:
    return f'.tlc-check-list-item input[value="{name}"]'


READY = "() => !document.querySelector('[data-start]').disabled"
WRITES = "() => document.getElementById('exporter-writes').textContent"
WAITS_FOR = "why => document.querySelector('[data-start]').title === why"
# The reason under Export, as far as a person sees it: '' when it is not in view.
WHY = (
    "() => { const why = document.querySelector('[data-start-why]'); return why.offsetParent ? why.textContent : ''; }"
)
# What was drawn from the check, its height and the room it keeps (its inline min-height), and the top of the start
# button below it: the writes line, or the column list.
ROOM = """selector => ({
  height: document.querySelector(selector).offsetHeight,
  kept: document.querySelector(selector).style.minHeight,
  below: document.querySelector('[data-start]').getBoundingClientRect().top,
})"""


def _tables(monkeypatch: pytest.MonkeyPatch) -> tuple[_Table, _Table]:
    """Two tables of the same project: one with an embedding column, one with columns of its own, the last named
    as a number is."""
    first = _Table([dict(row, embedding=[0.1]) for row in ROWS], weights="weight", kinds=KINDS)
    second = _Table(
        [{"image": "<DATA>/v.jpg", "score": 3, "2023": 1}],
        kinds={"image": "image", "score": "number", "2023": "number"},
    )
    _fake_tlc(monkeypatch, first, second)
    return first, second


def test_the_page_lists_the_columns_and_starts_an_export(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.wait_for_function(WAITS_FOR, arg="Choose a table to enable Export.")
        assert page.frame.evaluate(SHOWN)["shown"] == ["table_url", "format"], "the rest once one is chosen"
        page.set("#exporter-table-url", URL)
        page.frame.wait_for_function(WAITS_FOR, arg="Choose an export format to enable Export.")
        assert page.frame.evaluate(WHY) == "Choose an export format to enable Export.", "beside Export, in view"
        page.frame.check('[name="format"][value="csv"]')
        page.frame.wait_for_function(LISTED, arg=5)
        shown = page.frame.evaluate(SHOWN)
        assert shown["ticked"] == ["image", "label", "boxes", "weight"], "every column but the embeddings"
        assert shown["count"] == "4 / 5 columns selected"
        assert shown["shown"] == ["table_url", "format", "output_path", "separator", "weight_threshold"]
        page.frame.wait_for_function(WAITS_FOR, arg="Fill in Output Path to enable Export.")
        assert shown["buttons"] == ["", ""]

        page.set("#exporter-output-path", "s3://b/exports/")
        page.frame.wait_for_function(WRITES)
        assert page.frame.evaluate(WRITES) == (
            "Writes s3://b/exports/export.csv, written there when the export finishes."
        )
        page.frame.uncheck(_tick("image"))
        page.set("#exporter-separator", ";")
        page.frame.wait_for_function("() => document.querySelector('.tlc-check-list-count').textContent[0] === '3'")
        page.frame.wait_for_function(READY)
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        (started,) = page.started()
        assert {key: started[key] for key in ("table_url", "format", "output_path", "columns", "separator")} == {
            "table_url": URL,
            "format": "csv",
            "output_path": "s3://b/exports/",
            "columns": "label\nboxes\nweight",
            "separator": ";",
        }
        assert validate_request(ExportRequest, started) == _request(
            format="csv", output_path="s3://b/exports/", columns=["label", "boxes", "weight"], separator=";"
        ), "the run body is the model's, another format's fields left out"
        assert page.errors == []


def test_a_csv_export_waits_for_a_ticked_column(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#exporter-table-url", URL)
        page.set("#exporter-output-path", "/exports")
        page.frame.check('[name="format"][value="xlsx"]')
        page.frame.wait_for_function(READY)
        assert page.frame.evaluate(SHOWN)["buttons"] == ["", ""]
        page.frame.click(DESELECT_ALL)
        page.frame.wait_for_function(WAITS_FOR, arg="Tick at least one column to enable Export.")
        shown = page.frame.evaluate(SHOWN)
        assert (shown["ticked"], shown["count"]) == ([], "0 / 5 columns selected")
        assert shown["buttons"] == ["", "Nothing to deselect: no column is ticked."]
        page.frame.click(SELECT_ALL)
        page.frame.wait_for_function(READY)
        shown = page.frame.evaluate(SHOWN)
        assert shown["ticked"] == ["image", "label", "boxes", "weight", "embedding"]
        assert shown["buttons"] == ["Nothing to select: every column is already ticked.", ""]
        assert page.errors == []


def test_a_csv_export_never_starts_without_its_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """From YOLO, which lists no columns, to CSV: Export waits for the list, then starts with its ticks."""
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#exporter-table-url", URL)
        page.frame.check('[name="format"][value="yolo"]')
        page.set("#exporter-output-path", "/exports/proj-yolo/")
        page.frame.wait_for_function(WRITES)
        assert page.frame.evaluate(WRITES) == (
            "Writes /exports/proj-yolo/dataset.yaml, with images/train and labels/train."
        )
        page.set("#exporter-image-strategy", "ignore")
        page.frame.wait_for_function(WRITES + " === 'Writes /exports/proj-yolo/dataset.yaml, with labels/train.'")
        assert page.frame.evaluate(SHOWN)["shown"] == [
            "table_url",
            "format",
            "output_path",
            "split",
            "image_strategy",
            "weight_threshold",
        ]
        page.frame.check('[name="format"][value="csv"]')
        assert page.start_button()[0], "Export waits while the columns are listed"
        assert page.frame.evaluate(SHOWN)["note"] == "Loading columns…"
        page.frame.wait_for_function(READY)
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        assert page.started()[0]["columns"] == "image\nlabel\nboxes\nweight"
        assert page.errors == []


def test_another_table_starts_its_ticks_over(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#exporter-table-url", URL)
        page.set("#exporter-output-path", "/exports/x.csv")
        page.frame.check('[name="format"][value="csv"]')
        page.frame.wait_for_function(LISTED, arg=5)
        page.frame.click(DESELECT_ALL)
        page.frame.check(_tick("label"))
        page.frame.wait_for_function(READY)
        page.set("#exporter-table-url", OTHER)
        page.set("#exporter-table-url", URL)
        page.frame.wait_for_function(LISTED, arg=5)
        page.frame.wait_for_function(READY)
        assert page.frame.evaluate(SHOWN)["ticked"] == ["image", "label", "boxes", "weight"], "chosen again: anew"
        page.frame.click(DESELECT_ALL)
        page.set("#exporter-table-url", OTHER)
        page.frame.wait_for_function(LISTED, arg=3)
        page.frame.wait_for_function(READY)
        shown = page.frame.evaluate(SHOWN)
        assert shown["listed"] == shown["ticked"] == ["image", "score", "2023"], "in the table's order"
        page.set("#exporter-table-url", URL)
        page.frame.wait_for_function(LISTED, arg=5)
        assert page.frame.evaluate(SHOWN)["ticked"] == ["image", "label", "boxes", "weight"]
        assert page.errors == []


def test_a_format_switch_renames_the_output_and_a_refusal_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    first, _ = _tables(monkeypatch)
    first.exportable = False
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#exporter-table-url", URL)
        page.frame.check('[name="format"][value="csv"]')
        page.set("#exporter-output-path", "/exports/proj-ds-train.csv")
        page.frame.wait_for_function(READY)
        page.frame.check('[name="format"][value="xlsx"]')
        assert page.frame.evaluate(SHOWN)["output"] == "/exports/proj-ds-train.xlsx"
        page.frame.wait_for_function(WRITES + " === 'Writes /exports/proj-ds-train.xlsx.'")
        page.frame.check('[name="format"][value="coco"]')
        refused = (
            "Export Format: The table has no boxes, segmentation or keypoints to export as COCO: choose CSV or Excel"
        )
        page.frame.wait_for_function(WAITS_FOR, arg=refused)
        assert page.start_button() == (True, refused, refused)
        assert page.frame.evaluate(WRITES) == "", "nothing is written by an export that can't start"
        assert page.errors == []


def test_a_kept_page_comes_back_with_its_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    state = {
        "table_url": URL,
        "format": "csv",
        "output_path": "/exports",
        "columns": "label\nweight",
        "exporter-columns-for": json.dumps([URL]),
    }
    with (
        PluginHarness.from_manifest(PLUGIN_DIR) as harness,
        open_page(harness, capabilities=["keep"], state=state) as page,
    ):
        page.frame.wait_for_function(LISTED, arg=5)
        page.frame.wait_for_function(READY)
        assert page.frame.evaluate(SHOWN)["ticked"] == ["label", "weight"]
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        assert page.started()[0]["columns"] == "label\nweight", "the ticks kept, not the defaults"
        assert page.errors == []


def test_a_page_opened_for_a_table_lists_its_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    _tables(monkeypatch)
    context = {"resourceType": "table", "resourceUrls": [OTHER]}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness, context=context) as page:
        page.frame.check('[name="format"][value="csv"]')
        page.frame.wait_for_function(LISTED, arg=3)
        assert page.frame.evaluate(SHOWN)["ticked"] == ["image", "score", "2023"]
        assert page.errors == []


# The output chooser's name box, while it is open.
NAME_BOX = "() => document.querySelector('.tlc-ds-browse-panel.open [data-ds-name]')?.value"


def test_the_chooser_suggests_a_name_for_the_table_and_the_format(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A click on a format's card closes the chooser; opened again, its name box starts with that format's name."""
    monkeypatch.setenv("TLC_DATA_SOURCE_ROOTS", str(tmp_path))
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.frame.evaluate(
            "root => { window.PLUGIN_API.getRunTarget = () => ({target: 'local', ready: true, label: 'Host',"
            " browse_roots: [root]}); }",
            str(tmp_path),
        )
        page.set("#exporter-table-url", URL)
        for format_name, name in [("csv", "proj-ds-train.csv"), ("xlsx", "proj-ds-train.xlsx"), ("yolo", "proj-yolo")]:
            page.frame.check(f'[name="format"][value="{format_name}"]')
            page.frame.wait_for_function("() => !PLUGIN_API.state.checking()")
            page.frame.click("#exporter-output-path-ds-browse-btn")
            page.frame.wait_for_function(NAME_BOX + f" === '{name}'")
        assert page.errors == []


def test_the_page_holds_still_while_the_check_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """The column list keeps the height of the list before while another table's columns are listed, and the line
    of what is written keeps its room while the output is edited."""
    _tables(monkeypatch)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as page:
        page.set("#exporter-table-url", URL)
        page.frame.check('[name="format"][value="csv"]')
        page.set("#exporter-output-path", "/exports/x.csv")
        page.frame.wait_for_function(LISTED, arg=5)
        page.frame.wait_for_function(WRITES)
        listed, line = page.frame.evaluate(ROOM, ".tlc-check-list"), page.frame.evaluate(ROOM, "#exporter-writes")
        page.set("#exporter-table-url", OTHER)
        waiting = page.frame.evaluate(ROOM, ".tlc-check-list")
        assert page.frame.evaluate(SHOWN)["note"] == "Loading columns…"
        assert (waiting["height"], waiting["below"]) == (listed["height"], listed["below"])
        page.frame.wait_for_function(LISTED, arg=3)
        page.frame.wait_for_function("() => !PLUGIN_API.state.checking()")
        assert page.frame.evaluate(ROOM, ".tlc-check-list")["kept"] == "", "the list's own height, once listed"

        page.set("#exporter-output-path", "/exports/y.csv")
        assert page.frame.evaluate(WRITES) == ""
        assert page.frame.evaluate(ROOM, "#exporter-writes")["height"] == line["height"]
        page.frame.wait_for_function(WRITES + " === 'Writes /exports/y.csv.'")
        assert page.errors == []
