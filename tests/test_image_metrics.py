# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Image Metrics: one request model for its page, its job and its MCP tool; the check says what a job measures."""

from __future__ import annotations

import itertools
import math
import sys
import threading
import tomllib
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
image_metrics = pytest.importorskip("tlc_plugin_image_metrics")
Image = pytest.importorskip("PIL.Image")

from tlc_plugin_sdk import JobContext  # noqa: E402
from tlc_plugin_sdk.harness import PluginHarness  # noqa: E402
from tlc_plugin_sdk.request import RequestProblems, validate_request  # noqa: E402
from tlc_plugin_sdk.shared import config_store as sdk_config_store  # noqa: E402
from tlc_plugin_sdk.shared import images as sdk_images  # noqa: E402
from tlc_plugin_sdk.shared import modality as sdk_modality  # noqa: E402

from tlc_plugin_image_metrics import measure  # noqa: E402
from tlc_plugin_image_metrics.metrics import RECOMMENDED  # noqa: E402
from tlc_plugin_image_metrics.request import ImageMetricsRequest  # noqa: E402

PLUGIN_DIR = Path(image_metrics.__file__).parent
TABLES = "s3://b/projects/p/datasets/d/tables/"
PHOTOS, SCANS, SCORES, GONE = (TABLES + name for name in ("photos", "scans", "scores", "gone"))
# Each path's color; any other path can't be read.
COLORS = {"red.png": (200, 0, 0), "blue.png": (0, 0, 100), "gray.png": (50, 50, 50)}
EDITED_TABLE = "tlc._core.objects.tables.from_table.edited_table"


class _Url(str):
    #: The URLs a table is at: those of the fake's tables, and those it has written.
    taken: ClassVar[set[str]] = set()

    def create_sibling(self, name: str) -> _Url:
        return _Url(self.rsplit("/", 1)[0] + "/" + name)

    def create_unique(self) -> _Url:
        """This URL, or when a table is at it, the first numbered as tlc numbers it that is free."""
        numbered = (_Url(f"{self}_{n:04d}") for n in itertools.count())
        return self if self not in self.taken else next(url for url in numbered if url not in self.taken)


class _Table:
    """A table whose image columns hold these paths, one per row, beside its ``others`` columns."""

    def __init__(self, url: str, others: tuple[str, ...] = (), **paths: list[str]) -> None:
        self.url = _Url(url)
        self.paths = paths
        self.image_columns = list(paths)
        self.columns = [*paths, *others]
        self.rows = len(next(iter(paths.values()))) if paths else 3

    def __len__(self) -> int:
        return self.rows


class _Uncountable(_Table):
    """A table that opens but whose rows can't be counted, as a derived table whose input is gone."""

    def __len__(self) -> int:
        msg = "the input table is gone"
        raise OSError(msg)


def _photos() -> _Table:
    return _Table(PHOTOS, image=["red.png", "blue.png"])


def _scans() -> _Table:
    return _Table(SCANS, front=["gray.png", "lost.png", "red.png"], back=["blue.png", "gray.png", ""])


def _fake_tlc(
    monkeypatch: pytest.MonkeyPatch, *tables: _Table, taken: tuple[str, ...] = ()
) -> dict[str, dict[str, Any]]:
    """Replace ``tlc`` with these tables (any other can't be opened), and other tables at the URLs ``taken``; what
    each table written was given is returned, by its URL."""
    written: dict[str, dict[str, Any]] = {}
    by_url = {str(table.url): table for table in tables}
    monkeypatch.setattr(_Url, "taken", {*by_url, *taken})

    class EditedTable:
        def __init__(self, **kwargs: Any) -> None:
            self.url = kwargs["url"]
            self.kwargs = kwargs

        def ensure_fully_defined(self) -> None:
            pass

        def write_to_url(self) -> _Url:
            written[str(self.url)] = self.kwargs
            _Url.taken.add(str(self.url))
            return self.url

    def load_image(path: str) -> Any:
        return Image.new("RGB", (4, 4), COLORS[path])

    fake = types.SimpleNamespace(
        Table=types.SimpleNamespace(from_url=lambda url: by_url[str(url)]),
        schemas=types.SimpleNamespace(Float32Schema=lambda: "float32"),
    )
    edited = types.SimpleNamespace(EditedTable=EditedTable)
    for name in ("tlc._core", "tlc._core.objects", "tlc._core.objects.tables", "tlc._core.objects.tables.from_table"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "tlc", fake)
    monkeypatch.setitem(sys.modules, EDITED_TABLE, edited)
    monkeypatch.setattr(
        sdk_modality,
        "detect_modality_from_table",
        lambda table: types.SimpleNamespace(image_columns=table.image_columns),
    )
    monkeypatch.setattr(sdk_images, "get_image_paths", lambda table, column: table.paths[column])
    monkeypatch.setattr(sdk_images, "load_image", load_image)
    return written


def _request(*urls: str, **fields: Any) -> ImageMetricsRequest:
    return ImageMetricsRequest.model_validate({"table_urls": list(urls or (PHOTOS,)), **fields})


def _refusal(request: ImageMetricsRequest) -> RequestProblems:
    with pytest.raises(RequestProblems) as caught:
        measure.plan_metrics(request)
    return caught.value


# ── The request ──────────────────────────────────────────────────────────────────────────────────────────


def test_a_request_measures_the_recommended_metrics_into_tables_named_metrics() -> None:
    request = _request()
    assert (request.metric_ids, request.output_name_suffix) == (RECOMMENDED, "metrics")
    assert RECOMMENDED == ["brightness", "sharpness", "noise_estimate", "contrast", "saturation", "entropy"]


def test_the_metrics_are_taken_as_the_page_keeps_them() -> None:
    body = {"table_urls": [SCANS, PHOTOS], "metric_ids": "mean_red\n\nmean_red\nentropy\n"}
    request = validate_request(ImageMetricsRequest, {**body, "output_name_suffix": " quality "})
    assert request == _request(SCANS, PHOTOS, metric_ids=["mean_red", "entropy"], output_name_suffix="quality")


@pytest.mark.parametrize(
    ("fields", "sentence"),
    [
        ({"table_urls": []}, "table_urls: Add a table whose images to measure"),
        ({"table_urls": [PHOTOS, " "]}, "table_urls: Every table needs a URL: remove the empty one"),
        ({"table_urls": [PHOTOS, PHOTOS]}, "table_urls: List each table once: remove the repeat"),
        (
            {"table_urls": ["~/d/photos", str(Path.home() / "d" / "photos")]},
            "table_urls: List each table once: remove the repeat",
        ),
        ({"metric_ids": ""}, "metric_ids: Select at least one metric"),
        (
            {"metric_ids": ["glow", "entropy", "fog"]},
            "metric_ids: There is no metric glow, fog: choose the metrics from",
        ),
        ({"output_name_suffix": " "}, "output_name_suffix: Fill in a suffix for the new tables' names"),
        ({"output_name_suffix": "a/b"}, "output_name_suffix: A 3LC name cannot hold “/”; give a name without it"),
    ],
)
def test_a_request_that_cant_be_measured_says_what_to_do(fields: dict[str, Any], sentence: str) -> None:
    with pytest.raises(RequestProblems) as caught:
        validate_request(ImageMetricsRequest, {"table_urls": [PHOTOS], **fields})
    assert str(caught.value).startswith(sentence)


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    body = {
        "table_urls": [PHOTOS],
        "project_name": "P",
        "title": "x",
        "run_target": {"target": "local"},
        "_identity": {},
        "_config_id": "p1",
    }
    assert validate_request(ImageMetricsRequest, body) == _request()
    with pytest.raises(RequestProblems, match="image_columns"):
        validate_request(ImageMetricsRequest, {"table_urls": [PHOTOS], "image_columns": ["image"]})


def test_the_title_names_the_first_table_how_many_more_and_the_metrics() -> None:
    assert _request().title() == "d/photos · 6 metrics"
    assert _request(SCANS, PHOTOS, SCORES, metric_ids=["entropy"]).title() == "d/scans and 2 more · 1 metric"


# ── What a job measures ──────────────────────────────────────────────────────────────────────────────────


def test_the_check_says_what_the_job_measures_and_makes(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans())
    plan = measure.plan_metrics(_request(SCANS, PHOTOS, metric_ids=["mean_red", "entropy"], output_name_suffix="q"))
    assert plan.facts() == {
        "images": 8,
        "rows per table": [3, 2],
        "image columns per table": [["front", "back"], ["image"]],
        "new tables": ["scans-q", "photos-q"],
    }
    assert list(plan.columns(plan.tables[0]).values()) == [
        "front_mean_red",
        "front_entropy",
        "back_mean_red",
        "back_entropy",
    ]
    assert list(plan.columns(plan.tables[1]).values()) == ["mean_red", "entropy"], "one image column: the metric's id"


def test_a_table_that_cant_be_opened_is_named_by_its_position(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _Table(SCORES))
    refusal = _refusal(_request(PHOTOS, GONE, SCORES))
    assert refusal.problems == [
        {"field": "table_urls", "message": "Table 2 (gone) can't be opened: remove it, or choose a table that exists"}
    ]
    assert refusal.facts == {
        "rows per table": [2, None, 3],
        "image columns per table": [["image"], None, []],
    }, "every table is opened before the refusal"


def test_a_table_without_image_columns_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _Table(SCORES))
    refusal = _refusal(_request(PHOTOS, SCORES))
    assert refusal.problems == [
        {
            "field": "table_urls",
            "message": "Table 2 (scores) has no image columns: remove it, or choose a table with images",
        }
    ]
    assert refusal.facts == {"rows per table": [2, 3], "image columns per table": [["image"], []]}


def test_a_table_whose_rows_cant_be_counted_cant_be_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _Uncountable(SCANS, image=["red.png"]))
    refusal = _refusal(_request(PHOTOS, SCANS))
    assert refusal.problems[0]["message"] == "Table 2 (scans) can't be opened: remove it, or choose a table that exists"
    assert refusal.facts == {"rows per table": [2, None], "image columns per table": [["image"], None]}


def test_a_column_a_measurement_would_replace_is_refused_on_the_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    photos = _Table(PHOTOS, others=("contrast", "label"), image=["red.png", "blue.png"])
    scans = _Table(SCANS, others=("front_entropy", "back_contrast"), front=["red.png"], back=["blue.png"])
    scores = _Table(SCORES, others=("contrast", "entropy"), image=["red.png"])
    _fake_tlc(monkeypatch, photos, scans, scores)
    assert _refusal(_request(PHOTOS)).problems == [
        {
            "field": "metric_ids",
            "message": "Table 1 (photos) already has a column contrast: deselect it, or remove the table",
        }
    ]
    refusal = _refusal(_request(PHOTOS, SCANS, metric_ids=["entropy", "contrast", "mean_red"]))
    assert refusal.problems[0]["message"] == (
        "Table 1 (photos) already has a column contrast: deselect it, or remove the table"
    )
    refusal = _refusal(_request(SCORES, metric_ids=["entropy", "contrast", "mean_red"]))
    assert refusal.problems[0]["message"] == (
        "Table 1 (scores) already has columns entropy, contrast: deselect them, or remove the table"
    )
    refusal = _refusal(_request(SCANS, metric_ids=["contrast", "mean_red", "entropy"]))
    assert refusal.problems[0]["message"] == (
        "Table 1 (scans) already has columns front_entropy, back_contrast: deselect contrast and entropy, or remove "
        "the table"
    )
    assert refusal.facts == {"rows per table": [1], "image columns per table": [["front", "back"]]}
    assert measure.plan_metrics(_request(PHOTOS, SCANS, metric_ids=["mean_red"])).facts()["images"] == 4


def test_the_check_names_a_new_table_as_tlc_will_number_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans(), taken=(TABLES + "photos-metrics", TABLES + "photos-metrics_0000"))
    plan = measure.plan_metrics(_request(PHOTOS, SCANS))
    assert plan.facts()["new tables"] == ["photos-metrics_0001", "scans-metrics"]


def _scans_columns_cant_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def detect(table: _Table) -> Any:
        if table.url == SCANS:
            msg = "the schema can't be completed"
            raise OSError(msg)
        return types.SimpleNamespace(image_columns=table.image_columns)

    monkeypatch.setattr(sdk_modality, "detect_modality_from_table", detect)


def test_a_table_whose_columns_cant_be_read_is_one_to_try_again(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans())
    _scans_columns_cant_be_read(monkeypatch)
    refusal = _refusal(_request(PHOTOS, SCANS))
    assert refusal.problems[0]["message"] == (
        "Table 2 (scans): its columns could not be read: try again, and see the Compute Service's log if it fails again"
    )
    assert refusal.facts == {"rows per table": [2, 3], "image columns per table": [["image"], None]}


def test_the_check_answers_a_refusal_with_what_it_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _Table(SCORES))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        answer = harness.post("/check", json_body={"table_urls": [PHOTOS, SCORES]}).json()
        fine = harness.post("/check", json_body={"table_urls": [PHOTOS]}).json()
    assert answer["ok"] is False
    assert answer["facts"] == {"rows per table": [2, 3], "image columns per table": [["image"], []]}
    assert (fine["ok"], fine["title"], fine["facts"]["new tables"]) == (
        True,
        "d/photos · 6 metrics",
        ["photos-metrics"],
    )


# ── The job ──────────────────────────────────────────────────────────────────────────────────────────────


def _run(body: dict[str, Any]) -> list[dict[str, Any]]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        return harness.run_job(body)


def _outputs(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {e["name"]: e["value"] for e in events if e["event"] == "output"}


def _column(kwargs: dict[str, Any], name: str) -> list[float]:
    runs = kwargs["edits"][name]["runs_and_values"]
    return [value for _, value in zip(runs[::2], runs[1::2], strict=True)]


def test_a_job_measures_each_table_into_a_new_one(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _photos(), _scans())
    events = _run({"table_urls": [PHOTOS, SCANS], "metric_ids": "mean_red\nmean_blue", "project_name": "p"})
    assert events[-1]["event"] == "done", events[-1]
    assert list(written) == [TABLES + "photos-metrics", TABLES + "scans-metrics"]
    photos, scans = written.values()
    assert photos["input_table_url"].url == PHOTOS
    assert photos["override_table_rows_schema"] == {"values": {"mean_red": "float32", "mean_blue": "float32"}}
    assert photos["edits"]["mean_red"]["runs_and_values"] == [[0], 200.0, [1], 0.0]
    assert photos["description"] == "Image metrics: mean_red, mean_blue"
    assert _column(scans, "front_mean_red")[0::2] == [50.0, 200.0]
    assert math.isnan(_column(scans, "front_mean_red")[1]), "an image that can't be read gets no value"
    assert math.isnan(_column(scans, "back_mean_blue")[2]), "nor does a row without an image"

    outputs = _outputs(events)
    assert outputs["title"] == "d/photos and 1 more · 2 metrics"
    assert outputs["request"] == {
        "table_urls": [PHOTOS, SCANS],
        "metric_ids": ["mean_red", "mean_blue"],
        "output_name_suffix": "metrics",
    }
    assert outputs["tables"] == [
        {"name": "photos-metrics", "url": TABLES + "photos-metrics", "rows": 2, "columns": ["mean_red", "mean_blue"]},
        {
            "name": "scans-metrics",
            "url": TABLES + "scans-metrics",
            "rows": 3,
            "columns": ["front_mean_red", "front_mean_blue", "back_mean_red", "back_mean_blue"],
        },
    ]
    assert outputs["summary"] == {
        "message": "Measured 8 images with 2 metrics: photos-metrics, scans-metrics.",
        "details": {
            "images": 8,
            "metrics": 2,
            "images of scans not measured": "1: could not be read: row 1 (front)",
        },
    }
    assert [e["run_url"] for e in events if e["event"] == "result"] == [TABLES + "photos-metrics"]
    labels = [e["label"] for e in events if e["event"] == "progress"]
    assert labels[0] == "Opening the tables"
    assert labels[-4:] == [
        "photos: 2 of 2 images",
        "photos: writing photos-metrics",
        "scans: 6 of 6 images",
        "scans: writing scans-metrics",
    ]


def test_the_summary_names_the_rows_that_could_not_be_read_and_why() -> None:
    errors = [FileNotFoundError(), PermissionError(), measure.UnidentifiedImageError(), KeyError("x")]
    assert [measure._reason(error) for error in errors] == [
        "file not found",
        "access refused",
        "not an image",
        "could not be read",
    ]
    lost = [measure.Failure(row, "image", "file not found") for row in (9, 2, 4, 30, 11, 7, 5)]
    failures = [*lost, measure.Failure(3, "image", "not an image")]
    assert measure.unreadable_images(failures, several_columns=False) == (
        "8: file not found: rows 2, 4, 5, 7, 9 and 2 more; not an image: row 3"
    )
    assert measure.unreadable_images(failures[-1:], several_columns=True) == "1: not an image: row 3 (image)"


def test_each_table_is_reported_as_it_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos(), _scans())
    events = _run({"table_urls": [PHOTOS, SCANS]})
    reported = [[t["name"] for t in e["value"]] for e in events if e["event"] == "output" and e["name"] == "tables"]
    assert reported == [["photos-metrics"], ["photos-metrics", "scans-metrics"]]


def test_a_rerun_numbers_its_table_and_leaves_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _photos())
    _run({"table_urls": [PHOTOS]})
    events = _run({"table_urls": [PHOTOS]})
    assert list(written) == [TABLES + "photos-metrics", TABLES + "photos-metrics_0000"]
    outputs = _outputs(events)
    assert [(t["name"], t["url"]) for t in outputs["tables"]] == [
        ("photos-metrics_0000", TABLES + "photos-metrics_0000")
    ]
    assert outputs["summary"]["message"] == "Measured 2 images with 6 metrics: photos-metrics_0000."
    assert [e["run_url"] for e in events if e["event"] == "result"] == [TABLES + "photos-metrics_0000"]


def test_a_run_from_a_preset_stamps_its_last_use(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tlc_plugin_image_metrics.config_store import ImageMetricsConfig, config_store

    _fake_tlc(monkeypatch, _photos())
    monkeypatch.setattr(sdk_config_store, "CONFIG_ROOT", tmp_path)
    saved = config_store().save_config(ImageMetricsConfig(name="Quality check", metric_ids=["brightness"]))
    assert _run({"table_urls": [PHOTOS], "_config_id": saved.id})[-1]["event"] == "done"
    stamped = config_store().get_config(saved.id)
    assert stamped is not None and stamped.last_run


def test_a_request_the_check_refuses_fails_the_job_with_its_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _photos(), _Table(SCORES))
    assert _run({"table_urls": [PHOTOS, SCORES]})[-1] == {
        "event": "error",
        "message": "table_urls: Table 2 (scores) has no image columns: remove it, or choose a table with images",
        "job_id": "job-1",
    }
    assert _run({"table_urls": [PHOTOS], "metric_ids": []})[-1]["message"] == "metric_ids: Select at least one metric"
    assert written == {}


def test_a_column_none_of_whose_images_can_be_read_fails_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _Table(PHOTOS, image=["lost.png", "gone.png"]))
    assert _run({"table_urls": [PHOTOS]})[-1]["message"] == (
        "No image in column 'image' of photos could be read: check the table's aliases and the storage's credentials"
    )
    assert written == {}


def test_rows_without_an_image_dont_hide_a_column_none_of_whose_images_can_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written = _fake_tlc(monkeypatch, _Table(PHOTOS, image=["lost.png", "", "gone.png"]))
    message = _run({"table_urls": [PHOTOS]})[-1]["message"]
    assert message.startswith("No image in column 'image' of photos could be read")
    assert written == {}
    for paths in (["red.png", "", "lost.png"], ["", ""]):
        written = _fake_tlc(monkeypatch, _Table(PHOTOS, image=paths))
        assert _run({"table_urls": [PHOTOS]})[-1]["event"] == "done", paths
        assert list(written) == [TABLES + "photos-metrics"], "an image measured, or no image to measure"


def _write_fails(monkeypatch: pytest.MonkeyPatch, name: str, error: Exception | None = None) -> None:
    """Make the write of the table ``name`` fail with ``error``, by default one that is no reason of the person's."""
    edited = sys.modules[EDITED_TABLE].EditedTable
    write = edited.write_to_url

    def fail(self: Any) -> _Url:
        if str(self.url).endswith("/" + name):
            raise error or OSError("Connection reset by peer: s3://b/secret")
        return write(self)

    monkeypatch.setattr(edited, "write_to_url", fail)


def test_a_write_that_fails_says_what_to_do_and_none_of_the_errors_text(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _photos())
    _write_fails(monkeypatch, "photos-metrics")
    events = _run({"table_urls": [PHOTOS]})
    assert events[-1] == {
        "event": "error",
        "message": "photos-metrics could not be written: try again, and see the Compute Service's log if it fails "
        "again",
        "job_id": "job-1",
    }
    assert written == {}
    assert not any(e["event"] == "result" or e.get("name") in {"tables", "summary"} for e in events)


def test_a_table_beside_one_where_nothing_can_be_written_names_the_location(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tlc(monkeypatch, _photos())
    _write_fails(monkeypatch, "photos-metrics", PermissionError("file write_string failed: Permission denied"))
    events = _run({"table_urls": [PHOTOS]})
    assert events[-1]["message"] == (
        "photos-metrics could not be written: the location beside photos can't be written to; give the machine the "
        "job runs on write access there"
    )


def test_a_job_that_fails_says_which_tables_it_made_first(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _fake_tlc(monkeypatch, _photos(), _scans())
    _write_fails(monkeypatch, "scans-metrics")
    events = _run({"table_urls": [PHOTOS, SCANS]})
    assert list(written) == [TABLES + "photos-metrics"]
    assert [e["run_url"] for e in events if e["event"] == "result"] == [TABLES + "photos-metrics"]
    assert _outputs(events)["summary"] == {
        "message": "Measured 1 of 2 tables: photos-metrics (2 rows). scans-metrics failed.",
        "details": {"images": 2, "metrics": 6},
    }
    assert events[-1]["message"].startswith("scans-metrics could not be written: ")


def _stopped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, at: str) -> tuple[dict[str, Any], list[Any]]:
    """Run a job over photos and scans whose Stop comes when the image at path ``at`` is read, or the table at URL
    ``at`` is written; what was written, and the job's events."""
    written = _fake_tlc(monkeypatch, _photos(), _scans())
    cancel = threading.Event()
    load_image = sdk_images.load_image
    edited = sys.modules[EDITED_TABLE].EditedTable
    write = edited.write_to_url

    def stopped(path: str) -> Any:
        if path == at:
            cancel.set()
        return load_image(path)

    def stopped_after(self: Any) -> _Url:
        url = write(self)
        if url == at:
            cancel.set()
        return url

    monkeypatch.setattr(sdk_images, "load_image", stopped)
    monkeypatch.setattr(edited, "write_to_url", stopped_after)
    monkeypatch.setattr(measure, "MAX_WORKERS", 1)
    events: list[dict[str, Any]] = []
    ctx = JobContext("job-1", {}, tmp_path, sink=events.append, cancel_event=cancel)
    ctx.request = _request(PHOTOS, SCANS)
    image_metrics.ImageMetricsPlugin().run_job(ctx)
    return written, events


def test_a_stop_while_a_table_is_measured_writes_the_tables_before_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written, events = _stopped(monkeypatch, tmp_path, "gray.png")
    assert list(written) == [TABLES + "photos-metrics"], "scans is not written"
    assert [[t["name"] for t in e["value"]] for e in events if e.get("name") == "tables"] == [["photos-metrics"]]
    assert [e["value"] for e in events if e.get("name") == "summary"] == [
        {
            "message": "Measured 1 of 2 tables: photos-metrics (2 rows). The job was stopped.",
            "details": {"images": 2, "metrics": 6},
        }
    ]


def test_a_stop_while_the_last_table_is_written_says_it_came_too_late(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written, events = _stopped(monkeypatch, tmp_path, TABLES + "scans-metrics")
    assert list(written) == [TABLES + "photos-metrics", TABLES + "scans-metrics"]
    summary = next(e["value"] for e in events if e.get("name") == "summary")
    assert summary["message"] == (
        "The job finished before it could be stopped. Measured 8 images with 6 metrics: photos-metrics, scans-metrics."
    )


def test_a_stop_while_the_first_table_is_measured_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written, events = _stopped(monkeypatch, tmp_path, "red.png")
    assert written == {}
    assert not any(e["event"] in {"result", "output"} for e in events)


# ── The manifest ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_actions_menu_offers_image_metrics_for_1_to_10_tables() -> None:
    manifest = tomllib.loads((PLUGIN_DIR / "plugin.toml").read_text(encoding="utf-8"))
    tables = ImageMetricsRequest.model_json_schema()["properties"][measure.TABLES]
    assert manifest["ui"]["input_types"] == ["table"] * 10
    assert manifest["ui"]["min_input_count"] == tables["minItems"]
    assert manifest["runtime"]["data_inputs"] == [measure.TABLES]
