# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""An Image Metrics plan: the tables opened with their image columns, the tables that makes, and what to say of it.

The check and the job plan the same way (:func:`plan_metrics`); the check answers with the plan's facts, the job
measures the images and writes the tables.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PIL import UnidentifiedImageError
from tlc_plugin_sdk.request import RequestProblems
from tlc_plugin_sdk.shared.tables import open_table
from tlc_plugin_sdk.shared.tables import table_name as name_of

from tlc_plugin_image_metrics.metrics import compute_metrics_for_image
from tlc_plugin_image_metrics.request import ImageMetricsRequest, MeasuredTable

if TYPE_CHECKING:
    from tlc_plugin_sdk import JobContext

logger = logging.getLogger(__name__)

#: The request field every refusal about a table is about.
TABLES = "table_urls"
#: How many images are read and measured at once.
MAX_WORKERS = 8
#: How many images are measured between two progress reports.
PROGRESS_EVERY = 10
#: What a failure of the service's own asks a person to do.
TRY_AGAIN = "try again, and see the Compute Service's log if it fails again"
#: How many rows the summary names for each reason images could not be read; the rest are counted.
NAMED_ROWS = 5
#: Why an image could not be read, for the errors that say it; any other reads as NOT_READ.
REASONS: tuple[tuple[type[Exception], str], ...] = (
    (FileNotFoundError, "file not found"),
    (PermissionError, "access refused"),
    (UnidentifiedImageError, "not an image"),
)
NOT_READ = "could not be read"


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


@dataclass
class Listed:
    """A listed table, opened: the table, its rows and its image columns."""

    url: str
    table: Any
    rows: int
    image_columns: list[str]

    @property
    def name(self) -> str:
        """The table's own name."""
        return name_of(self.url)

    @property
    def images(self) -> int:
        """The images to measure: one per row and image column."""
        return self.rows * len(self.image_columns)


@dataclass
class Unread:
    """A listed table that opens, but whose columns could not be read."""

    rows: int


@dataclass
class Failure:
    """An image that could not be read: its row, its image column and why."""

    row: int
    column: str
    reason: str


def _reason(error: Exception) -> str:
    return next((reason for kind, reason in REASONS if isinstance(error, kind)), NOT_READ)


def unreadable_images(failures: list[Failure], several_columns: bool) -> str:
    """How many images could not be read and which, by reason: ``3: file not found: rows 1, 4; not an image: row 7``.

    A row is named by its number in the table, with its image column when the table has several; each reason names
    its first :data:`NAMED_ROWS` rows and counts the rest.
    """
    by_reason: dict[str, list[str]] = {}
    for failure in sorted(failures, key=lambda f: (f.row, f.column)):
        row = f"{failure.row} ({failure.column})" if several_columns else str(failure.row)
        by_reason.setdefault(failure.reason, []).append(row)
    parts = []
    for reason, rows in by_reason.items():
        named = ", ".join(rows[:NAMED_ROWS])
        more = f" and {len(rows) - NAMED_ROWS} more" if len(rows) > NAMED_ROWS else ""
        parts.append(f"{reason}: {'row' if len(rows) == 1 else 'rows'} {named}{more}")
    return f"{len(failures)}: {'; '.join(parts)}"


@dataclass
class Plan:
    """What a job measures: the tables in the order they are measured, and the tables that makes."""

    request: ImageMetricsRequest
    tables: list[Listed]

    @property
    def images(self) -> int:
        """The images of every table."""
        return sum(listed.images for listed in self.tables)

    def new_name(self, listed: Listed) -> str:
        """The name of the table ``listed``'s measurements go to: its own name, a hyphen and the suffix."""
        return f"{listed.name}-{self.request.output_name_suffix}"

    def columns(self, listed: Listed) -> dict[tuple[str, str], str]:
        """The column each image column's metric goes to: the metric's id, or with several image columns, the image
        column's name and the metric's."""
        several = len(listed.image_columns) > 1
        return {
            (column, metric): f"{column}_{metric}" if several else metric
            for column in listed.image_columns
            for metric in self.request.metric_ids
        }

    def facts(self) -> dict[str, Any]:
        """What the check answers: the images to measure, each table's rows and image columns, and the new tables."""
        return {
            "images": self.images,
            "rows per table": [listed.rows for listed in self.tables],
            "image columns per table": [listed.image_columns for listed in self.tables],
            "new tables": [self.new_name(listed) for listed in self.tables],
        }

    def make(self, ctx: JobContext) -> tuple[list[MeasuredTable], dict[str, str]]:
        """Measure each table's images and write its new table, reporting the tables made as ``tables`` as they are
        written; the first is what Open opens.

        A stop ends the work before the next table, or between two images, and the table being measured is not
        written; the tables already written stay.

        Returns:
            The tables made, and the images that could not be read (:func:`unreadable_images`), by the name of each
            table that had some.

        """
        made: list[MeasuredTable] = []
        unreadable: dict[str, str] = {}
        measured = 0
        for listed in self.tables:
            if ctx.cancelled:
                break
            values, failed = self._measure(ctx, listed, measured)
            if ctx.cancelled:
                break
            measured += listed.images
            ctx.progress(
                percent=round(100 * measured / self.images, 1) if self.images else 100,
                label=f"{listed.name}: writing {self.new_name(listed)}",
            )
            made.append(self._write(ctx, listed, values))
            ctx.output("tables", made)
            if len(made) == 1:
                ctx.result(made[0].url)
            if failed:
                unreadable[listed.name] = unreadable_images(failed, several_columns=len(listed.image_columns) > 1)
        return made, unreadable

    def _measure(self, ctx: JobContext, listed: Listed, measured: int) -> tuple[dict[str, list[float]], list[Failure]]:
        """Each new column's values for ``listed``'s rows (NaN where an image can't be read), and the images that
        could not be read.

        ``measured`` is the images of the tables before it, for the progress over all of the job's images. An image
        column none of whose images can be read fails the job: the table's aliases or credentials are wrong.
        """
        from tlc_plugin_sdk.shared.images import get_image_paths, load_image

        def measure(path: str) -> dict[str, float]:
            return compute_metrics_for_image(load_image(path), self.request.metric_ids) if path else {}

        columns = self.columns(listed)
        values = {name: [float("nan")] * listed.rows for name in columns.values()}
        done = 0
        failed: list[Failure] = []
        for column in listed.image_columns:
            try:
                paths = get_image_paths(listed.table, column)
            except Exception:
                logger.exception("Reading the image paths of %s, column %s, failed", listed.url, column)
                ctx.fail(f"{listed.name}'s rows could not be read: {TRY_AGAIN}")
            unread = 0
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                rows = {pool.submit(measure, path): row for row, path in enumerate(paths)}
                for future in as_completed(rows):
                    if ctx.cancelled:
                        pool.shutdown(wait=False, cancel_futures=True)
                        return values, failed
                    try:
                        for metric, value in future.result().items():
                            values[columns[column, metric]][rows[future]] = value
                    except Exception as error:
                        unread += 1
                        failed.append(Failure(rows[future], column, _reason(error)))
                        logger.warning(
                            "Image %d of %s, column %s, can't be read: %s", rows[future], listed.url, column, error
                        )
                    done += 1
                    if done % PROGRESS_EVERY == 0 or done == listed.images:
                        ctx.progress(
                            percent=round(100 * (measured + done) / self.images, 1),
                            label=f"{listed.name}: {done} of {_count(listed.images, 'image')}",
                        )
            if listed.rows and unread == listed.rows:
                ctx.fail(
                    f"No image in {column} of {listed.name} could be read: check the table's aliases and the "
                    "storage's credentials"
                )
        return values, failed

    def _write(self, ctx: JobContext, listed: Listed, values: dict[str, list[float]]) -> MeasuredTable:
        """The new table: ``listed``'s table, its source history kept, with a column per measurement. One call writes
        it."""
        import tlc
        from tlc._core.objects.tables.from_table.edited_table import EditedTable

        name = self.new_name(listed)
        try:
            table = EditedTable(
                input_table_url=listed.table,
                override_table_rows_schema={"values": {column: tlc.schemas.Float32Schema() for column in values}},
                edits={column: {"runs_and_values": _runs(column_values)} for column, column_values in values.items()},
                description=f"Image metrics: {', '.join(self.request.metric_ids)}",
                url=listed.table.url.create_sibling(name),
            )
            table.ensure_fully_defined()
        except Exception:
            logger.exception("Writing %s failed", name)
            ctx.fail(f"{name} could not be written: {TRY_AGAIN}")
        logger.info("Measured %s -> %s", listed.url, table.url)
        return MeasuredTable(name=name, url=str(table.url), rows=listed.rows, columns=list(values))

    def message(self, made: list[MeasuredTable]) -> str:
        """The job's sentence: the images measured, with how many metrics, into which tables."""
        metrics = _count(len(self.request.metric_ids), "metric")
        return f"Measured {_count(self.images, 'image')} with {metrics}: {', '.join(t.name for t in made)}."


def _runs(values: list[float]) -> list[Any]:
    """A column's edit: each row, as a run of one, and its value."""
    return [item for row, value in enumerate(values) for item in ([row], value)]


def plan_metrics(request: ImageMetricsRequest) -> Plan:
    """Open the tables of ``request`` and find their image columns.

    Every listed table is opened before anything is refused. A refusal about the tables carries what was found, for
    the page: ``rows per table``, ``None`` for a table that can't be opened, and ``image columns per table``,
    ``None`` also for a table whose columns could not be read.

    Raises:
        RequestProblems: When a table can't be opened, its columns can't be read, or it has no image columns.

    """
    found = [_open(url) for url in request.table_urls]
    facts = {
        "rows per table": [None if listed is None else listed.rows for listed in found],
        "image columns per table": [listed.image_columns if isinstance(listed, Listed) else None for listed in found],
    }
    for position, (url, listed) in enumerate(zip(request.table_urls, found), start=1):
        table = f"Table {position} ({name_of(url)})"
        if listed is None:
            msg = f"{table} can't be opened: remove it, or choose a table that exists"
            raise RequestProblems.one(msg, TABLES, facts=facts)
        if isinstance(listed, Unread):
            msg = f"{table}: its columns could not be read: {TRY_AGAIN}"
            raise RequestProblems.one(msg, TABLES, facts=facts)
        if not listed.image_columns:
            msg = f"{table} has no image columns: remove it, or choose a table with images"
            raise RequestProblems.one(msg, TABLES, facts=facts)
    return Plan(request, [listed for listed in found if isinstance(listed, Listed)])


def _open(url: str) -> Listed | Unread | None:
    """The table at ``url`` with its rows and image columns; ``None`` when it can't be opened."""
    from tlc_plugin_sdk.shared.modality import detect_modality_from_table

    try:
        table = open_table(url, TABLES)
        rows = len(table)
    except RequestProblems:
        return None
    try:
        return Listed(url, table, rows, list(detect_modality_from_table(table).image_columns))
    except Exception as error:
        logger.info("Could not read the columns of table %s: %s", url, error)
        return Unread(rows)
