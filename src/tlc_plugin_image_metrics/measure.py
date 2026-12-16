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
from tlc_plugin_sdk import JobFailed
from tlc_plugin_sdk.request import TRY_AGAIN, RequestProblems
from tlc_plugin_sdk.shared.tables import open_table
from tlc_plugin_sdk.shared.tables import table_name as name_of
from tlc_plugin_sdk.words import count

from tlc_plugin_image_metrics.metrics import compute_metrics_for_image
from tlc_plugin_image_metrics.request import ImageMetricsRequest, MeasuredTable

if TYPE_CHECKING:
    from tlc_plugin_sdk import JobContext

logger = logging.getLogger(__name__)

#: The request field every refusal about a table is about.
TABLES = "table_urls"
#: The request field a refusal about the chosen metrics is about.
METRIC_IDS = "metric_ids"
#: How many images are read and measured at once.
MAX_WORKERS = 8
#: How many images are measured between two progress reports.
PROGRESS_EVERY = 10
#: How many rows the summary names for each reason images could not be read; the rest are counted.
NAMED_ROWS = 5
#: Why an image could not be read, for the errors that say it; any other reads as NOT_READ.
REASONS: tuple[tuple[type[Exception], str], ...] = (
    (FileNotFoundError, "file not found"),
    (PermissionError, "access refused"),
    (UnidentifiedImageError, "not an image"),
)
NOT_READ = "could not be read"


@dataclass
class Listed:
    """A listed table, opened: the table, its rows, its columns and its image columns."""

    url: str
    table: Any
    rows: int
    columns: list[str]
    image_columns: list[str]

    @property
    def name(self) -> str:
        """The table's own name."""
        return name_of(self.url)

    @property
    def images(self) -> int:
        """The images to measure: one per row and image column."""
        return self.rows * len(self.image_columns)

    @property
    def several_columns(self) -> bool:
        """Whether it has more than one image column: its rows are then named with their column too."""
        return len(self.image_columns) > 1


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


@dataclass
class Measured:
    """A table measured: its source, the table made of it, and which of its images could not be read ('' if none)."""

    listed: Listed
    table: MeasuredTable
    unreadable: str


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

    def new_url(self, listed: Listed) -> Any:
        """Where ``listed``'s new table goes: beside it, by :meth:`new_name`, numbered by tlc when that is taken."""
        return listed.table.url.create_sibling(self.new_name(listed)).create_unique()

    def _name_now(self, listed: Listed) -> str:
        """The name ``listed``'s new table would get now; :meth:`new_name` when the location can't be looked at."""
        try:
            return name_of(str(self.new_url(listed)))
        except Exception as error:
            logger.info("Could not look for a free name beside %s: %s", listed.url, error)
            return self.new_name(listed)

    def columns(self, listed: Listed) -> dict[tuple[str, str], str]:
        """The column each image column's metric goes to: the metric's id, or with several image columns, the image
        column's name and the metric's."""
        return {
            (column, metric): f"{column}_{metric}" if listed.several_columns else metric
            for column in listed.image_columns
            for metric in self.request.metric_ids
        }

    def facts(self) -> dict[str, Any]:
        """What the check answers: the images to measure, each table's rows and image columns, and the new tables."""
        return {
            "images": self.images,
            "rows per table": [listed.rows for listed in self.tables],
            "image columns per table": [listed.image_columns for listed in self.tables],
            "new tables": [self._name_now(listed) for listed in self.tables],
        }

    def make(self, ctx: JobContext) -> list[Measured]:
        """Measure each table's images and write its new table, reporting the tables made as ``tables`` as they are
        written; the first is what Open opens.

        A stop ends the work before the next table, or between two images, and the table being measured is not
        written; the tables already written stay. A table that fails the job says what was made before it.
        """
        done: list[Measured] = []
        measured = 0
        for listed in self.tables:
            if ctx.cancelled:
                break
            try:
                values, failed = self._measure(ctx, listed, measured)
                if ctx.cancelled:
                    break
                measured += listed.images
                ctx.progress(
                    percent=round(100 * measured / self.images, 1) if self.images else 100,
                    label=f"{listed.name}: writing {self.new_name(listed)}",
                )
                table = self._write(ctx, listed, values)
            except JobFailed:
                if done:
                    ctx.output("summary", self.summary(done, failed=self.new_name(listed)))
                raise
            done.append(Measured(listed, table, unreadable_images(failed, listed.several_columns) if failed else ""))
            ctx.output("tables", [m.table for m in done])
            if len(done) == 1:
                ctx.result(table.url)
        return done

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
                            label=f"{listed.name}: {done} of {count(listed.images, 'image')}",
                        )
            # A row without a path has no image to read; a column with images, none of which could be read, fails.
            if unread and unread == sum(1 for path in paths if path):
                ctx.fail(
                    f"No image in column '{column}' of {listed.name} could be read: check the table's aliases and "
                    "the storage's credentials"
                )
        return values, failed

    def _write(self, ctx: JobContext, listed: Listed, values: dict[str, list[float]]) -> MeasuredTable:
        """The new table: ``listed``'s table, its source history kept, with a column per measurement, written at
        :meth:`new_url`. One call writes it."""
        import tlc
        from tlc._core.objects.tables.from_table.edited_table import EditedTable

        name = self.new_name(listed)
        try:
            table = EditedTable(
                input_table_url=listed.table,
                override_table_rows_schema={"values": {column: tlc.schemas.Float32Schema() for column in values}},
                edits={column: {"runs_and_values": _runs(column_values)} for column, column_values in values.items()},
                description=f"Image metrics: {', '.join(self.request.metric_ids)}",
                url=self.new_url(listed),
            )
            table.ensure_fully_defined()
            url = str(table.write_to_url())
        except Exception as error:
            logger.exception("Writing %s failed", name)
            why = TRY_AGAIN
            if isinstance(error, PermissionError):
                # The location refuses it each time: it is named.
                why = (
                    f"the location beside {listed.name} can't be written to; give the machine the job runs on write "
                    "access there"
                )
            ctx.fail(f"{name} could not be written: {why}")
        logger.info("Measured %s -> %s", listed.url, url)
        return MeasuredTable(name=name_of(url), url=url, rows=listed.rows, columns=list(values))

    def message(self, made: list[MeasuredTable]) -> str:
        """The job's sentence: the images measured, with how many metrics, into which tables."""
        metrics = count(len(self.request.metric_ids), "metric")
        return f"Measured {count(self.images, 'image')} with {metrics}: {', '.join(t.name for t in made)}."

    def summary(self, done: list[Measured], stopped: bool = False, failed: str = "") -> dict[str, Any]:
        """The job's summary: what it measured, and which images of each table could not be read, and why.

        A job stopped or failed before its last table says which tables it made; one stopped too late says so.
        """
        made = [m.table for m in done]
        if len(done) < len(self.tables):
            listed = ", ".join(f"{t.name} ({count(t.rows, 'row')})" for t in made)
            message = f"Measured {len(done)} of {len(self.tables)} tables: {listed}. "
            message += f"{failed} failed." if failed else "The job was stopped."
        elif stopped:
            message = "The job finished before it could be stopped. " + self.message(made)
        else:
            message = self.message(made)
        details: dict[str, Any] = {
            "images": sum(m.listed.images for m in done),
            "metrics": len(self.request.metric_ids),
        }
        details.update({f"images of {m.listed.name} not measured": m.unreadable for m in done if m.unreadable})
        return {"message": message, "details": details}


def _runs(values: list[float]) -> list[Any]:
    """A column's edit: each row, as a run of one, and its value."""
    return [item for row, value in enumerate(values) for item in ([row], value)]


def plan_metrics(request: ImageMetricsRequest) -> Plan:
    """Open the tables of ``request`` and find their image columns.

    Every listed table is opened before anything is refused. A refusal about the tables carries what was found, for
    the page: ``rows per table``, ``None`` for a table that can't be opened, and ``image columns per table``,
    ``None`` also for a table whose columns could not be read.

    Raises:
        RequestProblems: When a table can't be opened, its columns can't be read, or it has no image columns; or,
            about the metrics, when a table already has a column a measurement would be written to.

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
    plan = Plan(request, [listed for listed in found if isinstance(listed, Listed)])
    for position, listed in enumerate(plan.tables, start=1):
        own = set(listed.columns)
        taken = {(column, metric): name for (column, metric), name in plan.columns(listed).items() if name in own}
        if taken:
            names = list(taken.values())
            metrics = [metric for metric in request.metric_ids if any(m == metric for _, m in taken)]
            has = f"a column {names[0]}" if len(names) == 1 else f"columns {', '.join(names)}"
            # Columns named as their metrics are named once.
            which = ("it" if len(names) == 1 else "them") if names == metrics else _and(metrics)
            msg = f"Table {position} ({listed.name}) already has {has}: deselect {which}, or remove the table"
            raise RequestProblems.one(msg, METRIC_IDS, facts=facts)
    return plan


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _open(url: str) -> Listed | Unread | None:
    """The table at ``url`` with its rows, columns and image columns; ``None`` when it can't be opened or counted."""
    from tlc_plugin_sdk.shared.modality import detect_modality_from_table

    try:
        table = open_table(url, TABLES)
    except RequestProblems:
        return None
    try:
        rows = len(table)
    except Exception as error:
        logger.info("Could not count the rows of table %s: %s", url, error)
        return None
    try:
        return Listed(url, table, rows, list(table.columns), list(detect_modality_from_table(table).image_columns))
    except Exception as error:
        logger.info("Could not read the columns of table %s: %s", url, error)
        return Unread(rows)
