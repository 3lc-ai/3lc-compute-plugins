# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""A merge's plan: the tables opened, where their rows go, the table that makes, and what to say of it.

The check and the job plan the same way (:func:`plan_merge`); the check answers with the plan's facts, the job makes
its table.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from tlc_plugin_sdk.request import TRY_AGAIN, RequestProblems
from tlc_plugin_sdk.shared.tables import open_table
from tlc_plugin_sdk.shared.tables import table_name as name_of

from tlc_plugin_merger.request import MergedTable, MergeRequest

if TYPE_CHECKING:
    from tlc_plugin_sdk import JobContext

logger = logging.getLogger(__name__)

#: The request field every refusal about a table is about.
TABLES = "table_urls"
#: How many differing columns a refusal names; the rest are counted.
NAMED_COLUMNS = 5


@dataclass
class Plan:
    """A merge: the tables in the order their rows are stacked, and where the new table goes."""

    tables: list[Any]
    rows: list[int]
    columns: int
    project: str
    dataset: str
    name: str

    def facts(self) -> dict[str, Any]:
        """What the check answers: the new table's rows, place and name, and each table's rows."""
        return {
            "rows": sum(self.rows),
            "columns": self.columns,
            "rows per table": self.rows,
            "project": self.project,
            "dataset": self.dataset,
            "table name": self.name,
        }

    def make(self, ctx: JobContext) -> MergedTable:
        """The new table: every table's rows, stacked. One call writes it, so a stop during it comes too late."""
        import tlc

        try:
            merged = tlc.Table.join_tables(
                self.tables,
                project_name=self.project,
                dataset_name=self.dataset,
                table_name=self.name,
                root_url=ctx.project_root_url or None,
                if_exists="rename",
            )
        except Exception as error:
            logger.exception("Merge failed")
            why = TRY_AGAIN
            if isinstance(error, PermissionError):
                # The location refuses it each time: it is named.
                why = (
                    f"the dataset {self.dataset} of {self.project} can't be written to; give the machine the merge "
                    "runs on write access there"
                )
            ctx.fail(f"The tables could not be merged: {why}")
        made = MergedTable(name=name_of(str(merged.url)), url=str(merged.url), rows=sum(self.rows))
        logger.info("Merged %d tables -> %s", len(self.tables), merged.url)
        return made

    def message(self, made: MergedTable, stopped: bool) -> str:
        """The job's sentence: what was merged into what; a merge stopped too late says so."""
        if stopped:
            return f"The merge finished before it could be stopped: '{made.name}' was written."
        return f"Merged {len(self.tables)} tables into '{made.name}': {made.rows} rows."


class _Read(NamedTuple):
    """A listed table, opened: the table, its columns in its own order, and its rows."""

    table: Any
    columns: list[str]
    rows: int


def plan_merge(request: MergeRequest) -> Plan:
    """Open the tables of ``request`` and decide where their rows go.

    Every listed table is opened before anything is refused, each URL once. A refusal about the tables carries
    what was found: the fact ``rows per table`` (``None`` for a table that can't be opened) and, when the columns
    differ, for the page's grid alone, ``columns not in every table``: each such column, in the order the tables first
    name it, with the positions in the list (from 1) of the tables that lack it. The sentence names the first few.

    Raises:
        RequestProblems: When a table can't be opened, the tables' columns differ or hold different kinds of
            values, or the first table is in no project's dataset.

    """
    urls = request.table_urls
    opened = {url: _open(url) for url in dict.fromkeys(urls)}
    read = [opened[url] for url in urls]
    found: dict[str, Any] = {"rows per table": [None if table is None else table.rows for table in read]}
    for index, table in enumerate(read):
        if table is None:
            name = name_of(urls[index])
            msg = f"Table {index + 1} ({name}) can't be opened: remove it, or choose a table that exists"
            raise RequestProblems.one(msg, TABLES, facts=found)
    tables = [table for table in read if table is not None]
    lacking = _not_in_every_table([table.columns for table in tables])
    if lacking:
        grid = [{"column": column, "not in table": positions} for column, positions in lacking]
        raise RequestProblems.one(
            _columns_differ(lacking), TABLES, facts=found, page={"columns not in every table": grid}
        )
    _refuse_other_kinds([table.table for table in tables], found)
    first = tables[0].table
    project, dataset = first.project_name, request.dataset_name or first.dataset_name
    if not project or not dataset:
        msg = "The first table is in no project's dataset: put a table that is in one first"
        raise RequestProblems.one(msg, TABLES, facts=found)
    return Plan(
        tables=[table.table for table in tables],
        rows=[table.rows for table in tables],
        columns=len(tables[0].columns),
        project=project,
        dataset=dataset,
        name=request.output_name(),
    )


def _open(url: str) -> _Read | None:
    """The table at ``url`` with its columns and rows; ``None`` when it or its columns can't be read."""
    try:
        table = open_table(url, TABLES)
    except RequestProblems:
        return None
    try:
        return _Read(table, list(table.columns), len(table))
    except Exception as error:
        logger.info("Could not read the columns of table %s: %s", url, error)
        return None


def _not_in_every_table(columns: list[list[str]]) -> list[tuple[str, list[int]]]:
    """Each column some table lacks, in the order the tables first name it, with the positions (from 1) of those
    that lack it."""
    sets = [set(names) for names in columns]
    named = dict.fromkeys(name for names in columns for name in names)
    lacking = [(name, [i + 1 for i, has in enumerate(sets) if name not in has]) for name in named]
    return [(name, positions) for name, positions in lacking if positions]


def _refuse_other_kinds(tables: list[Any], found: dict[str, Any]) -> None:
    """Refuse tables whose columns of one name hold different kinds of values, as the join itself would, naming
    those columns; the refusal carries ``found``.

    tlc decides this as it makes the joined table's schema and has no public call that asks without writing the
    table, so this applies the joined table's own rule, the way the joined table calls it: to the rows, and to each
    column for the ones to name. The rule writes what it unifies into the first schema it is given, so it is given
    copies: the tables stay as they were read.
    """
    from tlc.helpers.schema_helper import SchemaHelper

    def unify(name: str, schemas: list[Any]) -> str:
        """What keeps ``schemas`` from being made one; empty when nothing does."""
        try:
            SchemaHelper._unify_schemas(name, deepcopy(schemas), strict=False, try_superset_value_map=True)
        except ValueError as error:
            return str(error)
        return ""

    why = unify("rows", [table.rows_schema for table in tables])
    if not why:
        return
    logger.info("Merge refused: the tables' schemas can't be made one (%s)", why)
    # Every table has the first's columns: tables whose columns differ are refused before this.
    columns = list(tables[0].rows_schema.values)
    differ = [column for column in columns if unify(column, [table.rows_schema.values[column] for table in tables])]
    msg = "Choose tables whose columns hold the same kinds of values"
    if differ:
        msg += ". These differ: " + _first_few(differ)
    raise RequestProblems.one(msg, TABLES, facts=found)


def _columns_differ(lacking: list[tuple[str, list[int]]]) -> str:
    """The refusal for tables whose columns differ: the first columns some table lacks, with the tables that lack
    them, and how many more."""
    return "Choose tables with the same columns. These are not in every table: " + _first_few([
        f"{column} (not in table {', '.join(str(position) for position in positions)})" for column, positions in lacking
    ])


def _first_few(names: list[str]) -> str:
    """The first ``NAMED_COLUMNS`` of ``names``, and how many more."""
    more = len(names) - NAMED_COLUMNS
    return ", ".join(names[:NAMED_COLUMNS]) + (f", and {more} more" if more > 0 else "")
