# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""A merge's plan: the tables opened, where their rows go, the table that makes, and what to say of it.

The check and the job plan the same way (:func:`plan_merge`); the check answers with the plan's facts, the job makes
its table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.request import RequestProblems
from tlc_plugin_sdk.shared.tables import open_table

from tlc_plugin_merger.request import MergedTable, MergeRequest, table_name_of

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
            # The names of the columns are the same (the plan saw to it); what they hold is not.
            if "incompatible schemas" in str(error):
                logger.warning("Merge refused: incompatible schemas (%s)", error)
                ctx.fail(
                    "The tables' columns have the same names but hold different kinds of values: "
                    "choose tables with the same columns"
                )
            logger.exception("Merge failed")
            ctx.fail("The tables could not be merged: try again, and see the Compute Service's log if it fails again")
        made = MergedTable(name=table_name_of(str(merged.url)), url=str(merged.url), rows=sum(self.rows))
        logger.info("Merged %d tables -> %s", len(self.tables), merged.url)
        return made

    def message(self, made: MergedTable, stopped: bool) -> str:
        """The job's sentence: what was merged into what; a merge stopped too late says so."""
        if stopped:
            return f"The merge finished before it could be stopped: '{made.name}' was written."
        return f"Merged {len(self.tables)} tables into '{made.name}': {made.rows} rows."


def plan_merge(request: MergeRequest) -> Plan:
    """Open the tables of ``request`` and decide where their rows go.

    Raises:
        RequestProblems: When a table can't be opened, the tables' columns differ, or the first table is in no
            project's dataset.

    """
    urls = request.table_urls
    tables = []
    for index, url in enumerate(urls):
        try:
            tables.append(open_table(url, TABLES))
        except RequestProblems:
            msg = f"Table {index + 1} ({table_name_of(url)}) can't be opened: remove it, or choose a table that exists"
            raise RequestProblems.one(msg, TABLES) from None
    columns = [set(table.columns) for table in tables]
    differing = sorted(set.union(*columns) - set.intersection(*columns))
    if differing:
        raise RequestProblems.one(_columns_differ(differing, columns), TABLES)
    first = tables[0]
    project, dataset = first.project_name, request.dataset_name or first.dataset_name
    if not project or not dataset:
        msg = "The first table is in no project's dataset: put a table that is in one first"
        raise RequestProblems.one(msg, TABLES)
    return Plan(
        tables=tables,
        rows=[len(table) for table in tables],
        columns=len(columns[0]),
        project=project,
        dataset=dataset,
        name=request.output_name(),
    )


def _columns_differ(differing: list[str], columns: list[set[str]]) -> str:
    """The refusal for tables whose columns differ: each column some table lacks, and the tables that lack it."""
    named = [
        f"{column} (not in table {', '.join(str(i + 1) for i, has in enumerate(columns) if column not in has)})"
        for column in differing[:NAMED_COLUMNS]
    ]
    more = len(differing) - len(named)
    return (
        "Choose tables with the same columns. These are not in every table: "
        + ", ".join(named)
        + (f", and {more} more" if more else "")
    )
