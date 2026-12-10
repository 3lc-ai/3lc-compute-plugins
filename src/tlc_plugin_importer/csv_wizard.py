# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The CSV / Excel wizard's side of an import: the uploaded file as columns, and the table made of the chosen ones."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import JobFailed

from tlc_plugin_importer.formats import Target, failure_sentence, machine_name

if TYPE_CHECKING:
    from tlc_plugin_sdk.job_context import JobContext

    from tlc_plugin_importer.request import ImportRequest

logger = logging.getLogger(__name__)

MAX_PREVIEW_ROWS = 50
MAX_UNIQUE_VALUES = 200
#: How many uploaded files the worker holds; the oldest goes when another arrives.
MAX_HELD_UPLOADS = 10

# Characters forbidden in tlc MapElement names
_INVALID_LABEL_CHARS = str.maketrans(dict.fromkeys(r"""<>\|.:"'?*&""", "_"))


def _sanitize_label(s: str) -> str:
    """Strip characters that tlc MapElement names do not allow."""
    return s.translate(_INVALID_LABEL_CHARS)


def _read_spreadsheet(file_bytes: bytes, filename: str) -> tuple[list[str], list[list[Any]]]:
    """Read a CSV or Excel file and return (headers, rows).

    Each row is a list of raw string/numeric values.
    """
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xls"):
        try:
            import openpyxl

            wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
            ws = wb.active
            if ws is None:
                return [], []
            rows_iter = ws.iter_rows(values_only=True)
            header_row = next(rows_iter, None)
            if header_row is None:
                return [], []
            headers = [str(h or f"col_{i}") for i, h in enumerate(header_row)]
            data_rows = []
            for row in rows_iter:
                data_rows.append(list(row))
            wb.close()
            return headers, data_rows
        except ImportError:
            msg = "openpyxl is required to read Excel files. Install with: pip install openpyxl"
            raise ValueError(msg)
    else:
        # CSV
        text = file_bytes.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text))
        header_row = next(reader, None)
        if header_row is None:
            return [], []
        headers = [h.strip() or f"col_{i}" for i, h in enumerate(header_row)]
        data_rows = []
        for row in reader:
            data_rows.append(list(row))
        return headers, data_rows


def _infer_column_type(values: list[Any]) -> str:
    """Infer column type from values: 'float', 'int', or 'string'."""
    has_float = False
    has_int = False
    for v in values:
        if v is None or (isinstance(v, str) and v.strip() == ""):
            continue
        if isinstance(v, float):
            has_float = True
        elif isinstance(v, int) and not isinstance(v, bool):
            has_int = True
        elif isinstance(v, str):
            s = v.strip()
            try:
                float(s)
                if "." in s:
                    has_float = True
                else:
                    has_int = True
            except ValueError:
                return "string"
        else:
            return "string"
    if has_float:
        return "float"
    if has_int:
        return "int"
    return "string"


def _unique_values(values: list[Any]) -> list[str]:
    """The column's distinct non-empty values as text, sorted."""
    return sorted({str(v).strip() for v in values if v is not None and str(v).strip()})


def _parse_csv_file(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Parse a CSV/Excel file and return column metadata + preview data."""
    headers, rows = _read_spreadsheet(file_bytes, filename)
    if not headers:
        return {"error": "No data found in file", "columns": [], "preview": [], "total_rows": 0}

    # Build column-wise value lists
    col_values: dict[int, list[Any]] = {i: [] for i in range(len(headers))}
    for row in rows:
        for i in range(len(headers)):
            val = row[i] if i < len(row) else None
            col_values[i].append(val)

    columns = []
    for i, header in enumerate(headers):
        dtype = _infer_column_type(col_values[i])
        uniques = _unique_values(col_values[i])
        columns.append({
            "index": i,
            "name": header,
            "inferred_type": dtype,
            "unique_count": len(uniques),
            "unique_values": uniques[:MAX_UNIQUE_VALUES],
            "sample_values": [str(v) if v is not None else "" for v in col_values[i][:5]],
        })

    # Preview rows (first N)
    preview = []
    for row in rows[:MAX_PREVIEW_ROWS]:
        preview.append([str(v) if v is not None else "" for v in row])

    return {
        "columns": columns,
        "preview": preview,
        "headers": headers,
        "total_rows": len(rows),
    }


#: The uploaded files this worker holds, by the session id ``/csv/parse`` answered with.
_parsed_csv_files: dict[str, dict[str, Any]] = {}


def _detect_common_folder(paths: list[str]) -> str:
    """Find the longest common directory prefix of a list of file paths."""
    if not paths:
        return ""
    import os

    dirs = [os.path.dirname(p) for p in paths if p and ("/" in p or "\\" in p)]
    if not dirs:
        return ""
    common = os.path.commonpath(dirs) if len(dirs) > 1 else dirs[0]
    return common


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _int(value: Any) -> int:
    """A cell as a whole number; an empty cell, or one that is not a number, is 0."""
    try:
        return int(float(_text(value))) if _text(value) else 0
    except (ValueError, TypeError):
        return 0


def _float(value: Any) -> float:
    """A cell as a number; an empty cell, or one that is not a number, is 0."""
    try:
        return float(_text(value)) if _text(value) else 0.0
    except (ValueError, TypeError):
        return 0.0


def _csv_column(tlc: Any, config: dict[str, Any], cells: list[Any]) -> tuple[Any, list[Any]]:
    """One chosen column of the file as the table holds it: its schema and its values, a value per row."""
    kind = config.get("type", "string")
    categorical = config.get("categorical", False)
    if kind == "image_url":
        return tlc.schemas.ImageSchema(sample_type="url"), [_text(cell) for cell in cells]
    if categorical and kind == "string":
        # The classes are the column's distinct texts in order; an empty cell gets the first.
        names = sorted({_text(cell) for cell in cells} - {""})
        index = {name: position for position, name in enumerate(names)}
        schema = tlc.schemas.CategoricalLabelSchema(classes=[_sanitize_label(name) for name in names])
        return schema, [index.get(_text(cell), 0) for cell in cells]
    if categorical and kind == "int":
        values = [_int(cell) for cell in cells]
        labels = config.get("labels", {})
        # Keyed by the value: the rows hold the column's own integers, which need not start at 0.
        classes = {value: _sanitize_label(labels.get(str(value), f"class_{value}")) for value in sorted(set(values))}
        return tlc.schemas.CategoricalLabelSchema(classes=classes), values
    if kind == "float":
        return tlc.schemas.Float32Schema(), [_float(cell) for cell in cells]
    if kind == "int":
        return tlc.schemas.Int32Schema(), [_int(cell) for cell in cells]
    return tlc.schemas.StringSchema(), [_text(cell) for cell in cells]


def _csv_columns(
    tlc: Any, selected_columns: list[dict[str, Any]], csv_rows: list[list[Any]]
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """The chosen columns' schemas and values, by column name."""
    schemas: dict[str, Any] = {}
    values: dict[str, list[Any]] = {}
    for config in selected_columns:
        index = config["index"]
        cells = [row[index] if index < len(row) else None for row in csv_rows]
        schemas[config["name"]], values[config["name"]] = _csv_column(tlc, config, cells)
    return schemas, values


def _make_new(
    ctx: JobContext, request: ImportRequest, upload: dict[str, Any], project: str, dataset: str
) -> dict[str, Any]:
    """A new table of the chosen columns. Its images are referred to through the project's alias, never copied."""
    import tlc

    from tlc_plugin_importer.plan import register_alias, unregister_primary_alias

    _headers, csv_rows = _read_spreadsheet(upload["bytes"], upload["filename"])
    if not csv_rows:
        ctx.fail("No data rows found in the file: upload one with a row under its header")
    columns = request.selected_columns
    col_schemas, col_values = _csv_columns(tlc, columns, csv_rows)
    table_name = request.table_name or "initial"

    # The alias covers the folder the first image column's paths share.
    alias_result = None
    image_columns = [column for column in columns if column.get("type") == "image_url"]
    if image_columns:
        index = image_columns[0]["index"]
        image_folder = _detect_common_folder([_text(row[index]) for row in csv_rows if index < len(row) and row[index]])
        if image_folder:
            alias_result = register_alias(ctx, request, project, image_folder)
    try:
        writer = tlc.TableWriter(
            table_name=table_name,
            dataset_name=dataset,
            project_name=project,
            root_url=ctx.project_root_url or None,
            description=request.description,
            schema=col_schemas,
        )
        for row_index in range(len(csv_rows)):
            writer.add_row({name: values[row_index] for name, values in col_values.items()})
        table = writer.finalize()
    finally:
        unregister_primary_alias(alias_result)
    return {
        "message": f"Created table '{table_name}' with {len(csv_rows)} rows and {len(columns)} column(s).",
        "table_url": str(table.url),
        "project": project,
        "dataset": dataset,
        "table": table_name,
        "rows": len(csv_rows),
    }


def _make_extended(request: ImportRequest, upload: dict[str, Any]) -> dict[str, Any]:
    """A table that adds the chosen columns to the rows of ``table_url``."""
    import tlc

    source_table = tlc.Table.from_url(request.table_url)
    source_row_count = source_table.row_count

    # The project, dataset and table of the source, from its URL.
    url_parts = str(source_table.url).replace("\\", "/").split("/")
    _src_project = _src_dataset = _src_table_name = source_table.name
    for i, part in enumerate(url_parts):
        if part == "projects" and i + 1 < len(url_parts):
            _src_project = url_parts[i + 1]
        elif part == "datasets" and i + 1 < len(url_parts):
            _src_dataset = url_parts[i + 1]
            if _src_project == source_table.name and i >= 1:
                _src_project = url_parts[i - 1]
        elif part == "tables" and i + 1 < len(url_parts):
            _src_table_name = url_parts[i + 1]

    headers, csv_rows = _read_spreadsheet(upload["bytes"], upload["filename"])
    # The file's rows are cut, or filled with empty ones, to the table's.
    if len(csv_rows) > source_row_count:
        csv_rows = csv_rows[:source_row_count]
    else:
        csv_rows.extend([[None] * len(headers) for _ in range(source_row_count - len(csv_rows))])

    new_schemas, new_col_data = _csv_columns(tlc, request.selected_columns, csv_rows)

    from tlc._core.objects.tables.from_table.edited_table import EditedTable

    edits: dict[str, Any] = {}
    for column, values in new_col_data.items():
        runs_and_values: list[Any] = []
        for row_idx, val in enumerate(values):
            runs_and_values.append([row_idx])
            runs_and_values.append(val)
        edits[column] = {"runs_and_values": runs_and_values}

    output_table_name = request.output_table_name or "extended"
    base_url = str(source_table.url).rsplit("/", 1)[0]
    new_table = EditedTable(
        input_table_url=source_table,
        override_table_rows_schema={"values": new_schemas},
        edits=edits,
        description=request.description or f"Extended from {_src_table_name}",
        url=tlc.Url(f"{base_url}/{output_table_name}"),
    )
    new_table.ensure_fully_defined()
    return {
        "message": (
            f"Created table '{output_table_name}' with {source_row_count} rows "
            f"and {len(request.selected_columns)} new column(s)."
        ),
        "table_url": str(new_table.url),
        "project": _src_project,
        "dataset": _src_dataset,
        "table": output_table_name,
        "rows": source_row_count,
    }


def run_csv_import(ctx: JobContext, project: str) -> None:
    """Make the wizard's table from the file it uploaded, and report it.

    An isolated job gets the uploaded bytes through the worker's private handoff (``prepare_job``); otherwise they
    are read from this process's own store. Either way the upload stays on the machine it was parsed on.

    Raises:
        JobFailed: The upload is not held here (a node run, or a restarted worker), no column is chosen, or a
            name is missing.

    """
    from tlc_plugin_importer.request import ImportedTable

    request: ImportRequest = ctx.request
    upload = ctx.params.pop("_csv_upload", None) or _parsed_csv_files.get(request.session_id)
    if not upload:
        # The parsed upload lives in the memory of the worker that answered /csv/parse: the one on the
        # compute-service host. A node's worker never has it, and a restarted worker lost it.
        ctx.fail(
            f"The uploaded file is not held by the importer on {machine_name()}. An uploaded CSV or Excel "
            "file stays with the worker on the computer it was uploaded to, until that worker restarts, so a "
            'CSV import cannot run on a GPU node. Set "Run on" to this computer, upload the file again and '
            "import."
        )
    if not request.selected_columns:
        ctx.fail("No columns selected: tick at least one column")
    ctx.progress(percent=-1, label="Importing CSV…", timing={"step_label": "import"})
    if request.mode == "extend_existing" and not request.table_url:
        ctx.fail("Give the table to add the columns to")
    if request.mode == "create_new" and not (project and request.dataset_name):
        ctx.fail("Project name and dataset name are required.")
    try:
        if request.mode == "extend_existing":
            made = _make_extended(request, upload)
        else:
            made = _make_new(ctx, request, upload, project, request.dataset_name)
    except JobFailed:
        raise
    except Exception as error:
        logger.exception("The CSV / Excel import of %s failed", upload["filename"])
        table = request.output_table_name or request.table_name or "initial"
        target = Target(project, request.dataset_name, table, request.description, None)
        ctx.fail(failure_sentence(error, target, request.table_url or upload["filename"]))
    _parsed_csv_files.pop(request.session_id, None)
    table = ImportedTable(
        split="", dataset=made["dataset"], name=made["table"], url=made["table_url"], rows=made["rows"]
    )
    ctx.output("tables", [table])
    ctx.result(table.url)
    # The wizard draws its result from these: the project and dataset of an extended table are in no field.
    ctx.metric("rows", table.rows)
    ctx.metric("project", made["project"])
    ctx.metric("dataset", table.dataset)
    ctx.progress(percent=100, label=made["message"])
    ctx.output("summary", {"message": made["message"], "details": {"project": made["project"], "rows": table.rows}})
