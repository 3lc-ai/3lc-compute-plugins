# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""An export's plan: the table opened, the file or folder it writes, and what to say of it.

The check and the job plan the same way (:func:`plan_export`); the check answers with the plan's facts, the job writes
(:meth:`Plan.make`) and says what it wrote (:meth:`Plan.message`).
"""

from __future__ import annotations

import csv
import json
import logging
import platform
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.request import TRY_AGAIN, Checked, RequestProblems
from tlc_plugin_sdk.shared.tables import open_table
from tlc_plugin_sdk.shared.url_utils import get_url_column_names, is_url, join_path_or_url, name_of
from tlc_plugin_sdk.words import count

from tlc_plugin_exporter.request import FORMATS, Exported, ExportRequest

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tlc_plugin_sdk import JobContext

logger = logging.getLogger(__name__)

#: The formats that write the table's columns, one line per row.
TABULAR = frozenset({"csv", "xlsx"})
#: The formats tlc writes, from the table's annotations.
ANNOTATED = frozenset({"yolo", "coco"})
#: What each separator choice writes.
SEPARATORS = {",": ",", ";": ";", "tab": "\t"}
#: The longest text an Excel cell holds; a longer value is cut to it.
EXCEL_CELL_MAX = 32767
#: How many of the table's columns a refusal about a column names.
NAMED_COLUMNS = 20
#: A name that looks like a file's, which a YOLO export (a folder) refuses as one: `x.csv`, where `v1.5-yolo` is a
#: folder whose name has a dot.
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,6}$")
#: The facts of the target: what is written, the folders a YOLO export writes in it, and whether the file is uploaded
#: once written (a CSV or Excel file for a bucket).
WRITES, FOLDERS, UPLOADED = "writes", "folders", "uploaded after writing"


def suggested_stem(project: str, dataset: str, table: str) -> str:
    """The name an export suggests, without its extension, from the table's project, dataset and name.

    ``TestCoco`` / ``TestCoco`` / ``train`` gives ``TestCoco-train``; ``boulder_detection`` / ``train`` /
    ``initial`` gives ``boulder_detection-train``. The parts are joined with ``-``; a part equal to the one
    before it is dropped, as is a table called ``initial`` (what most tables start as, which says nothing
    once the dataset is named); characters outside ``[A-Za-z0-9._-]`` become ``_``. Empty when nothing is
    known.
    """
    parts: list[str] = []
    for part in (project, dataset, table):
        part = (part or "").strip()
        if part and not (parts and part == parts[-1]):
            parts.append(part)
    if len(parts) > 1 and parts[-1] == "initial":
        parts.pop()
    return _file_safe("-".join(parts))


def _file_safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def suggested_name(project: str, dataset: str, table: str, format_name: str) -> str:
    """The name the output chooser starts with: the stem and the format's extension. A YOLO export writes one
    folder per project, ``<project>-yolo``, so that the train and val tables export into one dataset; its name has
    no dot, which tlc would read as a file's extension."""
    stem = suggested_stem(project, dataset, table) or "export"
    if format_name == "yolo":
        return (_file_safe(project.strip()) or stem).replace(".", "_") + "-yolo"
    return stem + FORMATS[format_name].extension


def _classify_column_type(schema: Any, col_name: str = "") -> str:
    """Classify a column schema into a human-readable type string."""
    try:
        schema_json = json.loads(schema.to_json()) if hasattr(schema, "to_json") else {}
    except Exception:
        schema_json = {}

    # Flatten: schema has value.type for simple, values.* for complex
    full_str = json.dumps(schema_json).lower()
    value = schema_json.get("value", {})
    value_type = str(value.get("type", "")).lower() if isinstance(value, dict) else ""
    string_role = str(value.get("string_role", "")).lower() if isinstance(value, dict) else ""
    has_values = "values" in schema_json  # complex nested type (bbs, segmentation)

    # Prefer the live schema object: to_json() omits default-valued fields, and
    # float32 is the default scalar type, so the serialized form carries no
    # value.type for the most common numeric columns.
    try:
        value_obj = getattr(schema, "value", None)
        if value_obj is not None:
            value_type = str(getattr(value_obj, "type", "") or value_type).lower()
            string_role = str(getattr(value_obj, "string_role", "") or string_role).lower()
    except Exception:
        pass

    # Image columns (string_role contains "image")
    if "image" in string_role:
        return "image"
    # Bounding boxes (nested with bb_list)
    if has_values and ("bb_list" in full_str or "bounding_box" in full_str):
        return "bbox"
    # Segmentation (nested with rles or segmentation)
    if has_values and ("rle" in full_str or "segmentation" in full_str):
        return "segmentation"
    # Embeddings (by column name convention)
    if "embedding" in col_name.lower():
        return "embedding"
    # Simple numeric types
    if value_type in ("int32", "int64", "float32", "float64", "double"):
        return "number"
    # String
    if value_type == "string":
        return "string"
    # Boolean
    if value_type in ("bool", "boolean"):
        return "boolean"
    # Complex nested (has values dict but didn't match above)
    if has_values:
        return "complex"
    return "other"


def _serialize_value(value: Any, *, is_url: bool = False) -> Any:
    """A cell's value as a CSV or Excel file holds it.

    Simple types pass through. Complex types (dict, list) become JSON strings. Bytes are hex-encoded. URL-column
    values (``is_url``) have alias tokens like ``<PYRO_IMAGES>/a.jpg`` expanded to absolute paths: the alias form is
    3LC's own, and other tools can't read it.
    """
    if value is None:
        return ""
    if is_url and isinstance(value, str) and value:
        import tlc

        return tlc.Url(value).expand_aliases(allow_unexpanded=True).to_str()
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)
    return str(value)


def _bucket_root(value: str) -> bool:
    """Whether ``value`` is a bucket itself (``s3://my.bucket``), which is a folder even when its name has a dot."""
    return is_url(value) and value.rstrip("/").count("/") <= 2


def _target(output: str, format_name: str) -> str:
    """What an export to ``output`` writes: the file named, or the format's file in the folder named; for YOLO,
    the folder."""
    spec = FORMATS[format_name]
    if not spec.file:
        return output
    if not _bucket_root(output) and name_of(output).lower().endswith(spec.extension):
        return output
    return join_path_or_url(output, spec.file)


@dataclass
class Plan:
    """An export: the table, the file (or YOLO's folder) it writes, the columns it writes, and what the page draws."""

    request: ExportRequest
    table: Any
    target: str
    columns: list[str] = field(default_factory=list)
    drawn: dict[str, Any] = field(default_factory=dict)

    @property
    def uploaded(self) -> bool:
        """Whether the export is written on this machine, then uploaded: a CSV or Excel file for a bucket. tlc
        writes a COCO file or a YOLO dataset where it is asked to, in a bucket too."""
        return self.request.format in TABULAR and is_url(self.target)

    def checked(self) -> Checked:
        """What the check answers: the facts, and the table's columns and the name the page suggests."""
        return Checked(facts=self.facts(), page=self.drawn)

    def facts(self) -> dict[str, Any]:
        """What a person reads of the export: the table's rows, and what is written."""
        facts: dict[str, Any] = {"rows": len(self.table)}
        if not self.target:
            return facts
        facts[WRITES] = self.target
        if self.request.format == "yolo":
            split = self.request.split
            images = [f"images/{split}"] if self.request.image_strategy != "ignore" else []
            facts[FOLDERS] = [*images, f"labels/{split}"]
        if self.uploaded:
            facts[UPLOADED] = True
        return facts

    def make(self, ctx: JobContext) -> Exported | None:
        """Write the export; ``None`` when a stop came before a file for a bucket was uploaded.

        While the target is being written, the job's summary says it may hold part of the export, for a job that
        stops or fails then.
        """
        name = self.request.format
        ctx.progress(percent=-1, label=f"Exporting to {FORMATS[name].label}")
        if name in ANNOTATED:
            self._may_hold_part(ctx)
            self._export_with_tlc(ctx)
            return Exported(format=name)
        if not self.uploaded:
            self._may_hold_part(ctx)
            return Exported(format=name, rows=self._write_rows(ctx, Path(self.target)))
        with tempfile.TemporaryDirectory(prefix="tlc-export-") as scratch:
            local = Path(scratch) / name_of(self.target)
            rows = self._write_rows(ctx, local)
            if ctx.cancelled:
                return None
            self._upload(ctx, local)
        return Exported(format=name, rows=rows)

    def summary(self, made: Exported, stopped: bool = False) -> dict[str, Any]:
        """The job's summary: what was written, and the table's rows; one stopped too late says so. Where it was
        written is the ``path`` output, which the job card shows with Copy."""
        if made.rows is not None:
            message = f"Exported {count(made.rows, 'row')} and {count(len(self.columns), 'column')}."
        elif self.request.format == "yolo":
            message = f"Exported the table as the YOLO {self.request.split} split."
        else:
            message = "Exported the table as COCO."
        if stopped:
            message = f"The export finished before it could be stopped. {message}"
        return {"message": message, "details": {"table rows": len(self.table)}}

    def _may_hold_part(self, ctx: JobContext) -> None:
        message = f"The export ended before it finished: {self.target} may hold part of it."
        ctx.output("summary", {"message": message, "details": {}})

    def _export_with_tlc(self, ctx: JobContext) -> None:
        """Have tlc write the COCO file or the YOLO dataset, replacing a YOLO split the folder holds. A failure ends
        the job with a sentence."""
        request = self.request
        options: dict[str, Any] = {}
        if request.format == "yolo":
            options = {"split": request.split, "image_strategy": request.image_strategy, "if_exists": "overwrite"}
        try:
            if request.format == "coco" and not is_url(self.target):
                Path(self.target).parent.mkdir(parents=True, exist_ok=True)
            self.table.export(
                output_url=self.target, format=request.format, weight_threshold=request.weight_threshold, **options
            )
        except ValueError as error:
            # tlc refuses an export it can't make with the reason (a YOLO split whose classes differ from the
            # folder's names them), which the person can act on.
            logger.exception("Exporting %s to %s failed", request.table_url, self.target)
            label = FORMATS[request.format].label
            ctx.fail(f"The table could not be exported as {label} to {self.target}: {str(error).strip() or TRY_AGAIN}")
        except Exception as error:
            logger.exception("Exporting %s to %s failed", request.table_url, self.target)
            ctx.fail(f"The export could not be written to {self.target}: {self._why(error)}")

    def _why(self, error: Exception) -> str:
        """What a failed write says after its sentence: what to change when a place it writes refuses it or isn't
        there, which fails the same way each time; for any other error, to try again. A YOLO export that copies the
        images reads them too, so its sentence names them beside the output."""
        images = self.request.format == "yolo" and self.request.image_strategy == "copy"
        if isinstance(error, PermissionError):
            also = ", and check that it may read the table's images" if images else ""
            return f"access was refused; choose an output the machine the export runs on may write to{also}"
        if isinstance(error, FileNotFoundError):
            if images:
                return (
                    "an image of the table, or the output's bucket or folder, isn't there; check the table's images, "
                    "or choose another output"
                )
            return "the output's bucket or folder isn't there; choose another output"
        return TRY_AGAIN

    def _write_rows(self, ctx: JobContext, path: Path) -> int:
        """Write the CSV or Excel file at ``path``, on this machine; the rows written. A failure ends the job."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return self._write_csv(path) if self.request.format == "csv" else self._write_xlsx(path)
        except Exception as error:
            logger.exception("Exporting %s to %s failed", self.request.table_url, path)
            ctx.fail(f"The export could not be written to {self.target}: {self._why(error)}")

    def _rows(self) -> Iterator[list[Any]]:
        """The rows a CSV or Excel export writes: each weighted at the threshold or above, its chosen columns."""
        url_columns = set(get_url_column_names(self.table))
        weights = self.table.weights_column_name
        threshold = self.request.weight_threshold
        for row in self.table.table_rows:
            if threshold > 0 and weights and row.get(weights, 1.0) < threshold:
                continue
            yield [_serialize_value(row.get(column), is_url=column in url_columns) for column in self.columns]

    def _write_csv(self, path: Path) -> int:
        written = 0
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, delimiter=SEPARATORS[self.request.separator], lineterminator="\n")
            writer.writerow(self.columns)
            for row in self._rows():
                writer.writerow(row)
                written += 1
        return written

    def _write_xlsx(self, path: Path) -> int:
        from openpyxl import Workbook
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

        def cell(value: Any) -> Any:
            # Excel holds no control characters but tab and line breaks, and a cell holds 32767 characters at most.
            return ILLEGAL_CHARACTERS_RE.sub("", value)[:EXCEL_CELL_MAX] if isinstance(value, str) else value

        book = Workbook()
        sheet = book.active
        sheet.title = "Export"
        sheet.append([cell(column) for column in self.columns])
        written = 0
        for row in self._rows():
            sheet.append([cell(value) for value in row])
            written += 1
        book.save(str(path))
        return written

    def _upload(self, ctx: JobContext, local: Path) -> None:
        """Upload the file written at ``local`` to the target, replacing what is there. A failure ends the job."""
        import tlc

        ctx.progress(percent=-1, label="Uploading the export…")
        try:
            tlc.Url(self.target).write_bytes(local.read_bytes())
        except Exception as error:
            logger.exception("Uploading %s to %s failed", local, self.target)
            ctx.fail(f"The export could not be uploaded to {self.target}: {self._why(error)}")


def plan_export(request: ExportRequest) -> Plan:
    """Open the table of ``request`` and decide what the export writes where.

    Every refusal after the table is open carries what the page draws of it (``table columns`` for CSV and Excel,
    and ``suggested name``), so the page can draw them while its form is unfinished.

    Raises:
        RequestProblems: When the table can't be opened or can't be exported so, a column isn't in it, the output is
            missing, or a YOLO output is one tlc's YOLO export refuses.

    """
    table = open_table(request.table_url)
    name = request.format
    columns = list(table.columns)
    drawn: dict[str, Any] = {}
    if name in TABULAR:
        # The list the page ticks, in the table's order (a list: a page reads an object's keys that look like numbers,
        # "2023", first); every column but the embeddings starts ticked.
        schemas = table.rows_schema.values
        kinds = {column: _classify_column_type(schemas[column], column) for column in columns}
        drawn["table columns"] = [
            {"name": column, "kind": kinds[column], "ticked": kinds[column] != "embedding"} for column in columns
        ]
    drawn["suggested name"] = suggested_name(
        table.project_name or "", getattr(table, "dataset_name", "") or "", table.name or "", name
    )
    _refuse_what_tlc_cant_export(table, name, drawn)
    if name in TABULAR:
        _refuse_columns_not_in(columns, request.columns, drawn)
    output = request.output_path
    if name == "yolo" and output:
        _refuse_what_yolo_cant_write(request, table, drawn)
    chosen = (request.columns or columns) if name in TABULAR else []
    target = _target(output, name) if output else ""
    return Plan(request=request, table=table, target=target, columns=chosen, drawn=drawn)


def _refuse_what_tlc_cant_export(table: Any, format_name: str, drawn: dict[str, Any]) -> None:
    """Refuse a YOLO or COCO export of a table tlc can't export so, asking tlc's own exporter.

    The exporter is asked about a target of its own kind (a folder, a ``.json`` file), so that only the table decides.
    """
    if format_name not in ANNOTATED:
        return
    from tlc import Url
    from tlc.export import ExporterRegistry

    exporter = ExporterRegistry.get_exporter_for_format(format_name)
    if exporter is None:
        return
    label = FORMATS[format_name].label
    try:
        exportable = exporter.can_export(table, Url("export" + FORMATS[format_name].extension))
    except ValueError as error:
        logger.info("%s can't tell which annotation column to export: %s", label, error)
        msg = f"The table has more than one annotation column, and a {label} export writes one: choose CSV or Excel"
        raise RequestProblems.one(msg, "format", page=drawn) from None
    except Exception:
        logger.warning("Could not ask tlc whether the table can be exported as %s", label, exc_info=True)
        return
    if not exportable:
        msg = f"The table has no boxes, segmentation or keypoints to export as {label}: choose CSV or Excel"
        raise RequestProblems.one(msg, "format", page=drawn)


def _refuse_what_yolo_cant_write(request: ExportRequest, table: Any, drawn: dict[str, Any]) -> None:
    """Refuse a YOLO output tlc's YOLO export refuses: a file, a folder whose name has a dot (an extension, to tlc:
    ``v1.5-yolo``, a bucket ``s3://my.bucket``), and symlinks it can't make: in a bucket, on Windows, or to images
    that are not on the machine the export runs on."""
    from tlc import Url

    output = request.output_path
    if _EXTENSION.search(name_of(output)) and not _bucket_root(output):
        msg = "A YOLO export writes a folder: choose a folder, not a file"
        raise RequestProblems.one(msg, "output_path", page=drawn)
    if Url(output).extension:
        msg = "A YOLO export writes to a folder whose name has no dot: choose another folder"
        raise RequestProblems.one(msg, "output_path", page=drawn)
    if request.image_strategy == "symlink" and is_url(output):
        msg = "Symlinks are made on the machine the export runs on, not in a bucket: choose copy or ignore"
        raise RequestProblems.one(msg, "image_strategy", page=drawn)
    if request.image_strategy == "symlink":
        _refuse_symlinks_tlc_refuses(table, output, drawn)


def _refuse_symlinks_tlc_refuses(table: Any, output: str, drawn: dict[str, Any]) -> None:
    """Refuse symlinks where tlc's YOLO export refuses them, by tlc's own rule: on Windows, and to images that are not
    on the machine the export runs on.

    The check asks on the Compute Service's machine, and the job again where it runs before it writes anything, so a
    job on a node is refused there when that machine can't make them.
    """
    from tlc import Url
    from tlc.constants import IMAGE
    from tlc.export.exporters.yolo import YoloExporter

    try:
        # The column the export reads the images from: tlc's own, as the export names none. tlc's `register_exporter`
        # types the class it decorates as `type[Exporter]`, which has no such method.
        YoloExporter._validate_symlink_requirements(Url(output), table, IMAGE)  # ty: ignore[missing-attribute]
    except ValueError as error:
        logger.info("tlc refuses symlinks to %s: %s", output, error)
        if platform.system() == "Windows":
            msg = "Symlinks can't be made on Windows: choose copy or ignore"
        else:
            msg = (
                "The table's images are in a bucket, and symlinks link to files on the machine the export runs on: "
                "choose copy or ignore"
            )
        raise RequestProblems.one(msg, "image_strategy", page=drawn) from None
    except Exception:
        # A table without tlc's image column, for one: the export says so itself.
        logger.warning("Could not ask tlc whether symlinks can be made to %s", output, exc_info=True)


def _refuse_columns_not_in(columns: list[str], chosen: list[str], drawn: dict[str, Any]) -> None:
    """Refuse chosen columns the table doesn't have, naming the table's own."""
    missing = [column for column in chosen if column not in columns]
    if not missing:
        return
    more = len(columns) - NAMED_COLUMNS
    named = ", ".join(columns[:NAMED_COLUMNS]) + (f" and {more} more" if more > 0 else "")
    which = f"column {missing[0]}" if len(missing) == 1 else "columns " + ", ".join(missing)
    msg = f"The table has no {which}; its columns are {named}"
    raise RequestProblems.one(msg, "columns", page=drawn)
