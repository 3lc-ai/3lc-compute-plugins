# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""An import's plan: the tables it makes and from what, the folder its alias covers, and what to say of it.

The check and the job plan the same way (:func:`plan_import`); the check answers with the plan's facts, the job
makes its tables.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import JobFailed
from tlc_plugin_sdk.request import RequestProblems
from tlc_plugin_sdk.shared import url_utils as pu

from tlc_plugin_importer import formats
from tlc_plugin_importer.request import REQUIRED_SOURCES, ImportedTable, ImportRequest

if TYPE_CHECKING:
    from tlc_plugin_sdk import JobContext

logger = logging.getLogger(__name__)

#: The name a person knows each source field by, in a refusal about it.
SOURCE_LABELS = {
    "dataset_yaml": "Dataset YAML",
    "annotations_file": "Annotations Path",
    "image_folder": "Images Folder",
    "folder_path": "Folder Path",
    "csv_path": "CSV File",
}
#: The source the check lists the splits of, per format that has splits.
_LISTED = {"yolo": "dataset_yaml", "coco": "annotations_file"}
_COCO_LAYOUTS = (
    "choose a .json file, a folder of .json files (like instances_train2017.json), or a folder whose train, val "
    "or test subfolders each hold _annotations.coco.json"
)


@dataclass
class Item:
    """One table of an import: its split, its dataset, and the call that makes it."""

    split: str
    dataset: str
    source: str  #: What it reads, for a sentence about a failure.
    make: Callable[[formats.Target], formats.Made]


@dataclass
class Plan:
    """An import: the tables it makes, in order, and the folder its alias covers."""

    request: ImportRequest
    items: list[Item] = field(default_factory=list)
    name: str = ""  #: The dataset's name, before a split is added: the one given, else the source's.
    alias_root: str = ""  #: The folder this run reads the images under: what the alias covers.
    found: dict[str, Any] = field(default_factory=dict)

    def facts(self) -> dict[str, Any]:
        """What the check answers: the datasets the import makes and where its images are, with what was found."""
        if not self.items:
            return {}
        return {
            "dataset name": self.name,
            "datasets": [item.dataset for item in self.items],
            "alias root": self.alias_root,
            **self.found,
        }

    def page(self) -> dict[str, Any]:
        """What only the page draws: the splits to tick (:func:`_splits_to_tick`)."""
        return _splits_to_tick(self.found)

    def run(self, ctx: JobContext, project: str) -> None:
        """Make the tables, reporting each as it lands; the first is what Open opens.

        A table that fails ends the import: the tables made before it stay reported, and the summary names them.
        A stop is taken between tables.
        """
        request, root_url = self.request, ctx.project_root_url or None
        made: list[ImportedTable] = []
        last: formats.Made | None = None
        for index, item in enumerate(self.items):
            if ctx.cancelled:
                break
            ctx.progress(
                percent=100 * index / len(self.items),
                label=f"Importing {item.dataset}"
                + (f" ({index + 1} of {len(self.items)})" if len(self.items) > 1 else ""),
            )
            target = formats.Target(
                project, item.dataset, request.table_name or "initial", request.description, root_url
            )
            try:
                last = item.make(target)
            except JobFailed as refused:
                self._summarise(ctx, project, made, last, failed=item)
                ctx.fail(str(refused))
            except Exception as error:
                logger.exception("Import of %s failed", item.dataset)
                self._summarise(ctx, project, made, last, failed=item)
                ctx.fail(formats.failure_sentence(error, target, item.source))
            made.append(
                ImportedTable(split=item.split, dataset=item.dataset, name=target.table, url=last.url, rows=last.rows)
            )
            ctx.output("tables", made)
            if len(made) == 1:
                ctx.result(made[0].url)
        self._summarise(ctx, project, made, last)

    def _summarise(
        self,
        ctx: JobContext,
        project: str,
        made: list[ImportedTable],
        last: formats.Made | None,
        failed: Item | None = None,
    ) -> None:
        """The job's sentence and its details: one table's own, or the datasets made; and what was left undone."""
        if not made or last is None:
            return
        rows = sum(table.rows for table in made)
        if len(self.items) == 1:
            message, details = (
                last.message,
                {"project": project, "dataset": made[0].dataset, "rows": rows, **last.details},
            )
        else:
            listed = ", ".join(f"{table.dataset} ({table.rows} rows)" for table in made)
            message = f"Imported {len(made)} of {len(self.items)} datasets into {project}: {listed}."
            if len(made) == len(self.items):
                message = f"Imported {len(made)} datasets into {project}: {listed}."
            elif failed is not None:
                message += f" {failed.dataset} failed."
            else:
                message += " The import was stopped."
            details = {"project": project, "datasets": len(made), "rows": rows}
        ctx.output("summary", {"message": message, "details": details})


def plan_import(request: ImportRequest) -> Plan:
    """Decide the tables ``request`` makes.

    A YOLO YAML and a COCO annotations path are read here, on the machine this runs on; a folder of images or a
    CSV is only named, and is looked for by the job (:func:`refuse_missing_sources`). The CSV / Excel wizard's
    import has no plan: its file is held by the worker.

    Raises:
        RequestProblems: When the YAML or the annotations can't be read or hold no split, or a split or
            annotation type asked for is not among those found. The refusal carries what was found.

    """
    return _PLANNERS[request.format](request)


def listed_here(request: ImportRequest) -> bool:
    """Whether the source whose splits are listed (a YOLO YAML, COCO annotations) is on this machine.

    The check runs on the Compute Service's host and the job where the import runs: a source on a node's own
    disk is not here, and is read by the job.
    """
    source = getattr(request, _LISTED.get(request.format, ""), "")
    return not source or pu.is_file(source) or pu.is_folder(source)


def _named(name: str) -> str:
    if not name:
        msg = "Give the dataset a name: the source has none to suggest"
        raise RequestProblems.one(msg, "dataset_name")
    return name


def _splits_to_tick(found: dict[str, Any]) -> dict[str, Any]:
    """The splits the page lists to tick, when there is a choice: those found, unless the source is one COCO file,
    which is one dataset."""
    return {"splits": found["splits"]} if found.get("splits") and "images folder" not in found else {}


def _chosen(request: ImportRequest, found: list[str], facts: dict[str, Any]) -> list[str]:
    """The splits to import: every one found, or those asked for, in the order found."""
    unknown = [split for split in request.splits if split not in found]
    if unknown:
        msg = f"Choose from the splits found: {', '.join(found)}"
        raise RequestProblems.one(msg, "splits", facts=facts, page=_splits_to_tick(facts))
    return [split for split in found if not request.splits or split in request.splits]


def _plan_yolo(request: ImportRequest) -> Plan:
    try:
        yolo = formats.read_yolo(request.dataset_yaml)
    except formats.NotYoloYaml as error:
        msg = f"The file can't be read as a YOLO dataset YAML: {error}; correct it, or choose another YAML file"
        raise RequestProblems.one(msg, "dataset_yaml") from None
    except Exception as error:
        logger.info("Could not read the YOLO YAML %s: %s", request.dataset_yaml, error)
        msg = (
            f"The file can't be read as a YOLO dataset YAML on {formats.machine_name()}: "
            "choose a YAML file that exists there"
        )
        raise RequestProblems.one(msg, "dataset_yaml") from None
    name = request.dataset_name or yolo.name
    found: dict[str, Any] = {
        "dataset name": name,
        "alias root": yolo.root,
        "splits": list(yolo.images),
        "classes": yolo.class_count,
        "class names": yolo.class_names,
    }
    if not yolo.images:
        msg = "The YAML lists no train, val or test split: choose one that does"
        raise RequestProblems.one(msg, "dataset_yaml", facts=found)
    splits = _chosen(request, list(yolo.images), found)
    name = _named(name)
    as_given = request.names_as_given and bool(request.dataset_name) and len(splits) == 1
    items = [
        Item(
            split,
            name if as_given else f"{name}_{split}",
            yolo.images[split],
            partial(formats.make_yolo, images_url=yolo.images[split], categories=yolo.categories, task=request.task),
        )
        for split in splits
    ]
    del found["dataset name"], found["alias root"]
    return Plan(request, items, name, yolo.root, found)


def _plan_coco(request: ImportRequest) -> Plan:
    scan: dict[str, Any]
    try:
        scan = formats.scan_coco(request.annotations_file)
    except Exception as error:
        scan = {"error": str(error)}
    if scan.get("error"):
        logger.info("No COCO annotations at %s: %s", request.annotations_file, scan["error"])
        msg = f"No COCO annotations were found here on {formats.machine_name()}: {_COCO_LAYOUTS}"
        raise RequestProblems.one(msg, "annotations_file")
    types = {entry["type"]: entry["splits"] for entry in scan["types"]}
    kind = request.annotation_type or scan["default_type"]
    found: dict[str, Any] = {"dataset name": request.dataset_name or scan["name"]}
    if types:
        found["annotation types"] = {name: len(splits) for name, splits in types.items()}
        found["annotation type"] = kind
        if kind not in types:
            msg = f"Choose from the annotation types found: {', '.join(types)}"
            raise RequestProblems.one(msg, "annotation_type", facts=found)
    entries = types[kind] if types else scan["splits"]
    # A split is known by its name; a file that names none, or shares one, by its own name.
    counts = Counter(entry["split"] for entry in entries)
    keys = [
        entry["split"] if entry["split"] and counts[entry["split"]] == 1 else pu.stem_of(entry["file"])
        for entry in entries
    ]
    found["splits"] = keys
    found["files"] = [
        pu.name_of(entry["file"]) + (f" → images/{pu.name_of(entry['images_hint'])}" if entry["images_hint"] else "")
        for entry in entries
    ]
    # A folder holding one annotations file, of one kind, is that file, as released versions took it.
    one = scan["single"] or (len(types) <= 1 and len(entries) == 1)
    if one:
        found["images folder"] = entries[0]["images_hint"]
    # One file's images are in the folder given, else the one found beside it; each file of a folder brings its
    # own, and the folder given serves those that bring none.
    found["takes an images folder"] = one or not all(entry["images_hint"] for entry in entries)
    chosen = _chosen(request, keys, found)
    name = _named(request.dataset_name or scan["name"])
    items, folders = [], []
    for key, entry in zip(keys, entries):
        if key not in chosen:
            continue
        hint, given = entry["images_hint"], request.image_folder
        images = (given or hint) if one else (hint or given)
        if not images:
            msg = f"Give the folder of the images: none was found beside {pu.name_of(entry['file'])}"
            raise RequestProblems.one(msg, "image_folder", facts=found, page=_splits_to_tick(found))
        if one:
            # One file's dataset is named as given; the name suggested for it carries its split.
            dataset = request.dataset_name or (f"{name}_{entry['split']}" if entry["split"] else name)
        else:
            dataset = f"{name}_{key}"
        folders.append(images)
        items.append(
            Item(
                key,
                dataset,
                entry["file"],
                partial(formats.make_coco, annotations_file=entry["file"], image_folder=images, task=request.task),
            )
        )
    del found["dataset name"]
    # The alias covers the folders the tables read their images from: one file's own, the folder above every
    # split's images when that holds them all, else the folder they share.
    covered = not one and all(_within(folder, scan["root"]) for folder in folders)
    return Plan(request, items, name, scan["root"] if covered else _covering(folders), found)


def _within(path: str, folder: str) -> bool:
    """Whether ``path`` is ``folder`` or a folder under it."""
    while path != folder:
        parent = pu.parent_of(path)
        if parent == path:
            return False
        path = parent
    return True


def _covering(folders: list[str]) -> str:
    """The deepest folder holding every one of ``folders``."""
    root = folders[0] if folders else ""
    while not all(_within(folder, root) for folder in folders):
        parent = pu.parent_of(root)
        if parent == root:
            break
        root = parent
    return root


def _plan_folder(request: ImportRequest) -> Plan:
    folder = request.folder_path
    name = _named(request.dataset_name or pu.name_of(folder))
    if request.format == "unlabeled":
        make = partial(formats.make_unlabeled, folder=folder, modality=request.modality)
    else:
        make = partial(formats.make_folder, folder=folder)
    return Plan(request, [Item("", name, folder, make)], name, folder)


def _plan_csv_detection(request: ImportRequest) -> Plan:
    name = _named(request.dataset_name or pu.stem_of(request.csv_path))
    make = partial(formats.make_csv_detection, csv_path=request.csv_path, image_folder=request.image_folder)
    return Plan(request, [Item("", name, request.csv_path, make)], name, request.image_folder)


_PLANNERS: dict[str, Callable[[ImportRequest], Plan]] = {
    "yolo": _plan_yolo,
    "coco": _plan_coco,
    "folder": _plan_folder,
    "unlabeled": _plan_folder,
    "csv_detection": _plan_csv_detection,
    "csv": Plan,
}


def refuse_missing_sources(request: ImportRequest) -> None:
    """Refuse an import whose sources this machine cannot find.

    The job asks before the alias is registered and before any table is made, so a path that exists only on
    another machine costs neither an alias persisted in the project nor a table.

    Raises:
        JobFailed: A source names a file or folder that does not exist, or cannot be read, here.

    """
    for name in dict.fromkeys((*REQUIRED_SOURCES[request.format], *(["image_folder"] * (request.format == "coco")))):
        value = getattr(request, name)
        if value and not (pu.is_file(value) or pu.is_folder(value)):
            msg = (
                f"{SOURCE_LABELS[name]} '{value}' was not found, or cannot be read, on {formats.machine_name()}. "
                "The path must exist on the machine the import runs on: this compute-service host, or the "
                'node picked under "Run on". Data in a bucket can be read from either.'
            )
            raise JobFailed(msg)


def register_alias(ctx: JobContext, request: ImportRequest, project: str, read_folder: str) -> dict[str, Any] | None:
    """Register the project's URL alias for the images under ``read_folder``, before any row is written.

    The alias the project keeps points at ``alias_folder``: the folder as the person picked it, or one they
    named. When the host pointed this run at a copy of the data, the rows are folded from the copy and the alias
    stays on the picked folder (the SDK's ``register_source_alias``).

    Returns:
        The registration, for :func:`unregister_primary_alias`; ``None`` when the import has no alias.

    Raises:
        JobFailed: The alias can't be registered, or the copy read does not keep the layout under an alias
            folder above the picked one.

    """
    if request.alias_off:
        return None
    from tlc_plugin_sdk.shared import aliases

    token = request.alias_token or aliases.default_alias_token(project)
    source = request.alias_source_folder or read_folder
    folder = request.alias_folder or source
    if source != read_folder:
        ctx.log(f"Reading the data from {read_folder}; <{token}> keeps pointing at {folder}.")
    result = aliases.register_source_alias(
        project,
        read_folder,
        source_folder=source,
        alias_folder=folder,
        alias_token=token,
        root_url=ctx.project_root_url or None,
    )
    # The writers apply registered aliases themselves. Going on after a failed registration would save full
    # source paths in place of the alias asked for.
    if result.get("error"):
        logger.info("Alias <%s> could not be registered: %s", token, result["error"])
        msg = (
            f"{result['error']}. Import stopped before creating a table. "
            "Check that the alias name is not already used for a different source "
            "and that the project's configuration can be written."
        )
        raise JobFailed(msg)
    return result


def unregister_primary_alias(alias_result: dict[str, Any] | None) -> None:
    """Remove the session's alias, but only if this job created it: one that was there before stays."""
    if not (alias_result and alias_result.get("primary_created")):
        return
    try:
        import tlc

        tlc.url.unregister_url_alias(alias_result["token"])
    except Exception:
        logger.info("The session alias <%s> could not be removed", alias_result["token"])
