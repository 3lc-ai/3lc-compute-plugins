# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Import plugin: make 3LC tables from YOLO, COCO, image folders, unlabeled images and CSV / Excel files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import ComputePlugin

from tlc_plugin_importer import csv_wizard
from tlc_plugin_importer import routes as _routes
from tlc_plugin_importer.plan import plan_import, refuse_missing_sources, register_alias, unregister_primary_alias
from tlc_plugin_importer.request import ImportRequest

if TYPE_CHECKING:
    from tlc_plugin_sdk.job_context import JobContext

#: What the page draws its forms from (``GET /formats``).
IMPORT_STEPS: dict[str, dict[str, Any]] = {
    "yolo": {
        "name": "yolo",
        "display_name": "YOLO Dataset",
        "description": "A dataset.yaml with detection, segmentation, pose or oriented box labels.",
        "icon": "⊡",
        "form_fields": [
            {
                "id": "dataset_yaml",
                "label": "Dataset YAML",
                "type": "data_source",
                "placeholder": "/path/to/dataset.yaml",
                "required": True,
                "help": "Path to the YOLO dataset YAML file (e.g. coco128.yaml).",
                "accept": "*.yaml,*.yml",
                "mode": "file",
            },
            {
                "id": "split",
                "label": "Split",
                "type": "select",
                "required": True,
                "options": [
                    {"value": "train", "label": "Train"},
                    {"value": "val", "label": "Validation"},
                    {"value": "test", "label": "Test"},
                ],
                "help": "Which split to import.",
            },
            {
                "id": "task",
                "label": "Task Type",
                "type": "select",
                "required": True,
                "options": [
                    {"value": "detection", "label": "Object Detection"},
                    {"value": "segmentation", "label": "Segmentation"},
                    {"value": "pose", "label": "Pose / Keypoints"},
                    {"value": "obb", "label": "Oriented Bounding Boxes (OBB)"},
                ],
                "help": "Choose the kind of labels in this dataset.",
            },
            {
                "id": "project_name",
                "label": "Project Name",
                "type": "text",
                "placeholder": "my-project",
                "required": True,
                "help": "3LC project to create or add to.",
            },
            {
                "id": "dataset_name",
                "label": "Dataset Name",
                "type": "text",
                "placeholder": "coco128",
                "required": True,
                "help": "Name for the dataset. Import each split (train, val, test) as a separate dataset.",
            },
            {
                "id": "table_name",
                "label": "Table Name",
                "type": "text",
                "placeholder": "initial",
                "required": False,
                "help": "Table revision name. Leave blank for 'initial'.",
            },
            {
                "id": "description",
                "label": "Description",
                "type": "textarea",
                "placeholder": "Optional description of this dataset...",
                "required": False,
                "help": "",
            },
        ],
    },
    "coco": {
        "name": "coco",
        "display_name": "COCO Dataset",
        "description": "COCO annotations in a JSON file or annotations folder.",
        "icon": "⊡",
        "form_fields": [
            {
                "id": "annotations_file",
                "label": "Annotations Path",
                "type": "data_source",
                "placeholder": "/path/to/annotations/ or .../instances_train2017.json",
                "required": True,
                "help": "Path to a JSON file, or an annotations folder to auto-detect splits.",
                "accept": "*.json",
                # A file or a folder. An SDK without "any" (before 0.7) treats it as "file": the JSON can be
                # picked, and a folder typed in.
                "mode": "any",
            },
            {
                "id": "image_folder",
                "label": "Images Folder",
                "type": "data_source",
                "placeholder": "/path/to/images/train2017/",
                "required": True,
                "help": "Path to the folder containing the images.",
                "mode": "folder",
            },
            {
                "id": "task",
                "label": "Task Type",
                "type": "select",
                "required": True,
                "options": [
                    {"value": "detection", "label": "Object Detection"},
                    {"value": "segmentation", "label": "Instance Segmentation"},
                ],
                "help": "Annotation type to use.",
            },
            {
                "id": "project_name",
                "label": "Project Name",
                "type": "text",
                "placeholder": "my-project",
                "required": True,
                "help": "3LC project to create or add to.",
            },
            {
                "id": "dataset_name",
                "label": "Dataset Name",
                "type": "text",
                "placeholder": "coco2017",
                "required": True,
                "help": "Name for the dataset within the project.",
            },
            {
                "id": "table_name",
                "label": "Table Name",
                "type": "text",
                "placeholder": "initial",
                "required": False,
                "help": "Table revision name. Leave blank for 'initial'.",
            },
            {
                "id": "description",
                "label": "Description",
                "type": "textarea",
                "placeholder": "Optional description...",
                "required": False,
                "help": "",
            },
        ],
    },
    "folder": {
        "name": "folder",
        "display_name": "Image Folder",
        "description": "Images organized in class folders, or a single folder.",
        "icon": "⊡",
        "form_fields": [
            {
                "id": "folder_path",
                "label": "Folder Path",
                "type": "data_source",
                "placeholder": "/path/to/images/",
                "required": True,
                "help": "Path to folder of images. Use subdirectory-per-class for classification datasets (e.g. images/cat/, images/dog/).",  # noqa: E501
                "mode": "folder",
            },
            {
                "id": "project_name",
                "label": "Project Name",
                "type": "text",
                "placeholder": "my-project",
                "required": True,
                "help": "3LC project name.",
            },
            {
                "id": "dataset_name",
                "label": "Dataset Name",
                "type": "text",
                "placeholder": "my-images",
                "required": True,
                "help": "Dataset name within the project.",
            },
            {
                "id": "table_name",
                "label": "Table Name",
                "type": "text",
                "placeholder": "initial",
                "required": False,
                "help": "Table revision name. Leave blank for 'initial'.",
            },
            {
                "id": "description",
                "label": "Description",
                "type": "textarea",
                "placeholder": "Optional description...",
                "required": False,
                "help": "",
            },
        ],
    },
    "unlabeled": {
        "name": "unlabeled",
        "display_name": "Unlabeled Images",
        "description": "Images to label later. Starts with empty annotations and zero weights.",
        "icon": "⊡",
        "form_fields": [
            {
                "id": "folder_path",
                "label": "Folder Path",
                "type": "data_source",
                "placeholder": "/path/to/images/",
                "required": True,
                "help": "Path to a folder of images (scans recursively).",
                "mode": "folder",
            },
            {
                "id": "modality",
                "label": "Modality",
                "type": "select",
                "required": True,
                "help": "Determines the annotation columns created in the table.",
                "options": [
                    {"value": "classification", "label": "Classification"},
                    {"value": "detection", "label": "Object Detection (Bounding Boxes)"},
                    {"value": "instance_segmentation", "label": "Instance Segmentation"},
                ],
            },
            {
                "id": "project_name",
                "label": "Project Name",
                "type": "text",
                "placeholder": "my-project",
                "required": True,
                "help": "3LC project name.",
            },
            {
                "id": "dataset_name",
                "label": "Dataset Name",
                "type": "text",
                "placeholder": "unlabeled-images",
                "required": True,
                "help": "Dataset name within the project.",
            },
            {
                "id": "table_name",
                "label": "Table Name",
                "type": "text",
                "placeholder": "initial",
                "required": False,
                "help": "Table revision name. Leave blank for 'initial'.",
            },
            {
                "id": "description",
                "label": "Description",
                "type": "textarea",
                "placeholder": "Optional description...",
                "required": False,
                "help": "",
            },
        ],
    },
    "csv_detection": {
        "name": "csv_detection",
        "display_name": "CSV Detection",
        "description": "Bounding boxes in a CSV, with ImageId, class and bbox columns, plus images.",
        "icon": "⊡",
        "form_fields": [
            {
                "id": "csv_path",
                "label": "CSV File",
                "type": "data_source",
                "accept": "*.csv",
                "placeholder": "/path/to/annotations.csv",
                "required": True,
                "help": "CSV with columns: ImageId, class, bbox (space-separated x0 y0 x1 y1, normalized 0-1).",
                "mode": "file",
                "allow_upload": True,
            },
            {
                "id": "image_folder",
                "label": "Image Folder",
                "type": "data_source",
                "placeholder": "/path/to/images/",
                "required": True,
                "help": "Folder containing images as {ImageId}.png (or .jpg).",
                "mode": "folder",
            },
            {
                "id": "project_name",
                "label": "Project Name",
                "type": "text",
                "placeholder": "my-project",
                "required": True,
                "help": "3LC project to create or add to.",
            },
            {
                "id": "dataset_name",
                "label": "Dataset Name",
                "type": "text",
                "placeholder": "my-detection-data",
                "required": True,
                "help": "Name for the dataset within the project.",
            },
            {
                "id": "table_name",
                "label": "Table Name",
                "type": "text",
                "placeholder": "initial",
                "required": False,
                "help": "Table revision name. Leave blank for 'initial'.",
            },
            {
                "id": "description",
                "label": "Description",
                "type": "textarea",
                "placeholder": "Optional description...",
                "required": False,
                "help": "",
            },
        ],
    },
    "csv": {
        "name": "csv",
        "display_name": "CSV / Excel",
        "description": "Create a table from a spreadsheet, or add columns to an existing table.",
        "icon": "⊡",
        "custom_ui": True,
        "form_fields": [],
    },
}


class ImportPlugin(ComputePlugin):
    """Import a dataset into a 3LC project: one table per split, its images referred to through a URL alias."""

    request_model = ImportRequest

    _ui_cache: str | None = None

    def get_ui_fragment(self) -> str:
        """The page, with the SDK's data-source and alias widgets its script uses."""
        if self._ui_cache is None:
            from tlc_plugin_sdk.shared.alias_ui import alias_ui_script
            from tlc_plugin_sdk.shared.data_source_ui import data_source_ui_script
            from tlc_plugin_sdk.shared.table_landed import table_landed_script
            from tlc_plugin_sdk.shared.ui_inject import inject_scripts

            raw = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
            self._ui_cache = inject_scripts(raw, data_source_ui_script(), alias_ui_script(), table_landed_script())
        return self._ui_cache

    def compute(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return import format definitions (used by discovery, not execution)."""
        return {"formats": list(IMPORT_STEPS.values())}

    def check(self, request: ImportRequest) -> dict[str, Any]:
        """What an import would make, or why it can't be made: its datasets, and the splits and classes found."""
        return plan_import(request).facts()

    def prepare_job(self, ctx: JobContext) -> None:
        """Hand the wizard's uploaded file to its job process without another network hop."""
        ctx.params.pop("_csv_upload", None)  # only an upload this worker holds is taken
        if ctx.params.get("format") == "csv":
            upload = csv_wizard._parsed_csv_files.pop(str(ctx.params.get("session_id", "")), None)
            if upload is not None:
                ctx.params["_csv_upload"] = upload

    def run_job(self, ctx: JobContext) -> None:
        """Make the tables the plan says, reporting them as ``tables`` as they are made.

        The sources are looked for and the alias is registered before any table is made, so an import that
        can't run leaves nothing behind. The first table is what Open opens.
        """
        request: ImportRequest = ctx.request
        project = request.project or str(ctx.params.get("project_name") or "").strip()
        if request.format == "csv":
            csv_wizard.run_csv_import(ctx, project)
            return
        if not project:
            ctx.fail("Give the project to import into (project)")
        refuse_missing_sources(request)
        plan = plan_import(request)
        alias = register_alias(ctx, request, project, plan.alias_root)
        try:
            plan.run(ctx, project)
        finally:
            unregister_primary_alias(alias)

    def get_route_handlers(self) -> list[Any]:
        """The page's own routes: what a path holds, and the wizard's upload."""
        return _routes.get_route_handlers()
