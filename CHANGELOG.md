# Changelog

All notable changes to `3lc-compute-plugins` (the umbrella distribution of open, first-party
plugins for the 3LC compute service) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - Unreleased

### Fixed

- Split's, Merge's and Image Metrics' pages keep their height while the form is edited. The line of what
  the job would make (Split's under the seed) emptied at each edit, a slider step or a keystroke, and came
  back a moment later, so everything below it moved. Split's row counts beside the sliders keep their room
  too, also when a count runs to two lines, and Split and Image Metrics keep that room through a refusal on
  the way ("10, 10" while typing "10, 100"). A weight sweep's line names its first and last revision, and
  Image Metrics' line its first and last new table when it makes more than two, so each stays one line.

- A second Image Metrics run on a table no longer overwrites the first run's table. A new table whose name
  is taken is numbered (`photos-metrics_0000`), and the line under the suffix names each table as it will be
  numbered.

- Image Metrics fails a job whose new table could not be written, saying so. It used to report the table as
  made: the write that defining the table does on the side only logged a failure, and was skipped where
  the location can't be written to. A location beside the table that can't be written to is named, as it fails
  the same way each time ("photos-metrics could not be written: the location beside photos can't be written to;
  give the machine the job runs on write access there"); any other failure says to try again.

- Split fails a split whose tables can't be written beside the table, saying so ("train could not be written:
  the location beside initial can't be written to; give the machine the split runs on write access there"). A
  random, stratified or grouped split reported its tables as made there: the write that making a part does on
  the side skips a location that can't be written to.

- Image Metrics no longer replaces a column the table already has. A metric whose column a table already
  holds (measuring `photos-metrics` again, or a table with a `contrast` of its own) is refused: Compute
  Metrics names the table and the columns, and asks to deselect those metrics or remove the table.

- Image Metrics names a table whose rows can't be counted (a derived table whose input is gone) as one that
  can't be opened, by its position; the check used to fail with the error's text. Two spellings of one table
  (`~/data/photos` and its full path) are a repeat in its list.

- Image Metrics fails a job when no image of a column could be read, also when some of the column's rows have no
  image. Those rows hid the failure, and the job wrote a table without a single value in the column's metrics.

- Image Metrics' Edge Density no longer says it uses Canny, which it never did: it counts the pixels PIL's edge
  filter finds.

- A COCO import of several splits keeps every split's images. The URL alias followed the first split's images
  folder once the project name was typed after the annotations path, so the other splits' tables pointed
  their images at that folder. The alias now stays on the dataset's root. A single annotations file's alias
  covers its images folder also when the project name is typed first; it used to point at the folder the
  file sits in.

- Import says what is wrong in a YOLO dataset YAML that is there and can't be read: what the YAML parser
  found and its line ("Dataset YAML: The file can't be read as a YOLO dataset YAML: expected ',' or ']',
  but got ':' on line 3; correct it, or choose another YAML file"), that it holds no keys such as train,
  val and names, or that it is not a text file. Only a YAML that isn't there asks for one that exists.

- CSV/Excel Import names the classes of an integer categorical column by the column's own values. Values 1,
  2 and 3 used to get their labels shifted by one, and the highest value none.

- CSV/Excel Import counts all of a column's unique values. The count stopped at 200, so a larger column's
  "unique values will be auto-mapped" line was wrong.

- An Excel export of a text with a control character (a bell, an escape) leaves the character out. The export
  failed on it, the same way every time.

### Changed

- The plugins need a Compute Service 1.4 or later and plugin SDK 0.9 (`3lc-compute-plugin-sdk>=0.9.0,<0.10.0`):
  every plugin's `min_service_version` is 1.4.0, Table Statistics' included.
- Image Metrics measures Sharpness and Noise Estimate together faster: the edge filter both read is computed
  once per image.

#### Actions that cannot run yet

- **Export also waits for a format, and while Export refuses the form**, saying so on the line under it and in its
  tooltip ("Choose an export format to enable Export.").
- **Merge Tables says what is missing in the check's words** ("Add two or more tables to enable Merge Tables.",
  "Tables: Choose tables with the same columns. These are not in every table: …").
- **Split Table is also disabled while Split refuses the form**, saying why on the line under it and in its tooltip
  ("Fill in Rows to Keep to enable Split Table.").
- **Compute Metrics is also disabled while a listed table can't be measured**, and the line under it and its
  tooltip name what is missing in the check's words ("Add a table to enable Compute Metrics.", "Metrics: Select at
  least one metric").
- **Import says what it waits for in the check's words**: the first source its format needs that is empty ("Fill
  in Dataset YAML to enable Import.") and what Import's check refuses about the source ("Annotations Path: No COCO
  annotations were found here on …").

#### Image Metrics: presets

- **The config the old Config bar remembered no longer opens once more**: the page opens as it was last left in
  this browser.
- **Opened for tables**, the page lists them, with the default settings; picking a preset then fills the
  form with the preset's, its tables included. A run from a preset the form is unchanged from records its
  last use.
- **A preset saved by Image Metrics 0.2 leaves the listed tables as they are** when it is picked: it holds no
  tables (`table_urls` is `null` in the preset list), and sets the metrics and the suffix only.
- The `GET /configs/{id}` route is gone: the bar lists, saves and deletes presets, and never reads one alone.

#### Data movement

- **Export writes a COCO file or a YOLO dataset to a bucket directly**, as tlc does on disk; a CSV or Excel file is
  still written to a local scratch folder and uploaded under the URL.
- **Importer: the page sends the picked folder as `alias_source_folder`**, where it echoed its source fields as
  `submitted_sources`, so the import can tell when a run reads a copy.
- **Image Metrics' manifest declares `table_urls`** (`[runtime] data_inputs`), the tables one job measures, where it
  declared `table_url`.

#### Merge: two or more tables

- **Merge's list is the Hub's table list** (`<tlc-table-list>`): a row says when its table can't be opened, and the
  empty name field shows the automatic name once the tables can be merged.

#### Import: one request, one job

- **Import's page, its job and its MCP tool take one request.** The fields are those of `ImportRequest`:
  `format`, the format's sources (`dataset_yaml`, `annotations_file`, `image_folder`, `folder_path`,
  `csv_path`), `splits`, `annotation_type`, `task`, `modality`, `project`, `dataset_name`, `table_name`,
  `description` and the alias (`alias_token`, `alias_folder`, `alias_source_folder`). A key the request
  doesn't have is refused; a released page's `split` and `alias_enabled` are still taken. The
  `import_dataset` MCP tool (`mcp-tools.json`, written from the model) takes the same arguments.
- **An import names its project.** The tool lists `project` as required, and the check refuses an import
  without one ("project: Give the project to import into"), so none is approved that can't start. The
  CSV / Excel wizard and a released page's body name the project they were opened in (`project_name`).
- **An import of several splits is one job.** It makes a table per split (`splits`; empty is every split
  found), in the datasets `<dataset_name>_<split>`, and reports them as its `tables` output (split, dataset,
  name, URL, rows) as they are made. A split that fails ends the import: the tables made before it stay,
  the job's summary names them and the dataset that failed, and the job's error says why. A stop is taken
  between tables. The page used to start one job per split.
- **Import checks the source as the job will.** As the form changes, the page asks Import what the import
  would make (`PLUGIN_API.state.check`): the splits to tick, the classes of a YOLO YAML, the annotation
  types and the files of a COCO folder, the images folder found beside one COCO file, and the datasets the
  import makes ("Makes the datasets pets_train, pets_val."). The dataset name may be left empty: it is the
  source's, shown in the field. The routes the page asked before (`/formats`, `/parse-yolo`,
  `/parse-coco`) and its `/execute` are gone.
- **A YOLO YAML or COCO annotations on a node's own disk.** Import's check reads the source on the Compute
  Service's machine. For a path that is not there, the page says so and waits until Run on names a node;
  the import then reads the source on that node and imports every split.
- **Import's jobs are listed under the form** (`<tlc-job-list>`): the ones under way and the last that
  ended, whoever started them, each with its progress, what it made, Open (the first table) and Stop.
  Import is ready again as soon as a job is started. The page's own result box, with a pair of Open links
  per table, went with it; so did the format banner with Change Format, and Cancel: the format cards stay
  in view, and Reset starts the page over.
- **Import stays as it was while you are elsewhere in the Hub.** Import asks to be kept (`[ui] capabilities
  = ["keep"]`): the format, its sources, the ticked splits and the alias are there when you come back, also
  after a reload; Reset in its heading starts it over. The CSV / Excel wizard starts over each time: its
  uploaded file is held by the worker, and after an import it asks for the file again. A CSV / Excel
  import (`format: "csv"`) runs only from the wizard, whose upload it needs: the tool refuses it.
- **Import needs Compute Service 1.4 and Hub 1.3** (`min_service_version`, `min_frontend_version`), which
  serve the check, the start button and the job list.

#### Export: one request, one job

- **Export's page, its job and its MCP tool take one request.** The fields are those of `ExportRequest`:
  `table_url`, `format` (`yolo`, `coco`, `csv`, `xlsx`), `output_path`, `columns` (CSV and Excel, in the
  order written; the page keeps them as text, one per line; empty is every column), `separator` (CSV),
  `split` and `image_strategy` (YOLO), and `weight_threshold`. A value left in a field the chosen format
  doesn't use is ignored; a key the request doesn't have is refused. The `export_table` MCP tool
  (`mcp-tools.json`, written from the model) takes the same arguments, and the job reports the file or
  YOLO's folder it wrote as the `path` output and what it wrote as `exported` (the format, the rows written).
- **Export checks the form as the job will.** As the form changes, the page asks Export what the export
  would write (`PLUGIN_API.state.check`): the table's columns for the column list (also of a table without
  rows, whose list used to be empty), the name the output chooser suggests, and the file or folder written,
  for the line under Output Path (a YOLO export's names `labels/<split>` alone when its images are ignored). What can't be exported is said by Export, in the words the job and the
  tool use: a COCO or YOLO export of a table without boxes, segmentation or keypoints, or with more than one
  annotation column ("Export Format: The table has no boxes, segmentation or keypoints to export as COCO:
  choose CSV or Excel"), a column the table doesn't have, an empty output, and a YOLO output that names a
  file, or a folder whose name has a dot, which tlc's YOLO export reads as a file and refuses (the chooser
  suggests `v1_5-yolo` for the project `v1.5`, where it suggested `v1.5-yolo`), and symlinks tlc's YOLO export
  can't make, asked of tlc: in a bucket, on Windows ("Image handling: Symlinks can't be made on Windows: choose copy
  or ignore"), or to images in a bucket. The job checks the same before it writes anything. The `/formats`, `/columns`, `/compute` and
  `/execute` routes are gone, and so is the `export_result` event: the formats are in the page as it is
  served. The options are headed "Options", where the heading named the format ("CSV Options"). Export and
  the line under it are in view before a format is chosen, saying what Export waits for; they came with the
  format's fields. The catalog says Export writes CSV, XLSX, YOLO or COCO, without "and other formats".
- **Export's format cards are one choice.** They are radio buttons drawn as the cards: the arrow keys move
  between them, Tab reaches the chosen one, and a screen reader reads them as one question, "Export Format".
- **Export lists its jobs under the form.** The exports under way and the last that ended, whoever started
  them, each with its progress, what it wrote, where (with Copy) and Stop, titled by the table and the
  format (`cats/train · CSV`). Export starts an export and is ready for the next. The result box, its
  details (the path, the rows, the columns, the split), the spinner and the status line under the button
  are gone. The job says what it wrote in one sentence, and where on the line under it, with Copy:
  "Exported 120 rows and 4 columns." where it said "Exported 120 rows to CSV at /data/export.csv",
  "Exported the table as the YOLO val split." for "Exported to YOLO format at …", "Exported the table as
  COCO." for "Exported to COCO JSON at …"; Details gives the table's rows. One stopped or failed while it writes says
  its output may hold part of the export. A write or an upload that fails says why where something can be done
  about it, where it showed the error's text ("Export failed: …"): an export tlc refuses gives tlc's reason (a
  YOLO split whose classes differ from those of the folder's other splits names both), and an output that refuses
  access or isn't there says to choose another (a YOLO export that copies the images says to check them too).
  Any other failure says to try again and points to the Compute Service's log.
- **A YOLO export replaces the split it writes.** An export of a split the folder already holds replaces it,
  where it failed; the other splits in the folder stay.
- **Export stays as it was while you are elsewhere in the Hub.** Export asks to be kept (`[ui] capabilities
  = ["keep"]`): the table, the format, the output, the ticked columns and the options are there when you
  come back, also after a reload; Reset in its heading starts it over.
- **Export needs Compute Service 1.4.0 and Hub 1.3.0** (`min_service_version`, `min_frontend_version`),
  which serve the check, the start button and the job list, and plugin SDK 0.9 in its environment
  (`RunRequest`, `ctx.request` and `ctx.output`, the `exporter` extra).

#### Other changes

- **Split's page, its job and its MCP tool take one request.** The fields are those of `SplitRequest`
  (`table_url`, `mode`, `train_pct`, `val_pct`, `test_pct`, `seed`, `group_column`, `keep_count`, `counts`,
  `table_name`), and each field's name on the page is the parameter it sets; Split Table starts the job with
  them as they are (the runtime's `data-start` button), and the page takes their defaults and ranges from the
  model. The
  worker checks them before the split runs: a refused field fails the job with Split's sentence, and nothing
  is written. The `split` MCP tool (`mcp-tools.json`, written from the model) takes the same arguments. As
  the fields change, the page asks Split what the split would make (`PLUGIN_API.state.check`), the rows each
  part gets (and the table's groups, when they are what the percentages count), or why it can't be made,
  which Split Table then says, led by the field it is
  about ("Counts: Give different numbers, each 1 or more"). A value left in a field the chosen mode doesn't
  use is neither sent nor waited for, stays in its field for when the mode comes back, and is ignored by the
  tool. An empty seed is 42.
  Split now needs Compute Service 1.4.0 (`min_service_version`).
- **Split has five modes in one field.** `random` shuffles the rows and cuts them by the percentages;
  `stratified` keeps each class's share in every part (the table needs a categorical label column; rows
  without a label are a class of their own);
  `grouped` keeps every row with one value of the group column in one part, and the percentages count
  groups. `weighted_subset` makes one revision that keeps `keep_count` of the weighted rows and sets the
  others to weight 0; `binary_sweep` makes one revision per count, that many rows at weight 1 and the rest
  at 0, each inside the larger ones. The weight modes change sample weights only; a table without a weight
  column gets one, every row at 1 before the edits. The parts take their share rounded down and the rows
  left over go to the largest remainders: 105 rows at 70/20/10 are 74/21/10. A moved slider keeps its value
  while the other two give way within their ranges, so the three always add up to 100. An empty Table Name
  shows the name a weight mode gives (`weighted_subset_40`, or the start of a sweep's names,
  `binary_selection`).
- **Split's job cards say what each split makes.** A card's progress names the table being made; Details shows the
  request it runs with and, once it has ended, what it made and found: the source rows, and the label or group
  column it used. A weight split is named after what it makes (`cats/initial · keep 500`). A split stopped or
  failed between two tables keeps those it made, has Open, and says which ("Made 1 of 3 tables: train (74 rows).
  The split was stopped."); a table that can't be written fails the split, naming the location when it can't
  be written to, and otherwise with "val could not be written: try again, …". Split needs plugin SDK 0.9 in its environment (`RunRequest`, `ctx.request` and `ctx.output`, the
  `splitter` extra).
- **Image Metrics stays as it was while you are elsewhere in the Hub.** Image Metrics asks to be kept
  (`[ui] capabilities = ["keep"]`): the listed tables, the chosen metrics and the suffix are there when you
  come back, also after a reload, and also when the page was opened for tables; Reset in its heading starts it
  over, on the default settings.
- **Image Metrics' page, its job and its MCP tool take one request.** The fields are those of
  `ImageMetricsRequest`: `table_urls`, `metric_ids` (the page keeps them as text, one per line; the
  recommended metrics are the default) and `output_name_suffix`. The preset the form came from goes beside them
  as `_config_id`, whose last use the run records: it is no field of the request, and the tool doesn't take it.
  `image_columns` is gone from the run body: the job measures every image
  column of each table. A key the request doesn't have is refused, and so is a metric there is none of. The
  `image_metrics` MCP tool (`mcp-tools.json`, written from the model) takes the same arguments, and says what
  each metric measures.
- **One Image Metrics job measures every listed table**, one after another, where each table was a job of
  its own. Each new table is reported as the `tables` output (name, URL, rows and the columns written) as
  soon as it is written, and Open opens the first. A stop ends the work before the next table or between two
  images, and the table being measured is not written. A job stopped or failed between tables says which it
  made ("Measured 1 of 3 tables: photos-metrics (400 rows). scans-metrics failed."), and one stopped too late to
  prevent its last table says it finished before it could be stopped.
- **Image Metrics checks the tables as the job will.** As the form changes, the page asks Image Metrics what
  the job would measure (`PLUGIN_API.state.check`): each table's image columns in its row, and a line naming
  the new tables and the images to measure. A table that can't be opened or has no image columns is named by
  its position, and Compute Metrics says so in the words the job and the tool use; the job checks the same
  before it writes anything. A table that opens but whose columns could not be read says so in its row
  ("columns can't be read"), and Compute Metrics says to try again; the job used to look for them itself.
  The `/metrics` and `/detect-columns` routes are gone: the metrics are in the page as it is
  served, and each table's image columns come from the check.
- **Image Metrics lists its jobs under the form.** The jobs under way and the last that ended, whoever
  started them, each with its progress (`photos: 120 of 400 images`, then `photos: writing photos-metrics`),
  what it made, Open and Stop, titled by
  the first table, how many more and the number of metrics (`d/photos and 2 more · 6 metrics`). Compute
  Metrics starts a job and is ready for the next. The progress card, the log, the result card, Cancel and
  View in Project are gone. The job's summary says how many images it measured with how many metrics, and
  which images of each table could not be read: how many, the rows, and why where the error says it (file
  not found, access refused, not an image), as in `3: file not found: rows 1, 4; not an image: row 7`. A failure
  of the service's own no longer shows the error's text; it says to try again and points to the Compute
  Service's log, and an image column none of whose images can be read fails the job, saying to check the
  table's aliases and the storage's credentials. Image Metrics needs plugin SDK 0.9 in its environment
  (`RunRequest`, `ctx.request` and `ctx.output`, the `image_metrics` extra).
- **Image Metrics says what its measurements are for under How to use the measurements**, at the page's
  foot, where its banner used to: cross-plot them in the Dashboard to find dark, blurry or noisy images, and
  after a training run, against per-sample loss, false positives or embeddings.
- **Merge stays as it was while you are elsewhere in the Hub.** Merge asks to be kept (`[ui] capabilities
  = ["keep"]`): the listed tables, their order and the output's names are there when you come back, also
  after a reload, unless the page opens for other tables; Reset in its heading starts it over.
- **Merge's page, its job and its MCP tool take one request.** The fields are those of `MergeRequest`:
  `table_urls` (the page sends its list as text, one table per line; a tool call sends a list),
  `dataset_name` and `table_name`. The output's dataset can now be chosen (Output Dataset; empty is the
  first table's), and the project is always the first table's: a `project_name` in a run body no longer
  decides where the table is written. A key the request doesn't have is refused. The `merge` MCP tool
  (`mcp-tools.json`, written from the model) takes the same arguments. The job reports its table as the
  `merged` output (name, URL, rows).
- **Merge checks the tables as the job will.** As the list changes, the page asks Merge what the merge
  would make (`PLUGIN_API.state.check`): a line with the new table's project, dataset and name and its rows.
  What can't be merged is said by Merge Tables, in the words the job and the tool use: a table that can't be
  opened is named by its position, differing columns are named with the tables that lack them, columns of one
  name that hold different kinds of values are refused and named, and a first table in no dataset is refused.
  The job checks the same before it writes anything. The `/columns` route is gone: the table of differing
  columns, and which tables can't be opened, come from the check (the differing columns for the page alone: the
  Assistant's approval card lists the rows per table); a table the list marks "Not found" isn't also marked
  "can't be opened" in its row. The box under the list says "Both tables
  have the same 2 columns" ("All 3 tables have…") where it said "Schemas match — 2 columns", heads the table
  of differing columns with their count ("3 columns not in every table"), and keeps its room while the check is asked; it no
  longer says "Checking table compatibility…" then.
- **Merge lists its jobs under the form.** The merges under way and the last that ended, whoever started
  them, each with its progress, what it made ("Merged 3 tables into 'a_b_c_merged': 16 rows."), Open and
  Stop, titled by the new table and the number of tables (`a_b_merged · 2 tables`). Merge Tables starts a
  merge and is ready for the next. The result box, its View in Project link, the spinner and the elapsed
  time under the button are gone. A merge that fails no longer shows the error's text: one whose dataset can't
  be written to says so ("The tables could not be merged: the dataset train of cats can't be written to; give the
  machine the merge runs on write access there"), and any other says to try again and points to the Compute
  Service's log. Merge now needs Compute
  Service 1.4.0 and Hub 1.3.0 (`min_service_version`, `min_frontend_version`), and plugin SDK 0.9 in its
  environment.
- **Image Metrics' list is the Hub's table list** (`<tlc-table-list>`): each row shows the table's name, URL, row
  count and image columns (or that it can't be opened), and × removes it; a table already listed is not added
  again. A table without image columns stays in the list, saying so in its row, and Compute Metrics names it until
  it is removed; before, it vanished from the list with a message that went after five seconds. Image Metrics now
  needs Hub 1.3.0 and Compute Service 1.4.0.

## [Unreleased]

### Fixed

- Import says why the splits of a multi-split import (YOLO train, val and test) failed. The result used to
  read only "Failed: train, val, test"; it now gives the reason once when every split failed alike, or one
  line per split otherwise. A stopped split is listed as cancelled, not failed, and a split that landed keeps
  its Open links when another split failed.

- Merge and Export no longer report a stopped job as finished. A merge or export stopped before it ran says it
  was cancelled (an export killed partway says its output may hold part of the export), and one stopped too
  late to prevent its output says it finished before it could be stopped. A merge stopped while its tables load
  now writes nothing. Before, Merge said "Merge complete." and Export "Export completed." for every stop.

- Export says "Exporting…" again for every export after the first, until the export's first progress
  label. The status line was cleared when an export ended and stayed empty for the next one.

- CSV/Excel Import hands uploaded bytes directly to isolated job processes on the same machine,
  so concurrent imports keep working without routing file contents through another node.

- Import stops before creating a table when its requested project URL alias cannot be registered.
  Unlabeled Images and the other import formats no longer silently report success with full source
  paths after an alias conflict or configuration-write failure. URL encoding remains handled by 3LC.
- A YOLO import can be read where its data lives. tlc refuses a YOLO table whose source is remote
  unless the table allows fetching it, and checks this whenever the table is loaded. A local import
  whose URL alias points at a bucket was written, then refused by every reader ("malformed data" in
  the Dashboard), and an import straight from a bucket failed. The importer now allows it.

### Changed

- Requires plugin SDK 0.7 (`3lc-compute-plugin-sdk>=0.7.0,<0.8.0`), so the plugins' workers get its
  worker (a job's outcome survives a controller that disconnects or restarts mid-run) and its Browse
  panel (`mode: "any"` picks a file or a folder). Every plugin's `min_service_version` is 1.2.0: a 1.1
  Compute Service implements an older SDK line and would refuse these workers, so it keeps offering the
  plugins' earlier catalog versions instead. The pages need no change: they use the flat `PLUGIN_API`
  members, `PluginJobs` and `TlcData`, which SDK 0.7's frame runtime keeps.
- Requires Python 3.11 or newer, as the SDK always has (3.10 could never resolve it). The lock takes the
  staged SDK 0.7.0 and the staged 3lc core it needs.
#### Browse panel

- **The Browse panel under a path field is the SDK's file chooser.** A Location line names the place being
  browsed (the machine's folder, a bucket); a path bar follows the browsing; a click opens a folder or
  picks a file; the arrow keys, Enter, Backspace and Escape work; the Importer's folder fields dim files
  and pick with "Select this folder"; and a double-click in the empty field opens it, as it does in the
  table fields.
- **Export's Output Path is a Save dialog that knows the table and the format.** For CSV, Excel and COCO
  the chooser's name box starts with a name made from the table (`TestCoco-train.csv`: project, dataset
  and table joined with `-`, repeats and `initial` dropped; `/columns` sends it as `suggested_stem`), Save
  picks `<folder>/<name>`, a typed name without the extension gets it, and a click on an existing file
  names it ("Replaces …"). For YOLO, which writes a folder, the box names a new folder, `<project>-yolo`,
  one per project so train and val export into the same dataset. A line under the field says what the
  export writes, as the server reads the value; a value named for the format before follows a switch to
  another file format (`x.csv` → `x.xlsx`); a YOLO value with an extension disables Export with "Choose a
  folder, not a file, to enable Export."; the help text says what each format needs; and the chooser, if
  open, follows a format switch.

#### Actions that cannot run yet

- **Export waits for what an export needs, and says so.** It stays disabled until there is a table, an
  output path and, for CSV and Excel, a ticked column; the line under it and its tooltip name the first
  thing missing ("Tick at least one column to enable Export."), and say to wait while the table's
  columns are listed or while an export runs. A click no longer reports a missing field afterwards.
- **Export's Select all and Deselect all** are disabled until the table's columns are listed, and
  while they would change nothing ("Nothing to deselect: no column is ticked."), saying so in their
  tooltips.
- **Merge Tables says what it waits for.** It was already disabled until two distinct tables with the
  same columns were chosen; the line under it and its tooltip now say which ("Choose Table B to enable
  Merge Tables.", "Choose tables with the same columns to enable Merge Tables.", or to wait while the
  columns are compared or the merge runs).
- **Split Table is disabled until a table is chosen**, and while a split runs, saying why on the line
  under it and in its tooltip, instead of answering a click with "Select a table to split."
- **Compute Metrics says what it waits for.** It stays disabled until a table is added, the metric list
  has loaded and a metric is selected, and while metrics are computed; the line under it and its
  tooltip name the first ("Select at least one metric, or click Recommended, to enable Compute
  Metrics."), also after a preset fills the form. The alerts a click raised are gone.
- **Image Metrics' Select All, Clear and Recommended** are disabled while the metric list loads and
  while they would change nothing ("Nothing to clear: no metric is selected."), saying so in their
  tooltips.
- **Import says what it waits for.** The format form's Import names the first required field left
  empty ("Fill in Project Name to enable Import YOLO Dataset."), an annotations path with no COCO
  annotations, detected splits all unticked, a cloud project whose alias would point at a local disk,
  and a running import, on the line under it and in its tooltip; also after split detection or
  "Import Next Split" fill the form.
- **The CSV / Excel wizard's Next and Import say what they wait for.** Next (step 2) is disabled until a
  column is ticked, instead of answering with a toast. Import (step 3) waits for a project and a dataset
  name, or the table to extend, and is disabled while "Run on" is a GPU node ("Set Run on to this
  computer to enable Import: …"), from the moment Run on changes rather than after a click. Select All
  and Deselect All are disabled while they would change nothing.

#### Image Metrics: presets

- **The Config bar is the SDK's preset bar.** One line at the top of the page: a select with Default
  settings (the recommended metrics) and the saved presets (metric count and age in the label), Save
  as… that opens a prefilled name field in the bar, and a trash icon that asks in the bar. The entry
  the form came from gains "· modified" once the form differs; picking it again reverts. A preset is
  a template of the whole form, **tables included**: picking one fills the form, only Save writes one.
  The "Config Name" field and "+ New", "Save New" and "Delete" are gone with the bar. Saved configs
  appear as presets as they are (with no tables); the config the old bar remembered opens once more,
  then the page opens as it was last left in this browser.
- **Opened from a table**, that table is the list (the preset's tables are set aside) and stays
  while the page is open, also when another preset is picked.
- A saved config now holds `table_urls`. Requires SDK 0.5.5.

#### Data movement

- **Importer: aliases follow the SDK's one rule for picked folders (`register_source_alias`).** The
  behaviour for a source root above the picked folder is unchanged; an alias folder that is not
  above the picked folder (a durable copy elsewhere) now folds the rows from the folder read and
  saves the alias on the copy, like every other plugin using the alias card. Requires an SDK with
  `register_source_alias`.

- **Importer references existing data without relocating it.** Regular and CSV imports no longer offer or perform permanent copies. Put data where the project can read it first (Storage copies between buckets; a local folder is uploaded with a tool such as `aws s3 sync`), then import from that source. Old saved requests that explicitly ask for copying fail with an explanation that says so, before writing a table or alias.
- **Exporter: a bucket URL from its own picker is a valid destination.** The output picker offered
  buckets, but the export refused any URL ("Path must be absolute"). A bucket export is now written
  to a local scratch folder and uploaded under the URL — a file URL (`…/export.csv`) names the
  file, anything else is the prefix — with upload progress on the job, existing objects
  overwritten as local files are. The never-sent `alias_overrides` body key is no longer read; the
  SDK worker applies the host's `_alias_overrides` around the job.
- **Importer: a CSV import aimed at a GPU node says why it cannot run there.** The uploaded file is
  held by the importer's worker on the computer it was uploaded to, so a node run failed with "File
  session expired". The fragment now refuses up front when "Run on" is a node, and the job's
  message explains where the upload lives and what to do.
- **Importer: the alias stays on the folder you picked when a run reads a copy.** When the Hub points
  an import at a copy of its data on a GPU node, or at a path named there, the persisted alias keeps
  pointing at the picked folder and only the run's session alias follows the copy, so the table's
  paths resolve to the source everywhere. The fragment echoes its source fields
  (`submitted_sources`) so the import can tell. An alias set above the source folder (a dataset
  root) moves by the same subfolders; when the copy does not keep that layout, the import refuses
  rather than writing paths that resolve to the wrong place.
- **Importer: a missing source fails the import before anything acts on it.** Required fields and
  every data-source path are checked on the machine the import runs on before the alias is
  registered in the project, so a mistyped path, or one that exists
  only on another machine, no longer leaves a persisted alias behind. The
  message names the field, the path and the machine.
- **The manifests declare the data each run reads and writes.** `[runtime] data_inputs` /
  `data_outputs` name the run-body keys that hold data: the importer's source fields
  (`dataset_yaml`, `annotations_file`, `image_folder`, `folder_path`, `csv_path`, and `table_url`
  for a CSV extend), the exporter's `table_url` and `output_path`, the merger's `table_urls`, and
  the splitter's and Image Metrics' `table_url`. A Hub that plans data movement asks where that
  data is for the chosen machine before the run starts; older hosts ignore the keys. Table
  Statistics has no run body and declares none.

#### Merge: two or more tables

- **Merge takes two or more tables, as a list.** The Table A and Table B fields are now a list with an
  add field under it, as in Image Metrics; Browse Tables marks the listed tables "Added", and a table
  already listed is not added again. Each row shows the table's name, URL and row count; ↑ and ↓ change
  the order the rows are stacked in, and × removes it.
  When the columns differ, a small table under the list shows the columns that are not in every table,
  and which tables have each of them. Each table's columns are read once, so a reorder reads nothing. The
  output's project and dataset come from the first table. The automatic name joins the names of up to
  three tables (`a_b_c_merged`), else is the first's name and how many more (`a_and_4_more_merged`), and
  the empty name field shows it as it will be.
  The Actions menu offers Merge for 2 to 10 selected tables, which it opens with, and its description
  says it stacks rows (it said it combined columns).

#### Other changes

- **Split stays as it was while you are elsewhere in the Hub.** Split asks to be kept (`[ui] capabilities
  = ["keep"]`): a Hub that keeps pages hides it instead of closing it, and going back shows the chosen
  table, the ratios and a running split's progress as they were. When the page loads again all the same
  (a reload, or the Hub ending it while it was hidden), its form comes back as you left it, unless it
  opens for another table; Reset in its heading starts it over. With a Hub or Compute Service that
  doesn't keep pages, Split opens fresh as before.
- **Split sends its form as the run's parameters.** Each field's name is the parameter it sets
  (`table_url`, `strategy`, `train_pct`, `val_pct`, `test_pct`, `seed`), and the page sends them as they
  are (`PLUGIN_API.state.values()`). The split decides the seed: a whole number as given, 0 included, else
  42. Split now needs Compute Service 1.3.0 (`min_service_version`).
- **Split lists its jobs under the form.** As the Queue does: the splits under way, then the last five that
  ended, each with its progress, its rows per split, Open (the project's tables) and Stop. Details on a
  split's card shows its strategy and seed while it runs, and once it has ended what it did: the rows it
  split, the strategy and the seed. The list includes splits started
  elsewhere (another tab, someone else on the same Compute Service) and stays current, so a
  split that ended while the page was closed is there when it opens. Split Table starts a split and is ready
  for the next one; each is named after its table and ratio (`cats/initial · 70/20/10`). The result box and
  the progress bar under the button are gone. Split now needs Hub 1.3.0 (`min_frontend_version`), and plugin
  SDK 0.8 in its environment (`ctx.output`, the `splitter` extra).
- **Split Table waits while the chosen table no longer exists.** A table deleted while Split was hidden, or
  before its form came back, is named gone under the field, and Split Table says to choose a table that
  exists.
- **Merge, Split and Export use the Hub's table field (`<tlc-table-field>`).** Browse…, or a
  double-click in an empty table field, opens Browse Tables, which opens at the table the field holds.
  These three now need Hub 1.2.0 (`min_frontend_version`); an older Hub shows them disabled with an
  update badge. Import renders its `table_picker` fields the same way, though no format has one yet.
- **Image Metrics adds tables with a table field instead of "+ Add Table".** The field sits under the
  list of chosen tables: a table picked there, by Browse…, a double-click or a pasted URL and Enter,
  joins the list and the field empties for the next. Browse Tables marks the tables already in the
  list as this field's selection ("Added"). A URL can now be pasted; before, the picker was the only way in. Image Metrics now
  needs Hub 1.2.0.

- **Run results can be closed, and look the same in every plugin.** Import, Export, Merge, Split and
  Image Metrics draw their result with the Hub's shared result box (`PLUGIN_API.showResult`), which
  has a close button (✕). Image Metrics' own banner is gone, and so is the second copy of it that a
  run could leave behind. On a frontend that predates the shared box, the result shows its message
  and links without the details or the close button.
- **Importer: no Hugging Face dependencies.** Its extra no longer installs `datasets` and `transformers`,
  which nothing in the importer used. Its descriptions name the formats it imports (CSV, Excel, COCO, YOLO,
  image folders) instead of Parquet and Hugging Face, which it never read; Hugging Face imports are the
  huggingface plugin's.
- **Every plugin in this distribution can run on a node.** Importer, Exporter, Merger, Splitter,
  Table Statistics and Image Metrics declare `remote_capable`, so a host accepts a node target for
  them as well as itself: the work runs beside its data and on a larger machine. The host still
  refuses a node run whose project root would land on that node's own disk. An import's missing-path
  and permission messages now name the machine the import ran on instead of saying imports always
  run on the host.
- Lock the staged 3lc 3.5.0.dev149866 and SDK 0.5.0.20261007121635.34.1; require the staged core
  directly (`3lc>=3.5.0.dev149866,<4.0.0`) and resolve it from the `staging` index alongside the SDK.
- CI also runs on pull requests into, and pushes to, `config-service-poc`.
- **Merger: writes under the job's project root.** The merged table goes under the root the host
  stamps into the job (`ctx.project_root_url`) instead of the worker's configured root, so a merge
  on a remote node lands where the deployment writes projects.
- Require SDK 0.5 and use the verified private CloudRepo snapshot for POC development and CI.
- Manual release workflows default to build-only. Publishing uses private CloudRepo;
  distribution and all six plugin manifest versions advance together, including on reruns.
  Built wheels are checked before publication so the Hub can identify staged plugin updates.
- Resolve the plugin SDK from the explicit `staging` index declared in `pyproject.toml`; developers
  and CI set only `UV_INDEX_STAGING_USERNAME` / `UV_INDEX_STAGING_PASSWORD`.

### Fixed

- **Import: COCO's Annotations Path can pick a .json file in Browse again.** The field takes a JSON file
  or a folder of them, but it was a folder picker, and since the Browse panel became a file chooser a
  folder picker dims its files. It now asks for either (`mode: "any"`): a click on a file picks it, and
  "Select this folder" picks the folder shown.
- **Export: Deselect all no longer exports every column.** An empty column list reached the server as
  no `columns`, which it reads as all of them; Export now waits for a ticked column. A column list read
  for an earlier table can no longer go out with the table that replaced it.
- **Merge: a table changed after a successful column check no longer leaves Merge Tables enabled**
  until the new check answers, and a change while a merge runs no longer re-enables it.
- **Split: a split cancelled from the Queue no longer leaves Split Table disabled** until the page is
  reloaded; the page says "Split cancelled."
- **Split: a Random Seed of 0 is used as 0.** The page and the job both replaced it with 42, so a seed-0
  split was the seed-42 split and its result said seed 42. A blank seed still means 42.
- **Image Metrics: Compute Metrics stays disabled while metrics are computed.** Changing the metric or
  table selection during a run re-enabled it. When no job could be started at all, it stayed disabled
  until a reload; the page now says "Not started" and enables it again.
- **Image Metrics runs until every table's job has ended.** With several tables, the first job to end
  made the page look idle while the others ran: Cancel went away, and Compute Metrics could start them
  again. Cancel now stops every table's job, the bar shows the run's progress ("1 of 3 tables done"),
  and each table's result is shown, not only the last. Cancel also ends the run with one table, where the
  page waited until a reload. Another tab's Image Metrics jobs no longer end this page's run, and a page
  opened while jobs run follows all of them, not only the first.
- **Import: the CSV wizard no longer starts an import without its names.** A missing project or
  dataset name, or table to extend, reached the job, which refused it. With a COCO annotations file
  named directly, Import stayed disabled after detection filled the images folder, until another field
  changed.
- **Import: a YOLO or COCO import uses only the splits read from the path it is given.** A YOLO YAML
  that could not be read, or lists no train, val or test split, imported the train split alone as if
  it were the dataset; it is now reported under the path, and Import stays disabled ("Choose a YAML
  file that can be read to enable Import YOLO Dataset."). A changed YAML or annotations path clears
  the previous path's splits at once, and Import waits until the new path is read, so they are no
  longer sent with it; an answer for an earlier path is ignored. Leaving the path field without
  changing it no longer reads it again and ticks every split.
- Import success messages show `initial` when the table name is left blank.
- **Table Statistics stops polling when SDK initialization fails.** An activation or import
  failure now completes the statistics request with an error instead of leaving its spinner running.
- **Table Statistics retries a failed table on the next request.** A statistics session that ended
  in an error is returned to the poll that finishes it and then dropped, so the next request reads
  the table again instead of serving the cached error until `reset=1` or a worker restart. When the
  S3 read failed because the compute service has no AWS credentials (the AWS SDK's "the credential
  provider was not enabled"), the error starts with a sentence saying so and naming the fix: set
  `AWS_PROFILE` or access keys in the compute service's environment and restart it.
- **Image Metrics imports on a worker without a home directory.** Its legacy config folder is resolved
  when a config store is built, not at import, as the SDK resolves its own config root; without a home
  the store raises the SDK's `ConfigRootUnavailable` instead of the plugin failing to load.
- Import failures (a bad path, an existing table, a failed executor) now surface a clean,
  one-line message with no worker traceback attached. A missing or unreadable input path names
  the path.

### Added

- **Image Metrics: Mean Red, Mean Green and Mean Blue.** Three metrics in the Color category, each
  the mean of one channel over the image's pixels (0-255), so an image's color cast, a source with
  its own white balance, or an image saved in BGR order stands out when they are charted side by
  side. A grayscale image gets three equal means.
- **Importer: locations may be bucket URLs.** A project can be created "in this computer" or at the
  bucket root the deployment names. A cloud project requires a durable cloud alias; a local default
  alias is refused with a reason. Import never relocates the source. Every
  table an import wrote is reported below the form that wrote it, with the shared ending in all
  three places the importer reports a table.

## [0.2.4] - 2026-09-07

### Changed
- Requires plugin SDK `>=0.3.3`, which raises the `3lc` floor to 3.3.0 so every plugin venv
  resolves the current 3lc release. The umbrella declares no `3lc` dependency of its own; the
  data plane arrives through the SDK.

### Fixed
- The COCO importer's Table Name field no longer becomes stuck on "initial" once a multi-split
  dataset is detected. It stays editable, and the value you enter is applied to every split's
  table (only the dataset name differs per split, e.g. `coco_train`, `coco_val`).
- The COCO importer no longer duplicates path segments when a dataset's `file_name` values
  already include subdirectories (e.g. `train/images/001.jpg`) that overlap with the supplied
  Images Folder. It now checks the annotations against the filesystem and strips the overlapping
  segment before import.

## [0.2.3] - 2026-08-31

### Changed
- Required text inputs on the Import, Export, Merge and Split pages now carry the `required`
  attribute alongside a placeholder, so the Hub's shared required-field cue (the muted wash that
  clears once a value is entered) applies to them the same way it does everywhere else in the Hub.
  The importer's own amber "guide pulse" on the next empty field is gone in favour of that shared
  cue; the form still auto-focuses the first missing field when it opens.
- The Merge page no longer marks Output Table Name as required — leaving it blank auto-names the
  table, and the label now says so consistently.
- The hero "what this does" badges use the host's shared `.plugin-hero-badge` styling instead of
  inline styles, so they render as flat, non-interactive tiles in both themes (the inline
  background and shadow made them look like clickable cards in dark mode). Requires a Hub
  frontend that styles `.plugin-hero-badge` itself.
- Image Metrics launches its jobs through the SDK's `PluginJobs.start` instead of a hand-rolled
  `POST /run`. Each job is still attributed to its own table's project; when the table's project
  is unknown the job now falls back to the project page it was launched from, so it appears in
  that project's Queue & Progress panel. When the host answers that the plugin environment is
  still being built (or its build failed), the log says so instead of failing on a missing job id.

## [0.2.2] - 2026-08-27

### Added
- The Merge Tables page now checks schema compatibility before you can start a merge: it
  loads both tables' columns (via a new `/api/plugins/merger/columns` route) and keeps the merge
  button disabled until two distinct tables are chosen, the output project/dataset resolve, and
  the columns match. When they don't, it blocks the merge and names the differing columns inline
  (e.g. "only in A: segmentations; only in B: bbs") instead of letting a doomed merge start.
- The Import and Image Metrics pages now pick up a job that is already queued or running
  when you navigate back to them, instead of showing the empty form as if nothing were
  happening: a compact "job running — watch it in the Queue" notice with the live status,
  and the result (or failure message) when it finishes. Previously a long import or metrics
  run was only visible from the page you started it on, until you found it in the Queue.
- Image Metrics reports its output table as the job's result, so the generic Queue card now
  has an Open link for it like the importer, merger, and splitter already had.

### Changed
- Built against plugin SDK 0.3 (`3lc-compute-plugin-sdk>=0.3.1,<0.4.0`, pinned without the
  deprecated `[shared]` extra — since 0.3.1 the SDK brings the `3lc` data plane itself):
  `ctx.result(url)` is positional, and the shared `PluginJobs` client is injected by the SDK's `/ui` handler, so
  the plugins no longer prepend it themselves. Hosts and frontends on the 0.3 contract show a
  failed job's message on the generic Queue card; the plugin pages read it from the same
  field (falling back to the older status-line placement on older hosts).
- The exporter's destination-folder picker now uses the shared browse widget's output mode
  (`purpose: 'output'`): it lists all folders and flags non-writable ones, instead of hiding
  inaccessible folders the way input pickers now do. Input pickers keep the default behaviour.
- The importer's Table Name field is greyed out during a multi-split YOLO or COCO import
  (each split already gets its own dataset name, so a shared table name isn't disambiguating
  anything) instead of looking like it needs a distinct value per split.
- The splitter now shows a "View in Project" link on a successful split, matching the importer,
  merger, and image-metrics plugins — it previously had no way to navigate to the resulting
  tables from the result panel.

### Fixed
- Merge Tables no longer leaves the **Merge Tables** button disabled when two tables with
  matching schemas are selected. The output project/dataset are now read from the loaded
  table object on the backend (`/api/plugins/merger/columns` returns `project_name` and
  `dataset_name`) instead of string-parsing the table URL for a `projects/` segment that real
  table URLs don't contain — so the output naming resolves and the button enables. URL parsing
  remains only as an instant pre-fetch display fallback.
- A failed merge now surfaces a concise, plain-language message (e.g. the tables' columns don't
  match) instead of a raw exception carrying the underlying `tlc` schema-key dump. Expected
  failures use the SDK's clean job-failure path, so they no longer appear as unhandled worker
  tracebacks in the logs either.
- The exporter's column list (CSV/Excel formats) now labels float columns as **number**
  instead of **other**. The classifier read the column type out of the schema's serialized
  JSON, but `tlc` omits default-valued fields there and float32 is the default scalar type —
  so every plain float column (image metrics, width/height, and the like) fell through to
  "other". It now reads the live schema object first, which also makes the old
  `col_name == "weight"` special case unnecessary. (#17)
- Merge Tables now describes and performs its operation truthfully as a **vertical join
  (row concatenation)** — stacking the selected tables' rows into one table — instead of the
  previous, incorrect "column join by row index" labelling (the underlying operation was always
  vertical). Removed the bogus equal-row-count constraint (vertical join does not require it) and
  the disabled "Union (Row Concatenation) — coming soon" option (that behavior *is* what the
  plugin does). Schema-incompatibility failures now surface a clear, actionable message.
- The COCO importer's Annotations Path field now lets you select a folder from the browse
  dialog, not just individual JSON files — the field already accepted a folder (auto-detecting
  splits/types), but the widget's `mode` was locked to `"file"`, which never offered a "Select
  This Folder" option. Individual `.json` file selection still works the same as before.
- The COCO importer no longer crashes with a raw `OSError: Is a directory` traceback when a
  folder doesn't auto-detect (client-side detection failed silently, leaving an unresolved
  folder path submittable). The backend now re-resolves the folder itself — importing directly
  when there's exactly one split, or raising a clear, actionable error (no JSON files found;
  multiple types/splits need the picker) instead of ever handing a directory to `tlc`. The UI
  also now surfaces detection failures inline instead of silently hiding the splits panel, and
  blocks "Ready" until the path actually resolves.

## [0.2.1] - 2026-08-21

### Changed
- Packaging: added a PyPI project README (`README-wheel.md`) and tightened the distribution
  description. No functional or contract change.

## [0.2.0] - 2026-08-18

### Added
- Importer and exporter adopt the SDK's shared data-source picker (7 importer fields across
  5 formats, plus the exporter output path): one consistent browse/upload widget instead of
  bespoke `file_upload`/`text` fields, with the importer's ad-hoc upload route promoted to
  the SDK's shared `/browse` + `/upload-temp` handlers. Requires SDK 0.2.2 (#9).
- CI: ruff lint/format gate, lockfile freshness check (`uv lock --check`), and a pytest suite
  covering manifests, import formats, and plugin-class instantiation; `uv.lock` is now
  committed (#9).

### Changed
- Exports run as host-managed jobs instead of one held request, so long exports (a YOLO
  export copies every image) survive request timeouts and report progress through the
  generic queue panel (#10).
- **Distribution moved to PyPI**: `3lc-compute-plugins` is now published to public
  [PyPI](https://pypi.org/project/3lc-compute-plugins/) via Trusted Publishing; the private
  CloudRepo index (pypi.3lc.ai) is no longer needed to install the plugins. Manual prerelease
  builds keep publishing to CloudRepo for a grace period (#9).
- All dependencies resolve from public PyPI: `3lc` (its home since the 3.2 rust release, #11)
  and the plugin SDK (`3lc-compute-plugin-sdk[shared]>=0.2.2,<0.3.0`, on PyPI since 0.2.2) —
  no custom package indexes remain (#9).

### Fixed
- User-typed paths are normalized at every ingress (`~` expands, bare-relative paths are
  rejected), and CSV/XLSX exports expand URL aliases to absolute paths — exported files no
  longer carry 3LC-internal alias tokens or user-relative paths (#9).
- Export jobs are attributed to the exported table's own project (falling back to the
  launch context), so they appear in that project's Queue & Progress stacks — previously
  a bare sidebar launch ran the job unattributed and the panel's project filter hid it
  from every view (#9).
- Splitter and image-metrics jobs get the same table-project attribution: the splitter
  relied on the launch-context default (empty on a bare sidebar launch), and image-metrics
  bypassed the SDK job tracker entirely so every one of its jobs ran unattributed (#9).

## [0.1.2] - 2026-07-03

### Fixed
- Per-plugin manifest versions and the distribution version are bumped together, so the version
  a plugin card reports matches the installed distribution.

## [0.1.1] - 2026-07-03

### Fixed
- Corrected the `requires_gpu` flag on the image-metrics plugin, so it is classified and queued
  as a CPU workload.

### Changed
- The plugin SDK dependency is resolved from the public package index under its final name
  `3lc-compute-plugin-sdk` (was a git pin).

## [0.1.0] - 2026-06-30

First release: the open, first-party plugins for the 3LC compute service as a single umbrella
distribution built against the public `3lc-compute-plugin-sdk`.

### Added
- Six venv-isolated plugins, each behind its own extra:
  - `tlc_plugin_importer` — import CSV/Parquet/COCO/… (`[importer]`)
  - `tlc_plugin_exporter` — export CSV/XLSX/YOLO/COCO/… (`[exporter]`)
  - `tlc_plugin_merger` — merge two tables (`[merger]`)
  - `tlc_plugin_splitter` — train/val/test splits (`[splitter]`)
  - `tlc_plugin_table_statistics` — per-column stats + thumbnails (`[table_statistics]`)
  - `tlc_plugin_image_metrics` — image-quality metric columns (`[image_metrics]`)

### Changed
- The heavy GPU plugins (timm, SAM3, YOLO) moved out to their own dedicated repositories
  (`3lc-compute-plugin-timm`, `3lc-compute-plugin-sam3`, `3lc-compute-plugin-yolo`) and are no
  longer part of this distribution.
