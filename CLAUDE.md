# 3lc-compute-plugins — agent & contributor orientation

This repo is the first-party, Apache-2.0 plugin collection for the 3LC compute service, packaged as
a single **umbrella distribution** `3lc-compute-plugins`, built against the public
[`3lc-compute-plugin-sdk`](https://github.com/3lc-ai/3lc-compute-plugin-sdk). The umbrella is a
packaging choice —
the host discovers plugins by scanning a folder Source (`src/`), not by repo shape.

## Layout

```
pyproject.toml             # the one distribution: 3lc-compute-plugins
src/
  tlc_plugin_<name>/       # one package per plugin (import name tlc_plugin_<name>)
    __init__.py            # the plugin class — behavior only
    plugin.toml            # manifest — host reads it WITHOUT importing (id, ui, runtime.*)
    ui.html, ...           # data files live inside the package (bundled in the wheel)
```

One `pyproject.toml` declares **all** plugins:
- **base `dependencies`** = the SDK floor ONLY (`3lc-compute-plugin-sdk`). Every plugin here is
  `venv`-isolated, so NO plugin deps live in the base — this distribution is never installed into
  the host venv.
- **per-plugin extras** (`[importer]`/`[exporter]`/`[merger]`/`[splitter]`/`[table_statistics]`/
  `[image_metrics]`) = each plugin's deps, installed ONLY into that plugin's provisioned
  venv. `merger` has no deps of its own: its extra only asks for the SDK its request model needs.
- **`[project.entry-points."tlc_compute.plugins"]`** = one entry per plugin, supporting the optional
  installed-package discovery path. The primary path is a **folder Source** pointed at `src/`: the
  host reads each bundled `plugin.toml` without importing and provisions a venv installing the
  `provision_extra` named in the manifest.

These are real installable packages (resolved from site-packages).

## The rules — do not break these

1. **Touch the host only through the SDK.** A plugin imports `tlc_plugin_sdk` and nothing
   from `tlc_compute` (the host). The mental test: *could this build against just the SDK wheel, with
   the host source deleted?* It must.
2. **Every plugin's deps are its own venv, never the host venv.** Each plugin here is `venv`-isolated
   and provisioned into its own environment from its extra; nothing in this repo installs into the
   host venv. (`host`-mode is reserved for plugins that ship with the service itself.)
3. **Metadata lives in `plugin.toml`, not on the class.** No `register()` at import; the class is
   behavior-only. The host stamps display identity from the manifest.
4. **Custom events / routes are plugin-private.** Use the generic job channel
   (`progress`/`metric`/`result`) for anything the shell renders; `ctx.emit` + your own `ui.html`
   for plugin-specific UI.

## Versioning

The **distribution** versions as a whole (`[project] version` in the umbrella `pyproject.toml`).
Each plugin still declares its own `plugin.toml` `version` + `min_service_version` /
`min_frontend_version` floors — that's the compatibility contract the host reads. The dist pins the
SDK via `3lc-compute-plugin-sdk>=X,<Y`. SemVer throughout (the SDK's 0.x contract line is
additive-only — see its README → Status).

## Dev setup

The POC lockfile resolves the staged 3lc core and SDK 0.9 from the private staging index (the explicit `staging` index
in pyproject.toml); other dependencies use PyPI. Set `UV_INDEX_STAGING_USERNAME` /
`UV_INDEX_STAGING_PASSWORD` as shown in README.md. For local SDK development,
use an uncommitted editable overlay. Do not commit path sources or credentials.

```bash
uv sync                       # SDK floor only
uv sync --extra importer      # one plugin's deps (exactly what the host provisions into its venv)
uvx ruff check . && uvx ruff format --check .   # what CI runs (ruff>=0.15,<0.16)
uv sync --group dev && uv run ty check         # type check; config in ty.toml
```

## Where the rest of the context lives

The plugin contract and the author guide live in `3lc-compute-plugin-sdk` (`docs/plugin-guide.md`,
published at <https://3lc-ai.github.io/3lc-compute-plugin-sdk/>). Read those for the "why" and for
how to build a plugin against the contract.

## Conventions

Python 3.11+, uv, Hatchling, Litestar route handlers (`get_route_handlers()`), Ruff (line-length
120), ty for type checking (blocking in CI). Google-style docstrings. SPDX header on new files
(`# Copyright <year> 3LC Inc.` / `# SPDX-License-Identifier: Apache-2.0`).
