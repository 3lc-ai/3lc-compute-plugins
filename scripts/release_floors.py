# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Write the release floors of first-party requirements into ``pyproject.toml`` before a release build.

The first-party requirements are ``3lc`` and ``3lc-compute-plugin-sdk``. In source, each names the line it
builds against with a ``>=X.Y.Z.dev0`` floor, so staged builds of that line resolve. A release must only
require released versions, so on a release tag this script:

- rewrites each first-party ``>=X.Y.Z.dev0`` floor to ``>=X.Y.Z``;
- refuses a first-party requirement that names, with any operator, a pre-release, a local version or a
  version with more than three release segments (a build stamp such as ``3.5.0.20261126151233``);
- refuses when a version the rewritten requirement needs (the version of its ``>=``, ``>``, ``==``,
  ``~=`` or ``===`` specifiers) has no unyanked file on PyPI, or when PyPI cannot be read;
- re-parses the rewritten file and checks it before writing it.

With ``--lock uv.lock`` it first refuses a lock that takes a first-party package from an index other than
PyPI, so the release is tested against the released first-party versions it requires.

Run it on Python 3.11+ with ``packaging`` available, for instance
``uv run --no-project --python 3.12 --with packaging python scripts/release_floors.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

FIRST_PARTY = frozenset({"3lc", "3lc-compute-plugin-sdk"})
PYPI_RELEASE_JSON = "https://pypi.org/pypi/{name}/{version}/json"
PYPI_REGISTRY = "https://pypi.org/simple"
NEEDS_RELEASE = frozenset({">=", ">", "==", "~=", "==="})
ATTEMPTS = 2

_DEV0_FLOOR = re.compile(r">=\s*(\d+\.\d+\.\d+)\.dev0(?![\w.])")


class ReleaseFloorError(Exception):
    """A first-party requirement that a release must not carry."""


class PyPIError(Exception):
    """PyPI could not be read."""


def _requirements(pyproject: dict[str, Any]) -> list[str]:
    project = pyproject.get("project")
    if not isinstance(project, dict):
        return []
    found: list[str] = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        found.extend(extra)
    return found


def _with_requirements(pyproject: dict[str, Any], rewritten: dict[str, str]) -> dict[str, Any]:
    """Return a copy of ``pyproject`` with its requirements replaced as ``rewritten`` maps them."""
    expected = copy.deepcopy(pyproject)
    project = expected.get("project")
    if not isinstance(project, dict):
        return expected
    if "dependencies" in project:
        project["dependencies"] = [rewritten.get(r, r) for r in project["dependencies"]]
    for name, extra in project.get("optional-dependencies", {}).items():
        project["optional-dependencies"][name] = [rewritten.get(r, r) for r in extra]
    return expected


def _is_first_party(requirement: str) -> bool:
    return canonicalize_name(Requirement(requirement).name) in FIRST_PARTY


def _release_version(requirement: Requirement) -> None:
    """Refuse a specifier of ``requirement`` whose version a release must not name."""
    for spec in requirement.specifier:
        try:
            version = Version(spec.version.removesuffix(".*"))
        except InvalidVersion:
            msg = f"{str(requirement)!r} names a version that is not PEP 440: {spec}"
            raise ReleaseFloorError(msg) from None
        if version.is_prerelease:
            msg = f"{str(requirement)!r} names a pre-release: {spec}"
            raise ReleaseFloorError(msg)
        if version.local is not None:
            msg = f"{str(requirement)!r} names a local version: {spec}"
            raise ReleaseFloorError(msg)
        if len(version.release) > 3:
            msg = f"{str(requirement)!r} names a version with more than three release segments: {spec}"
            raise ReleaseFloorError(msg)


def rewrite_floors(text: str) -> tuple[str, list[Requirement]]:
    """Return ``text`` with first-party ``>=X.Y.Z.dev0`` floors raised to ``>=X.Y.Z``, and those requirements.

    Raises:
        ReleaseFloorError: A first-party requirement names a version a release must not name, or the rewritten
            text does not parse to the expected requirements.
    """
    parsed = tomllib.loads(text)
    originals = _requirements(parsed)
    rewritten = {original: _DEV0_FLOOR.sub(r">=\1", original) for original in originals if _is_first_party(original)}
    for original, released in rewritten.items():
        if released == original:
            continue
        quoted = re.compile(r"([\"'])" + re.escape(original) + r"\1")
        text, count = quoted.subn(lambda m: m.group(1) + released + m.group(1), text)
        if count == 0:
            msg = f"found no quoted {original!r} in pyproject.toml to rewrite"
            raise ReleaseFloorError(msg)

    first_party = [Requirement(rewritten[original]) for original in originals if original in rewritten]
    for requirement in first_party:
        _release_version(requirement)

    try:
        actual = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        msg = f"the rewritten pyproject.toml does not parse: {error}"
        raise ReleaseFloorError(msg) from None
    if actual != _with_requirements(parsed, rewritten):
        msg = "the rewrite changed pyproject.toml beyond its requirements; edit the floors by hand"
        raise ReleaseFloorError(msg)
    return text, first_party


def needed_releases(requirements: Iterable[Requirement]) -> list[tuple[str, str]]:
    """Return ``(name, version)`` for each version among ``requirements`` that must be released."""
    return [
        (req.name, spec.version.removesuffix(".*"))
        for req in requirements
        for spec in req.specifier
        if spec.operator in NEEDS_RELEASE
    ]


def _get_json(url: str) -> object | None:
    """Return the JSON at ``url``, or ``None`` when PyPI answers 404."""
    last: Exception | None = None
    for _ in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data: object = json.load(response)
                return data
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            last = error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            last = error
    msg = f"could not read {url}: {last}"
    raise PyPIError(msg)


def pypi_released(name: str, version: str) -> bool:
    """Return whether PyPI has ``version`` of ``name`` with at least one file that is not yanked.

    Raises:
        PyPIError: PyPI could not be read, or answered with an unexpected shape.
    """
    url = PYPI_RELEASE_JSON.format(name=quote(name), version=quote(version))
    data = _get_json(url)
    if data is None:
        return False
    info = data.get("info") if isinstance(data, dict) else None
    files = data.get("urls") if isinstance(data, dict) else None
    found = info.get("version") if isinstance(info, dict) else None
    if not isinstance(found, str) or not isinstance(files, list) or not all(isinstance(f, dict) for f in files):
        msg = f"unexpected response from {url}"
        raise PyPIError(msg)
    try:
        same = Version(found) == Version(version)
    except InvalidVersion:
        msg = f"unexpected version {found!r} from {url}"
        raise PyPIError(msg) from None
    return same and any(f.get("yanked") is False for f in files)


def check_released(requirements: Iterable[Requirement], released: Callable[[str, str], bool] = pypi_released) -> None:
    """Refuse a first-party requirement that needs a version PyPI does not have.

    Raises:
        ReleaseFloorError: A needed version has no unyanked file on PyPI.
        PyPIError: PyPI could not be read.
    """
    for name, version in needed_releases(requirements):
        if not released(name, version):
            msg = (
                f"{name} {version} is not released on PyPI; release it before this package. Right after an "
                "upload PyPI can still answer 404 from its cache: then rerun this job"
            )
            raise ReleaseFloorError(msg)


def check_lock(text: str) -> None:
    """Refuse a ``uv.lock`` that lacks a first-party package or takes one from an index other than PyPI.

    Raises:
        ReleaseFloorError: The lock does not parse, lacks a first-party package, or locks one from another source.
    """
    try:
        lock = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        msg = f"uv.lock does not parse: {error}"
        raise ReleaseFloorError(msg) from None
    packages = lock.get("package", [])
    found: set[str] = set()
    for package in packages if isinstance(packages, list) else []:
        if not isinstance(package, dict):
            continue
        name = canonicalize_name(str(package.get("name", "")))
        if name not in FIRST_PARTY:
            continue
        found.add(name)
        source = package.get("source")
        registry = source.get("registry") if isinstance(source, dict) else None
        if not isinstance(registry, str) or registry.rstrip("/") != PYPI_REGISTRY:
            msg = (
                f"uv.lock takes {name} {package.get('version')} from {source}, not from PyPI; drop its "
                "[tool.uv.sources] entry and relock against PyPI before the release"
            )
            raise ReleaseFloorError(msg)
    missing = sorted(FIRST_PARTY - found)
    if missing:
        msg = f"uv.lock locks no {', '.join(missing)}"
        raise ReleaseFloorError(msg)


def main(argv: list[str] | None = None, released: Callable[[str, str], bool] = pypi_released) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pyproject", nargs="?", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--lock", type=Path, help="a uv.lock that must take first-party packages from PyPI")
    args = parser.parse_args(argv)
    path: Path = args.pyproject
    try:
        if args.lock is not None:
            check_lock(args.lock.read_text(encoding="utf-8"))
        text, first_party = rewrite_floors(path.read_text(encoding="utf-8"))
        check_released(first_party, released)
    except (ReleaseFloorError, PyPIError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    path.write_text(text, encoding="utf-8")
    for requirement in first_party:
        print(f"release requirement: {requirement}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
