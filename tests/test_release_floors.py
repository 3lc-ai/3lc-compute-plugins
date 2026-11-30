# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The release job's floor rewrite: a released wheel requires only released first-party versions."""

from __future__ import annotations

import email.message
import importlib.util
import io
import json
import subprocess
import sys
import textwrap
import urllib.error
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "release_floors.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_floors", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rf = _load()


def _pyproject(*deps: str) -> str:
    lines = "\n".join(f'    "{dep}",' for dep in deps)
    return textwrap.dedent(
        """\
        [project]
        name = "demo"
        version = "0.7.0"
        dependencies = [
        {lines}
        ]
        """
    ).format(lines=lines)


def _released(*releases: str) -> Callable[[str, str], bool]:
    """Answer as PyPI would with ``releases`` (``"name version"``) released."""
    return lambda name, version: f"{name} {version}" in releases


def test_dev0_floor_becomes_the_release_floor() -> None:
    text, reqs = rf.rewrite_floors(_pyproject("uvicorn>=0.34.0", "3lc[pandas]>=3.5.0.dev0,<4.0.0"))
    assert '"3lc[pandas]>=3.5.0,<4.0.0",' in text
    assert '"uvicorn>=0.34.0",' in text
    assert [str(r) for r in reqs] == ["3lc[pandas]<4.0.0,>=3.5.0"]


def test_released_floor_is_left_as_it_is() -> None:
    source = _pyproject("3lc[pandas]>=3.5.0,<4.0.0")
    text, _ = rf.rewrite_floors(source)
    assert text == source


def test_other_packages_are_not_touched() -> None:
    source = _pyproject("litestar>=2.22.0.dev0,<3.0.0", "3lc>=3.5.0.dev0")
    text, reqs = rf.rewrite_floors(source)
    assert '"litestar>=2.22.0.dev0,<3.0.0",' in text
    assert '"3lc>=3.5.0",' in text
    assert [r.name for r in reqs] == ["3lc"]


def test_sdk_dev0_floor_becomes_the_release_floor() -> None:
    source = _pyproject("3lc>=3.5.0.dev0,<4.0.0", "3lc-compute-plugin-sdk>=0.7.0.dev0,<0.8.0")
    text, reqs = rf.rewrite_floors(source)
    assert '"3lc>=3.5.0,<4.0.0",' in text
    assert '"3lc-compute-plugin-sdk>=0.7.0,<0.8.0",' in text
    assert [str(r) for r in reqs] == ["3lc<4.0.0,>=3.5.0", "3lc-compute-plugin-sdk<0.8.0,>=0.7.0"]


def test_optional_dependencies_are_rewritten() -> None:
    source = _pyproject("uvicorn") + '\n[project.optional-dependencies]\nfull = ["3lc>=3.5.0.dev0"]\n'
    text, _ = rf.rewrite_floors(source)
    assert 'full = ["3lc>=3.5.0"]' in text


@pytest.mark.parametrize(
    "dep",
    [
        "3lc[pandas]>=3.5.0.dev154037,<4.0.0",
        "3lc[pandas]>=3.5.0b1,<4.0.0",
        "3lc[pandas]>=3.5.0rc1",
        "3lc[pandas]>=3.5.0.20261126151233",
        "3lc[pandas]>=3.5.0.1",
        "3lc==3.5.0.dev3",
        "3lc~=3.5.0rc1",
        "3lc>3.5.0a1",
        "3lc<=3.5.0.dev5",
        "3lc!=3.5.0b2",
        "3lc==3.5.0+local",
        "3lc~=3.5.0.20261126151233",
        "3lc===foo",
        "3lc-compute-plugin-sdk>=0.7.0.20261120163521,<0.8.0",
        "3lc-compute-plugin-sdk>=0.7.0.dev6601,<0.8.0",
        "3lc-compute-plugin-sdk==0.7.0.20261105090439.58.1",
    ],
)
def test_refuses_a_floor_that_is_not_a_release(dep: str) -> None:
    with pytest.raises(rf.ReleaseFloorError):
        rf.rewrite_floors(_pyproject(dep))


def test_refuses_a_floor_not_on_pypi() -> None:
    _, reqs = rf.rewrite_floors(_pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0"))
    with pytest.raises(rf.ReleaseFloorError, match=r"3lc 3\.5\.0 is not released on PyPI"):
        rf.check_released(reqs, _released("3lc 3.4.2", "3lc 3.5.0b3"))
    rf.check_released(reqs, _released("3lc 3.4.2", "3lc 3.5.0"))


def test_refuses_an_sdk_floor_not_on_pypi() -> None:
    _, reqs = rf.rewrite_floors(_pyproject("3lc>=3.5.0.dev0", "3lc-compute-plugin-sdk>=0.7.0.dev0,<0.8.0"))
    with pytest.raises(rf.ReleaseFloorError, match=r"3lc-compute-plugin-sdk 0\.7\.0 is not released on PyPI"):
        rf.check_released(reqs, _released("3lc 3.5.0", "3lc-compute-plugin-sdk 0.6.2"))
    rf.check_released(reqs, _released("3lc 3.5.0", "3lc-compute-plugin-sdk 0.7.0"))


@pytest.mark.parametrize("dep", ["3lc==3.5.0", "3lc~=3.5.0", "3lc>3.5.0", "3lc===3.5.0", "3lc>=3.4.0,<3.5.0,!=3.4.1"])
def test_every_needed_version_is_checked_on_pypi(dep: str) -> None:
    _, reqs = rf.rewrite_floors(_pyproject(dep))
    with pytest.raises(rf.ReleaseFloorError, match="not released on PyPI"):
        rf.check_released(reqs, _released("3lc 3.4.1"))


def test_excluded_and_upper_versions_need_no_release() -> None:
    _, reqs = rf.rewrite_floors(_pyproject("3lc>=3.4.0,<3.6.0,!=3.4.1,<=3.5.9"))
    assert rf.needed_releases(reqs) == [("3lc", "3.4.0")]


def test_duplicate_requirement_is_rewritten_everywhere() -> None:
    source = _pyproject("3lc>=3.5.0.dev0") + '\n[project.optional-dependencies]\nfull = ["3lc>=3.5.0.dev0"]\n'
    text, reqs = rf.rewrite_floors(source)
    assert ".dev0" not in text
    assert [str(r) for r in reqs] == ["3lc>=3.5.0", "3lc>=3.5.0"]


def test_single_quotes_spaces_markers_and_name_spelling() -> None:
    source = textwrap.dedent(
        """\
        [project]
        name = "demo"
        dependencies = ['3LC[pandas] >= 3.5.0.dev0 ; python_version >= "3.11"']
        """
    )
    text, reqs = rf.rewrite_floors(source)
    assert """'3LC[pandas] >=3.5.0 ; python_version >= "3.11"'""" in text
    assert [r.name for r in reqs] == ["3LC"]


def test_rewrite_outside_the_requirements_is_refused() -> None:
    source = _pyproject("3lc>=3.5.0.dev0") + '\n[tool.x]\nkeep = "3lc>=3.5.0.dev0"\n'
    with pytest.raises(rf.ReleaseFloorError, match="beyond its requirements"):
        rf.rewrite_floors(source)


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _release_json(version: str, *yanked: bool) -> bytes:
    files = [{"filename": f"3lc-{version}-{i}.whl", "yanked": y} for i, y in enumerate(yanked)]
    return json.dumps({"info": {"version": version}, "urls": files}).encode()


def _urlopen(*answers: bytes | Exception) -> tuple[Callable[..., _Response], list[str]]:
    calls: list[str] = []
    pending = list(answers)

    def urlopen(url: str, timeout: float) -> _Response:
        calls.append(url)
        answer = pending.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Response(answer)

    return urlopen, calls


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://pypi.org", code, "error", email.message.Message(), None)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (_release_json("3.5.0", False), True),
        (_release_json("3.5.0", True, False), True),
        (_release_json("3.5.0", True, True), False),
        (_release_json("3.5.0"), False),
        (_release_json("3.5.1", False), False),
    ],
)
def test_pypi_released_reads_unyanked_files(monkeypatch: pytest.MonkeyPatch, answer: bytes, expected: bool) -> None:
    urlopen, calls = _urlopen(answer)
    monkeypatch.setattr(rf.urllib.request, "urlopen", urlopen)
    assert rf.pypi_released("3lc", "3.5.0") is expected
    assert calls == ["https://pypi.org/pypi/3lc/3.5.0/json"]


def test_pypi_released_is_false_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    urlopen, calls = _urlopen(_http_error(404))
    monkeypatch.setattr(rf.urllib.request, "urlopen", urlopen)
    assert rf.pypi_released("3lc", "3.5.0") is False
    assert len(calls) == 1


def test_pypi_released_retries_once(monkeypatch: pytest.MonkeyPatch) -> None:
    urlopen, calls = _urlopen(_http_error(503), _release_json("3.5.0", False))
    monkeypatch.setattr(rf.urllib.request, "urlopen", urlopen)
    assert rf.pypi_released("3lc", "3.5.0") is True
    assert len(calls) == 2


@pytest.mark.parametrize(
    "answers",
    [
        (_http_error(503), _http_error(500)),
        (urllib.error.URLError("no route"), TimeoutError("timed out")),
        (b"not json", b"not json"),
        (b'{"info": {}}',),
        (b'{"info": {"version": "3.5.0"}, "urls": "x"}',),
    ],
)
def test_pypi_errors_are_reported(monkeypatch: pytest.MonkeyPatch, answers: tuple[bytes | Exception, ...]) -> None:
    urlopen, _ = _urlopen(*answers)
    monkeypatch.setattr(rf.urllib.request, "urlopen", urlopen)
    with pytest.raises(rf.PyPIError):
        rf.pypi_released("3lc", "3.5.0")


def test_main_exits_1_when_pypi_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    urlopen, _ = _urlopen(urllib.error.URLError("no route"), urllib.error.URLError("no route"))
    monkeypatch.setattr(rf.urllib.request, "urlopen", urlopen)
    path = tmp_path / "pyproject.toml"
    source = _pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0")
    path.write_text(source, encoding="utf-8")
    assert rf.main([str(path)]) == 1
    assert path.read_text(encoding="utf-8") == source
    assert "error: could not read https://pypi.org/pypi/3lc/3.5.0/json" in capsys.readouterr().err


def test_cli_refuses_a_pre_release_requirement(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_pyproject("3lc[pandas]>=3.5.0b1,<4.0.0"), encoding="utf-8")
    result = subprocess.run([sys.executable, str(_SCRIPT), str(path)], capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert "error:" in result.stderr
    assert "pre-release" in result.stderr


def test_main_writes_the_release_floor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0"), encoding="utf-8")
    assert rf.main([str(path)], _released("3lc 3.5.0")) == 0
    assert '"3lc[pandas]>=3.5.0,<4.0.0",' in path.read_text(encoding="utf-8")
    assert "release requirement: 3lc[pandas]<4.0.0,>=3.5.0" in capsys.readouterr().out


def test_main_leaves_the_file_alone_on_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "pyproject.toml"
    source = _pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0")
    path.write_text(source, encoding="utf-8")
    assert rf.main([str(path)], _released("3lc 3.4.2")) == 1
    assert path.read_text(encoding="utf-8") == source
    assert "not released on PyPI" in capsys.readouterr().err


def test_repo_pyproject_has_a_release_floor() -> None:
    _, reqs = rf.rewrite_floors((_SCRIPT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert sorted({r.name for r in reqs}) == ["3lc", "3lc-compute-plugin-sdk"]
    assert all(".dev" not in str(r) for r in reqs)


_PYPI = '{ registry = "https://pypi.org/simple" }'


def _lock(name: str = "3lc", source: str = _PYPI, sdk_source: str = _PYPI) -> str:
    return textwrap.dedent(
        f"""\
        version = 1

        [[package]]
        name = "anyio"
        version = "4.9.0"
        source = {{ registry = "https://pypi.3lc.ai/repositories/prereleases/" }}

        [[package]]
        name = "{name}"
        version = "3.5.0"
        source = {source}

        [[package]]
        name = "3lc-compute-plugin-sdk"
        version = "0.7.0"
        source = {sdk_source}
        """
    )


def test_lock_from_pypi_is_accepted() -> None:
    rf.check_lock(_lock())
    rf.check_lock(_lock(source='{ registry = "https://pypi.org/simple/" }'))


@pytest.mark.parametrize(
    "source",
    [
        '{ registry = "https://pypi.3lc.ai/repositories/prereleases/" }',
        '{ git = "https://github.com/3lc-ai/3lc?rev=main" }',
        '{ editable = "../tlc-monorepo" }',
    ],
)
def test_lock_from_another_source_is_refused(source: str) -> None:
    with pytest.raises(rf.ReleaseFloorError, match="not from PyPI"):
        rf.check_lock(_lock(source=source))


def test_lock_with_the_sdk_from_staging_is_refused() -> None:
    staging = '{ registry = "https://pypi.3lc.ai/repositories/prereleases/" }'
    with pytest.raises(rf.ReleaseFloorError, match=r"takes 3lc-compute-plugin-sdk 0\.7\.0 from"):
        rf.check_lock(_lock(sdk_source=staging))


def test_lock_without_the_first_party_package_is_refused() -> None:
    with pytest.raises(rf.ReleaseFloorError, match="locks no 3lc"):
        rf.check_lock(_lock(name="other"))


def test_lock_that_does_not_parse_is_refused() -> None:
    with pytest.raises(rf.ReleaseFloorError, match="does not parse"):
        rf.check_lock("[[package]\n")


def test_main_refuses_a_staging_lock_before_the_rewrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "pyproject.toml"
    source = _pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0")
    path.write_text(source, encoding="utf-8")
    lock = tmp_path / "uv.lock"
    lock.write_text(_lock(source='{ registry = "https://pypi.3lc.ai/repositories/prereleases/" }'), encoding="utf-8")
    assert rf.main([str(path), "--lock", str(lock)], _released("3lc 3.5.0")) == 1
    assert path.read_text(encoding="utf-8") == source
    assert "relock against PyPI" in capsys.readouterr().err


def test_main_with_a_pypi_lock_writes_the_release_floor(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0"), encoding="utf-8")
    lock = tmp_path / "uv.lock"
    lock.write_text(_lock(), encoding="utf-8")
    assert rf.main([str(path), "--lock", str(lock)], _released("3lc 3.5.0")) == 0
    assert '"3lc[pandas]>=3.5.0,<4.0.0",' in path.read_text(encoding="utf-8")


def test_main_reports_a_missing_lock(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(_pyproject("3lc[pandas]>=3.5.0.dev0,<4.0.0"), encoding="utf-8")
    assert rf.main([str(path), "--lock", str(tmp_path / "uv.lock")], _released("3lc 3.5.0")) == 1
    assert "error:" in capsys.readouterr().err
