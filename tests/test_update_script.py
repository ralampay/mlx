"""Exercise updater resolution and failure handling without installing packages."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def updater(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("Updater requires Bash")
    script = tmp_path / "update.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "update.sh", script)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        "numpy\nfirst @ git+https://example.test/first\n"
        "second @ git+https://example.test/second@release\n"
    )
    log = tmp_path / "calls.jsonl"
    python = tmp_path / "python"
    python.write_text(f"#!{sys.executable}\n" + '''
import importlib.metadata
import json
import os
from pathlib import Path
import sys

if sys.argv[1:3] == ["-m", "pip"]:
    with Path(os.environ["UPDATE_LOG"]).open("a") as stream:
        stream.write(json.dumps(sys.argv[1:]) + "\\n")
    sys.exit(int(os.environ.get("UPDATE_" + sys.argv[3].upper() + "_STATUS", "0")))

def version(name):
    assert name == "numba"
    value = os.environ["UPDATE_NUMBA"]
    if not value:
        raise importlib.metadata.PackageNotFoundError(name)
    return value

importlib.metadata.version = version
sys.argv = sys.argv[1:]
exec(compile(sys.stdin.read(), "<updater>", "exec"))
''')
    python.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
               UPDATE_LOG=str(log), UPDATE_NUMBA="0.61.0")

    def run(**overrides):
        result = subprocess.run(
            ["bash", str(script)], env={**env, **overrides},
            capture_output=True, text=True,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    return requirements, run


@pytest.mark.parametrize("numba", ["0.61.0", "0.64.0", ""])
def test_update_resolves_git_dependencies_together_with_installed_numba(updater, numba):
    _, run = updater
    result, calls = run(UPDATE_NUMBA=numba)
    assert result.returncode == 0, result.stderr
    expected = [
        "-m", "pip", "install", "--upgrade", "--force-reinstall",
        "first @ git+https://example.test/first",
        "second @ git+https://example.test/second@release",
    ]
    if numba:
        expected.append(f"numba=={numba}")
    assert calls == [expected, ["-m", "pip", "check"]]


@pytest.mark.parametrize("stage,count", [("INSTALL", 1), ("CHECK", 2)])
def test_update_propagates_pip_failure(updater, stage, count):
    _, run = updater
    result, calls = run(**{f"UPDATE_{stage}_STATUS": "7"})
    assert result.returncode == 7
    assert len(calls) == count


@pytest.mark.parametrize("missing", [False, True])
def test_update_rejects_missing_git_requirements_before_installing(updater, missing):
    requirements, run = updater
    if missing:
        requirements.unlink()
    else:
        requirements.write_text("numpy\n# ignored @ git+https://example.test/ignored\n")
    result, calls = run()
    assert result.returncode != 0
    assert calls == []
    assert "requirements" in result.stderr.lower()
