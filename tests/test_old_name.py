"""Code and settings written for the old name, LOCI, keep working."""

from __future__ import annotations

import subprocess
import sys

import pytest

import vestige
from vestige._settings import setting


def test_old_imports_give_the_same_objects() -> None:
    with pytest.warns(DeprecationWarning, match="now called 'vestige'"):
        sys.modules.pop("loci", None)
        import loci
    import loci.temporal.decay
    from loci.client import LociClient
    from loci.schema import WorldState

    assert WorldState is vestige.WorldState
    assert LociClient is loci.LociClient is vestige.VestigeClient
    assert loci.LocalLociClient is vestige.LocalVestigeClient
    assert loci.AsyncLociClient is vestige.AsyncVestigeClient
    assert loci.temporal.decay is vestige.temporal.decay
    assert vestige.temporal.decay.__spec__.name == "vestige.temporal.decay"


def test_a_module_that_never_existed_is_still_an_error() -> None:
    import loci  # noqa: F401

    with pytest.raises(ModuleNotFoundError):
        import loci.nothing_here  # noqa: F401


def test_old_module_command_still_runs() -> None:
    cmd = [sys.executable, "-W", "ignore", "-m", "loci.cli", "--help"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "usage" in done.stdout


def test_old_settings_are_read_and_the_new_name_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VESTIGE_API_KEY", raising=False)
    monkeypatch.setenv("LOCI_API_KEY", "old")
    assert setting("VESTIGE_API_KEY") == "old"
    monkeypatch.setenv("VESTIGE_API_KEY", "new")
    assert setting("VESTIGE_API_KEY") == "new"
    assert setting("VESTIGE_SCENE_ID", "default", where={}) == "default"
