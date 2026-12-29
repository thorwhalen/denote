"""A backend whose tool is not installed says what to install. No tool is needed here."""

import importlib
import re
import shlex
import sys

import numpy as np
import pytest

import denote
from denote.registry import get_config, list_backends, tool_import

SR = 16000
CALLS = {
    "basic_pitch": denote.transcribe,
    "beat_this": denote.get_beats,
    "pesto": denote.get_pitch,
    "swift_f0": denote.get_pitch,
    "torchaudio_hdemucs": denote.separate,
    "torchcrepe": denote.get_pitch,
}


def _hide(monkeypatch, package):
    """Make every import of ``package`` fail, as when it is not installed."""
    for module in list(sys.modules):
        if module.startswith(package + "."):
            monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, package, None)


@pytest.mark.parametrize("backend", sorted(CALLS))
def test_running_without_the_tool_says_what_to_install(backend, monkeypatch):
    config = get_config(backend)
    _hide(monkeypatch, config["import_name"])
    adapter = importlib.import_module(f"denote.backends.{backend}.adapter")
    if hasattr(adapter, "_load"):  # a model an earlier test loaded
        adapter._load.cache_clear()

    with pytest.raises(ModuleNotFoundError) as caught:
        CALLS[backend](np.zeros(SR, dtype=np.float32), sr=SR, backend=backend)
    message = str(caught.value)
    assert f"'{backend}' requires: pip install " in message
    command = message.splitlines()[0].partition(" requires: ")[2]
    assert shlex.split(command)[2:] == config["pip_install"].split()
    assert not set("<>") & set(re.sub('"[^"]*"', "", command))  # a shell would redirect
    assert "Original error" in message
    assert caught.value.name  # the module that is missing


def test_every_backend_with_a_tool_of_its_own_is_covered():
    core = {"numpy", "librosa"}  # denote's own dependencies
    configs = [get_config(name) for name in list_backends()]
    with_tool = {
        c["name"]
        for c in configs
        if "isolated_env" not in c and c["import_name"] not in core
    }
    assert with_tool == set(CALLS)


def test_beat_this_names_the_package_its_dbn_option_needs(monkeypatch):
    import types

    from denote.backends.beat_this import adapter

    inference = types.ModuleType("beat_this.inference")
    inference.Audio2Beats = None
    monkeypatch.setitem(sys.modules, "beat_this", types.ModuleType("beat_this"))
    monkeypatch.setitem(sys.modules, "beat_this.inference", inference)
    _hide(monkeypatch, "madmom")
    adapter._load.cache_clear()
    with pytest.raises(ModuleNotFoundError, match="requires: pip install madmom"):
        denote.get_beats(
            np.zeros(SR, dtype=np.float32), sr=SR, backend="beat_this", dbn=True
        )


def test_a_tool_that_is_there_but_broken_is_not_called_missing():
    with pytest.raises(ImportError, match="requires: pip install.*\n.*bad library") as e:
        with tool_import("pesto"):
            raise ImportError("bad library", name="pesto")
    assert not isinstance(e.value, ModuleNotFoundError)


def test_other_errors_pass_through():
    with pytest.raises(ZeroDivisionError):
        with tool_import("pesto"):
            1 / 0
