"""A backend whose tool is not installed says what to install. No tool is needed here."""

import importlib
import sys

import numpy as np
import pytest

import denote
from denote.registry import get_config, tool_import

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
    if backend == "basic_pitch":  # its model runtime is checked first, by a message of its own
        from denote.backends.basic_pitch import compat

        monkeypatch.setattr(compat, "_check_model_runtime", lambda: None)
    adapter = importlib.import_module(f"denote.backends.{backend}.adapter")
    if hasattr(adapter, "_load"):  # a model an earlier test loaded
        adapter._load.cache_clear()

    with pytest.raises(ModuleNotFoundError) as caught:
        CALLS[backend](np.zeros(SR, dtype=np.float32), sr=SR, backend=backend)
    message = str(caught.value)
    assert f"'{backend}' requires: pip install {config['pip_install']}" in message
    assert "Original error" in message
    assert caught.value.name  # the module that is missing


def test_a_tool_that_is_there_but_broken_is_not_called_missing():
    with pytest.raises(ImportError, match="requires: pip install.*\n.*bad library") as e:
        with tool_import("pesto"):
            raise ImportError("bad library", name="pesto")
    assert not isinstance(e.value, ModuleNotFoundError)


def test_other_errors_pass_through():
    with pytest.raises(ZeroDivisionError):
        with tool_import("pesto"):
            1 / 0
