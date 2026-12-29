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
    with pytest.raises(ModuleNotFoundError, match=r"requires: pip install git\+https://.*/madmom"):
        denote.get_beats(
            np.zeros(SR, dtype=np.float32), sr=SR, backend="beat_this", dbn=True
        )


def _message(**config):
    from denote import registry

    config = {"name": "zz_plugin", "tasks": ["my_task"], **config}
    registry.register_backend("zz_plugin", config)
    try:
        with pytest.raises(ImportError) as caught:
            with tool_import("zz_plugin"):
                raise ImportError("gone")
    finally:
        registry._registry.pop("zz_plugin")
    return str(caught.value).splitlines()[0].partition(" requires: ")[2]


@pytest.mark.parametrize(
    "pip_install, command",
    [
        ("tool", "pip install tool"),
        ("tool>=1 other[x]", 'pip install "tool>=1" "other[x]"'),
        ('"tool>=1"', 'pip install "tool>=1"'),
        ("'tool>=1; python_version<\"3.12\"'",) * 2,
        ("git+https://example.com/tool.git", "pip install git+https://example.com/tool.git"),
        (None, "pip install zz_plugin"),
    ],
)
def test_the_install_command_of_a_plugin_is_one_a_shell_takes(pip_install, command):
    assert _message(pip_install=pip_install).endswith(command)


def test_without_a_model_runtime_the_message_names_the_runtime(monkeypatch):
    import types

    from denote.backends.basic_pitch import compat

    monkeypatch.setitem(sys.modules, "basic_pitch", types.ModuleType("basic_pitch"))
    monkeypatch.setattr(compat, "MODEL_RUNTIMES", {"no_such_runtime_xyz": "x"})
    monkeypatch.setattr(compat, "hide_broken_tensorflow", lambda: False)
    with pytest.raises(ImportError, match="needs a model runtime"):
        compat.import_basic_pitch()


def test_a_tool_that_is_there_but_broken_is_not_called_missing():
    with pytest.raises(ImportError, match="requires: pip install.*\n.*bad library") as e:
        with tool_import("pesto"):
            raise ImportError("bad library", name="pesto")
    assert not isinstance(e.value, ModuleNotFoundError)


def test_other_errors_pass_through():
    with pytest.raises(ZeroDivisionError):
        with tool_import("pesto"):
            1 / 0
