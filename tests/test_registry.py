"""Tests for denote.registry — backend discovery and registration."""

import pytest

from denote.registry import (
    get_backend,
    clear_registry,
    register_backend,
    list_backends,
    get_default_backend,
    get_config,
    _discover_backends,
)


@pytest.fixture(autouse=True)
def fresh_registry():
    """Clear registry before and after each test."""
    clear_registry()
    yield
    clear_registry()


def test_discover_finds_builtin_backends():
    _discover_backends()
    backends = list_backends()
    # At minimum, librosa backends should always be found
    assert 'librosa_pyin' in backends
    assert 'librosa_beats' in backends


def test_list_backends_by_task():
    _discover_backends()
    pitch_backends = list_backends('pitch')
    assert 'librosa_pyin' in pitch_backends
    beat_backends = list_backends('beats')
    assert 'librosa_beats' in beat_backends


def test_register_custom_backend():
    config = {
        'name': 'my_backend',
        'tasks': ['transcribe'],
        'default_for': [],
    }

    class FakeAdapter:
        def transcribe(self, audio, **kw):
            return 'fake'

    register_backend('my_backend', config, adapter=FakeAdapter())
    assert 'my_backend' in list_backends()
    assert 'my_backend' in list_backends('transcribe')


def test_get_default_backend_pitch():
    _discover_backends()
    default = get_default_backend('pitch')
    # torchcrepe is default if registered, otherwise librosa_pyin
    assert default in ('torchcrepe', 'librosa_pyin')


def test_get_default_backend_beats():
    _discover_backends()
    default = get_default_backend('beats')
    assert default == 'librosa_beats'


def test_get_default_backend_key():
    _discover_backends()
    assert 'librosa_key' in list_backends('key')
    assert get_default_backend('key') == 'librosa_key'


def test_get_config():
    _discover_backends()
    config = get_config('librosa_pyin')
    assert config['name'] == 'librosa_pyin'
    assert 'pitch' in config['tasks']


def test_unknown_backend_raises():
    _discover_backends()
    with pytest.raises(KeyError, match='Unknown backend'):
        get_config('nonexistent_backend')


def test_no_backends_for_task_raises():
    # A task no backend declares ('separate' served this example until it got a backend)
    with pytest.raises(ValueError, match='No backends registered'):
        get_default_backend('no_backend_declares_this_task')


@pytest.fixture
def installed(monkeypatch):
    """Say which of the backends' packages are there: ``installed("librosa", "pesto")``.

    Every other name goes to the real ``find_spec``, which librosa's lazy imports call.
    """
    import importlib.util
    from types import SimpleNamespace

    _discover_backends()
    probed = {get_config(name).get('import_name') for name in list_backends()}
    real = importlib.util.find_spec

    def only(*names):
        def find_spec(name, *args):
            if name not in probed:
                return real(name, *args)
            return SimpleNamespace(origin='there') if name in names else None

        monkeypatch.setattr(importlib.util, 'find_spec', find_spec)

    return only


def test_the_default_is_a_backend_that_is_installed(installed):
    _discover_backends()
    installed('numpy', 'librosa')  # a plain `pip install denote`
    assert get_default_backend('pitch') == 'librosa_pyin'
    installed('numpy', 'librosa', 'pesto', 'torchcrepe')
    assert get_default_backend('pitch') == 'torchcrepe'  # the declared default first


def test_with_nothing_installed_the_declared_default_stands(installed):
    _discover_backends()
    installed()
    assert get_default_backend('pitch') == 'torchcrepe'
    assert get_default_backend('transcribe') == 'basic_pitch'
    # demucs_mlx and roformer run in environments of their own: only when named
    assert get_default_backend('separate') == 'torchaudio_hdemucs'


def test_naming_a_backend_that_is_not_there_does_not_make_it_the_default(installed):
    installed('numpy', 'librosa')
    for name in ('torchcrepe', 'roformer'):
        get_backend(name)  # loads the adapter, which imports its tool only when it runs
    assert get_default_backend('pitch') == 'librosa_pyin'
    assert get_default_backend('separate') == 'torchaudio_hdemucs'


def test_a_folder_named_like_the_package_is_not_the_package(tmp_path, monkeypatch):
    (tmp_path / 'denote_no_such_tool').mkdir()
    (tmp_path / 'denote_broken').mkdir()
    (tmp_path / 'denote_broken' / '__init__.py').write_text('raise OSError("DLL load failed")')
    monkeypatch.syspath_prepend(tmp_path)
    config = {'name': 'a', 'tasks': ['my_task'], 'module_path': 'somewhere'}
    register_backend('a', {**config, 'import_name': 'denote_no_such_tool'})
    register_backend('b', {**config, 'import_name': 'no_such_parent.tool'})
    register_backend('c', {**config, 'import_name': 'denote_broken.tool'})
    register_backend('d', {**config, 'import_name': 'json.decoder'})
    assert get_default_backend('my_task') == 'd'


def test_a_registered_adapter_needs_no_package():
    config = {'name': 'mine', 'tasks': ['my_task'], 'import_name': 'not_there'}
    register_backend('zz_no_package', {**config, 'default_for': ['my_task']})
    register_backend('mine', config, adapter=object())
    assert get_default_backend('my_task') == 'mine'


def test_get_pitch_runs_on_a_plain_install(installed):
    import numpy as np

    import denote

    installed('numpy', 'librosa')
    sr = 22050
    tone = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype('float32')
    f0 = denote.get_pitch(tone, sr=sr).frequencies
    assert abs(np.nanmedian(f0) - 220) < 5
