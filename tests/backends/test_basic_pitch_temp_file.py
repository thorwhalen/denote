"""Transcribing an array leaves no WAV file behind. basic-pitch itself is faked."""

import os
import tempfile

import numpy as np
import pytest

import denote
from denote.backends.basic_pitch import compat
from denote.util import audio_file, ensure_file_path

SR = 22050
TONE = np.zeros(SR // 10, dtype=np.float32)


@pytest.fixture
def temp_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def seen(monkeypatch):
    """The paths the fake ``predict`` was given; it fails when ``seen.error`` is set."""

    class Seen(list):
        error = None

    paths = Seen()

    def predict(path, model_path, **_):
        assert os.path.getsize(path) > 0
        paths.append(path)
        if paths.error:
            raise paths.error
        return {}, None, [(0.0, 0.1, 60, 0.5, None)]

    monkeypatch.setattr(compat, "import_basic_pitch", lambda: (predict, "model"))
    return paths


def test_an_array_leaves_no_file(temp_folder, seen):
    result = denote.transcribe(TONE, sr=SR, backend="basic_pitch")
    assert [n.pitch for n in result.notes] == [60]
    assert len(seen) == 1 and os.listdir(temp_folder) == []


def test_a_failed_run_leaves_no_file(temp_folder, seen):
    seen.error = RuntimeError("no luck")
    with pytest.raises(RuntimeError, match="no luck"):
        denote.transcribe(TONE, sr=SR, backend="basic_pitch")
    assert len(seen) == 1 and os.listdir(temp_folder) == []


def test_the_callers_own_file_stays(temp_folder, seen):
    path = ensure_file_path(TONE, sr=SR)
    for given in (path, type(temp_folder)(path)):
        denote.transcribe(given, backend="basic_pitch")
        with audio_file(given) as same:
            assert same == path
    assert seen == [path, path] and os.path.exists(path)


def test_a_failed_write_leaves_no_file(temp_folder, monkeypatch):
    import soundfile

    def write(path, *_):
        raise OSError("disk full")

    monkeypatch.setattr(soundfile, "write", write)
    with pytest.raises(OSError, match="disk full"):
        ensure_file_path(TONE, sr=SR)
    assert os.listdir(temp_folder) == []
