> built 2026-12-29 20:19 UTC from 2c4aced (main) · denote 0.0.21. Details: build_info.json

# index.html.md

# denote

Portal and facade for audio-to-symbol tools (MIDI, chords, pitch from audio).

Denote wraps multiple audio analysis backends behind a unified Python interface.
Each backend is an optional dependency — install only what you need.

## Install

```bash
pip install denote                          # core only (librosa)
pip install denote[basic_pitch]             # + MIDI transcription
pip install denote[torchcrepe]              # + GPU pitch estimation
pip install denote[all]                     # everything
```

## Quick Start

```python
import denote

# Audio to MIDI (requires basic-pitch)
result = denote.transcribe("song.wav")
result.midi  # pretty_midi.PrettyMIDI object
result.notes  # list of NoteEvent(start_time, end_time, pitch, velocity)

# Pitch estimation (requires torchcrepe, or falls back to librosa pYIN)
pitch = denote.get_pitch("vocal.wav")
pitch.times  # timestamps in seconds
pitch.frequencies  # Hz (NaN for unvoiced)
pitch.confidence  # voicing confidence

# Beat tracking (uses librosa, no extra install needed)
beats = denote.get_beats("song.wav")
beats.beats  # beat times in seconds
beats.tempo  # BPM estimate

# Source separation (requires torch + torchaudio; weights download once)
stems = denote.separate("song.wav")
stems.stems  # {"drums", "bass", "other", "vocals"}: (2, frames) at stems.sr (44.1 kHz)
stems.vocals  # the voice, mono

# Key estimation (uses librosa, no extra install needed)
key = denote.get_key("song.wav")
key.key  # "A minor"
key.confidence  # the winner's profile correlation (not a probability)
key.margin  # lead over the runner-up: small means ambiguous
key.ranked[:3]  # all 24 keys, best first; key.relative names the relative key

# Chords (no model, no download): Harte labels with times
chords = denote.get_chords("song.wav")
chords.segments()  # [{"start": 0.0, "end": 2.9, "label": "C:maj"}, ...]; "N" = no chord
denote.get_chords("song.wav", vocabulary=["C", "G", "Am", "F"])  # only these chords
denote.get_chords(
    "song.wav", sequence=["C", "G", "Am", "F"]
)  # known order: when does each happen?
# Score any backend against labelled data (the "eval" extra):
# from denote.benchmark import evaluate_chords, guitarset_items
```

## Choose Your Backend

```python
# See what's available
denote.list_backends()  # all registered backends
denote.list_backends("pitch")  # ['librosa_pyin', 'pesto', 'swift_f0', 'torchcrepe']

# Each backend's tasks, code licence, weights licence and commercial use
# of the outputs ('yes', 'no', 'conditional', 'unclear' or 'provider terms'), read from
# configs: nothing is loaded
denote.backend_table("pitch")

# Specify a backend explicitly
pitch = denote.get_pitch("vocal.wav", backend="librosa_pyin")
```

## Service-Level Access

For more control, access backends via the service layer:

```python
# Per-backend service handle
denote.services.basic_pitch.transcribe("song.wav", onset_threshold=0.3)
denote.services.torchcrepe.get_pitch("vocal.wav", model="tiny", device="cuda")

# Native adapter (full backend API)
denote.services.basic_pitch.adapter
```

## Supported Backends

| Backend                                   | Task                              | Code licence   | Weights licence (commercial use)                                             | Install                                                       |
|-------------------------------------------|-----------------------------------|----------------|------------------------------------------------------------------------------|---------------------------------------------------------------|
| Basic Pitch (Spotify)                     | MIDI transcription                | Apache 2.0     | Apache 2.0 (yes)                                                             | `pip install denote[basic_pitch]`                             |
| torchcrepe                                | Pitch estimation                  | MIT            | MIT (yes)                                                                    | `pip install denote[torchcrepe]`                              |
| SwiftF0                                   | Pitch estimation                  | MIT            | MIT (yes)                                                                    | `pip install denote[swift_f0]`                                |
| PESTO                                     | Pitch estimation                  | LGPL 3.0       | LGPL 3.0 (yes; redistributing the weights carries LGPL terms)                | `pip install denote[pesto]`                                   |
| librosa pYIN                              | Pitch estimation                  | ISC            | no weights (yes)                                                             | (included)                                                    |
| Beat This!                                | Beats + downbeats                 | MIT            | MIT (yes)                                                                    | `pip install denote[beat_this]`                               |
| librosa beats                             | Beat tracking                     | ISC            | no weights (yes)                                                             | (included)                                                    |
| librosa key (Krumhansl-Schmuckler)        | Key estimation                    | ISC            | no weights (yes)                                                             | (included)                                                    |
| Hybrid Demucs (torchaudio)                | Source separation                 | BSD 2-Clause   | unstated; author says research use (unclear)                                 | `pip install denote[torchaudio_hdemucs]`                      |
| HTDemucs on MLX (`demucs_mlx`)            | Source separation (Apple silicon) | MIT            | unstated; converted from the same Demucs checkpoints (unclear)               | own environment: `python -m denote.isolated build demucs_mlx` |
| RoFormer via audio-separator (`roformer`) | Source separation                 | MIT            | default checkpoint MIT (yes); other community checkpoints unstated (unclear) | own environment: `python -m denote.isolated build roformer`   |

`denote.backend_table()` gives the same columns from the backends’ configs, where each licence’s source is cited.

More backends coming: madmom, autochord.

### Backends in their own environment

Some models pin dependencies that cannot share denote’s environment (`demucs-mlx` pins its MLX, `audio-separator` needs torch>=2.13 on Apple silicon). Those backends run their model in a separate Python environment that denote builds with [uv](https://docs.astral.sh/uv/) from pinned requirements (through [`ps.isolated`](https://github.com/thorwhalen/ps)), and talk to it through a long-lived worker process, so the model loads once:

```bash
python -m denote.isolated build demucs_mlx   # one-time
python -m denote.isolated status             # which are built, and where
```

```python
result = denote.separate("song.wav", backend="demucs_mlx")  # htdemucs on MLX
result.stems  # {"drums", "bass", "other", "vocals"}
vocals = denote.separate("song.wav", backend="roformer").vocals  # Mel-Band RoFormer
denote.services["roformer"].close()  # free the worker's memory
```

Environments live in `~/.local/share/denote/envs/<backend>` (set `DENOTE_DATA_DIR` to move them). A missing one raises `denote.isolated.EnvNotBuilt` with the build command; pass `build_env=True` to build it on first use instead. Building needs `uv` on the `PATH`. Each environment is installed from a lock kept with its backend (`env.lock`, every package pinned), so it is reproducible; `python -m denote.isolated lock <backend>` re-resolves it. A backend’s worker keeps its model loaded (4.5 to 6 GB for these two) until `denote.services[<backend>].close()` or the end of the process.

## Plugin System

Register your own backends:

```python
import denote

denote.register_backend(
    "my_tool",
    config={
        "name": "my_tool",
        "tasks": ["transcribe"],
        "pip_install": "my-tool",
    },
    adapter=MyAdapter(config),
)
```


# api.html.md

# API reference

| [`denote`](_autosummary/denote.html.md#module-denote)   | Denote — Portal and facade for audio-to-symbol tools.   |
|-------------------------------------------------------------------------|---------------------------------------------------------|


# _autosummary/denote.html.md

# denote

Denote — Portal and facade for audio-to-symbol tools.

Simple usage:

```default
import denote
result = denote.transcribe("song.wav")         # audio -> MIDI
chords = denote.get_chords("song.wav")         # audio -> chord labels
pitch = denote.get_pitch("vocal.wav")           # audio -> F0
beats = denote.get_beats("song.wav")            # audio -> beat times
key = denote.get_key("song.wav")                # audio -> "A minor" + scores
sync = denote.align_score("song.mid", "song.wav")  # score <-> recording time map

denote.list_backends()                          # see what's available
denote.list_backends('pitch')                   # backends for a task
denote.backend_table()                          # tasks + weights licence per backend
```

Service-level access:

```default
denote.services.basic_pitch.transcribe("song.wav", onset_threshold=0.3)
denote.services.torchcrepe.get_pitch("vocal.wav", model='tiny')
```

Native adapter access:

```default
denote.services.basic_pitch.adapter  # raw adapter instance
```

### Module Attributes

| [`BACKEND_TABLE_FIELDS`](_autosummary/denote.html.md#denote.BACKEND_TABLE_FIELDS)   | The config fields [`backend_table()`](_autosummary/denote.html.md#denote.backend_table) reports, in column order.   |
|-------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|

### Functions

| [`backend_table`](_autosummary/denote.html.md#denote.backend_table)([task, fields])        | One row per backend: its tasks, code licence, weights licence and commercial use.   |
|---------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`get_beats`](_autosummary/denote.html.md#denote.get_beats)(audio, \*[, sr, backend])  | Track beats in audio.                                                               |
| [`get_chords`](_autosummary/denote.html.md#denote.get_chords)(audio, \*[, sr, backend]) | Recognize chords from audio.                                                        |
| [`get_key`](_autosummary/denote.html.md#denote.get_key)(audio, \*[, sr, backend])    | Estimate the key (tonic + mode) of a recording.                                     |
| [`get_pitch`](_autosummary/denote.html.md#denote.get_pitch)(audio, \*[, sr, backend])  | Estimate pitch/F0 from audio.                                                       |
| [`separate`](_autosummary/denote.html.md#denote.separate)(audio, \*[, sr, backend])   | Separate a mix into stems (drums, bass, other, vocals, ...).                        |
| [`transcribe`](_autosummary/denote.html.md#denote.transcribe)(audio, \*[, sr, backend]) | Transcribe audio to MIDI.                                                           |

### denote.BACKEND_TABLE_FIELDS *= ('name', 'tasks', 'license', 'weights_license', 'commercial_use')*

The config fields [`backend_table()`](_autosummary/denote.html.md#denote.backend_table) reports, in column order.

### denote.backend_table(task=None, `*`, fields=('name', 'tasks', 'license', 'weights_license', 'commercial_use'))

One row per backend: its tasks, code licence, weights licence and commercial use.

Reads the backends’ configs only, so no adapter (and no optional dependency)
is loaded. `commercial_use` is one of `COMMERCIAL_USE_VALUES`.

* **Parameters:**
  * **task** – If set, only backends for this task (‘pitch’, ‘beats’, …).
  * **fields** – The config keys each row carries (a missing key reads `None`).
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)
* **Returns:**
  A list of dicts, one per backend (sorted by name), keyed by `fields`.

Example:

```default
free = [r["name"] for r in denote.backend_table("pitch") if r["commercial_use"] == "yes"]
```

### denote.get_beats(audio, `*`, sr=None, backend=None, \*\*kwargs)

Track beats in audio.

* **Parameters:**
  * **audio** – File path (str/Path) or numpy array.
  * **sr** – Sample rate (required when audio is an array).
  * **backend** – Backend name. Defaults to ‘librosa_beats’.
  * **\*\*kwargs** – Backend-specific parameters (hop_length, start_bpm).
* **Returns:**
  BeatResult with .beats, .downbeats, .tempo fields.

### denote.get_chords(audio, `*`, sr=None, backend=None, \*\*kwargs)

Recognize chords from audio.

* **Parameters:**
  * **audio** – File path (str/Path) or numpy array.
  * **sr** – Sample rate (required when audio is an array).
  * **backend** – Backend name.
  * **\*\*kwargs** – Backend-specific parameters.
* **Returns:**
  ChordResult with .intervals, .labels fields.

### denote.get_key(audio, `*`, sr=None, backend=None, \*\*kwargs)

Estimate the key (tonic + mode) of a recording.

* **Parameters:**
  * **audio** – File path (str/Path) or numpy array.
  * **sr** – Sample rate (required when audio is an array).
  * **backend** – Backend name. Defaults to ‘librosa_key’.
  * **\*\*kwargs** – Backend-specific parameters (`profile`: ‘krumhansl’ default or
    ‘temperley’ or a (major, minor) pair; `chroma`: ‘cqt’ default,
    ‘stft’, ‘cens’ or a callable (y, sr) -> (12, frames)).
* **Returns:**
  KeyResult with .key (“A minor”), .tonic, .mode, .confidence (the winner’s
  profile correlation, not a probability), .margin (lead over the runner-up),
  .scores (all 24 keys, best first) and .relative.

Example:

```default
k = denote.get_key("song.wav")
k.key, k.margin, k.ranked[:2]
```

### denote.get_pitch(audio, `*`, sr=None, backend=None, \*\*kwargs)

Estimate pitch/F0 from audio.

* **Parameters:**
  * **audio** – File path (str/Path) or numpy array.
  * **sr** – Sample rate (required when audio is an array).
  * **backend** – Backend name. Defaults to ‘torchcrepe’ if installed,
    falls back to ‘librosa_pyin’.
  * **\*\*kwargs** – Backend-specific parameters (min_frequency, max_frequency,
    model, device, hop_length).
* **Returns:**
  PitchResult with .times, .frequencies, .confidence fields.

### denote.separate(audio, `*`, sr=None, backend=None, \*\*kwargs)

Separate a mix into stems (drums, bass, other, vocals, …).

* **Parameters:**
  * **audio** – File path (str/Path) or numpy array.
  * **sr** – Sample rate (required when audio is an array).
  * **backend** – Backend name. Defaults to ‘torchaudio_hdemucs’. ‘demucs_mlx’ and
    ‘roformer’ run in their own environment (see `denote.isolated`).
  * **\*\*kwargs** – Backend-specific parameters. All take `sources` (stem names
    to keep, in that order). torchaudio_hdemucs: segment_s, overlap_s,
    device, bundle. demucs_mlx: model (‘htdemucs’, ‘htdemucs_ft’,
    ‘htdemucs_6s’), shifts, overlap, seed, build_env. roformer: model (a
    checkpoint file name), build_env. `build_env=True` builds a missing
    environment instead of raising `denote.isolated.EnvNotBuilt`; the
    worker then keeps the model in memory until
    `denote.services[backend].close()` or exit.
* **Returns:**
  (channels, frames)}), .sr, and
  .vocals (mono).
* **Return type:**
  SeparationResult with .stems ({name

Example:

```default
voice = denote.separate("song.mp3").vocals
```

### denote.transcribe(audio, `*`, sr=None, backend=None, \*\*kwargs)

Transcribe audio to MIDI.

* **Parameters:**
  * **audio** – File path (str/Path) or numpy array.
  * **sr** – Sample rate (required when audio is an array).
  * **backend** – Backend name. Defaults to ‘basic_pitch’ if installed.
  * **\*\*kwargs** – Backend-specific parameters (onset_threshold, min_note_length, etc.)
* **Returns:**
  TranscriptionResult with .midi, .notes, and .raw fields.

### Modules

| [`align`](_autosummary/denote.align.html.md#module-denote.align)                       | Align a symbolic score to a recording of the same music (audio-to-score sync).                                                      |
|--------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| [`backends`](_autosummary/denote.backends.html.md#module-denote.backends)                 | Backend packages for denote.                                                                                                        |
| [`base`](_autosummary/denote.base.html.md#module-denote.base)                         | Core types and result dataclasses for denote.                                                                                       |
| [`benchmark`](_autosummary/denote.benchmark.html.md#module-denote.benchmark)               | Score chord recognition against a labelled set with `mir_eval`, the same way for any backend.                                       |
| [`chords`](_autosummary/denote.chords.html.md#module-denote.chords)                     | Model-free chord recognition: spectral-peak chroma, chord templates, a hidden Markov model.                                         |
| [`chroma_frontends`](_autosummary/denote.chroma_frontends.html.md#module-denote.chroma_frontends) | Chroma front ends for chord recognition: strategies `(y, sr, *, hop_s, window_s) -> (chroma, level_db)`.                            |
| [`compare`](_autosummary/denote.compare.html.md#module-denote.compare)                   | Compare a version of a piece with a reference: harmony and sound, on the same moments (denote#3).                                   |
| [`isolated`](_autosummary/denote.isolated.html.md#module-denote.isolated)                 | Backends that run in their own Python environment, through `ps.isolated`.                                                           |
| [`keys`](_autosummary/denote.keys.html.md#module-denote.keys)                         | Key estimation from pitch-class profiles (the Krumhansl-Schmuckler method).                                                         |
| [`registry`](_autosummary/denote.registry.html.md#module-denote.registry)                 | Backend discovery, registration, and lazy loading.                                                                                  |
| [`services`](_autosummary/denote.services.html.md#denote.services)                        | Lazy mapping of backend names → ServiceHandle instances.                                                                            |
| [`translation`](_autosummary/denote.translation.html.md#module-denote.translation)           | Parameter translation between normalized and native backend interfaces.                                                             |
| [`util`](_autosummary/denote.util.html.md#module-denote.util)                         | Audio loading (any layout to `(channels, frames)`), and chunked overlap-add for models that take bounded lengths (`chunked_apply`). |
| [`workers`](_autosummary/denote.workers.html.md#module-denote.workers)                   | Worker files: model code that runs in a backend's own environment (`denote.isolated`).                                              |


# _autosummary/denote.align.html.md

# denote.align

Align a symbolic score to a recording of the same music (audio-to-score sync).

[`align_score()`](_autosummary/denote.align.html.md#denote.align.align_score) answers “which moment of the score is playing at time *t*
of this recording?” (and the reverse), for a score and a performance that
differ in tempo, rubato, intro length, even key. It is the bridge you need to
cut a score and a recording at the same musical point, to compare several
scores of a piece against one recording, or to put score positions on a
recording’s timeline.

Method: chroma features on both sides (the score’s piano roll folded to pitch
classes, no synthesis needed; the audio’s constant-Q chroma), cosine distance,
and dynamic time warping (`librosa.sequence.dtw`). By default the recording
is matched as a *subsequence* of the score, so a clip of the first minute finds
its place inside a full-length score. `transpose="auto"` also tries all
twelve transpositions of the score and keeps the best, because arrangements
are often in another key.

The result’s `cost` (mean cosine distance along the path, 0 = identical
pitch content, 1 = unrelated) is comparable across scores aligned to the same
recording, which makes it a ranking of how faithful each score is.

### Module Attributes

| [`DFLT_FRAME_RATE`](_autosummary/denote.align.html.md#denote.align.DFLT_FRAME_RATE)   | Default analysis rate (frames per second) for both score and audio.   |
|--------------------------------------------------------------------|-----------------------------------------------------------------------|
| [`N_PITCH_CLASSES`](_autosummary/denote.align.html.md#denote.align.N_PITCH_CLASSES)   | Pitch classes per chroma column.                                      |
| [`SILENT_NORM`](_autosummary/denote.align.html.md#denote.align.SILENT_NORM)       | A column with a smaller norm than this is a silent frame.             |

### Functions

| [`align_audio`](_autosummary/denote.align.html.md#denote.align.align_audio)(audio, reference, \*[, sr, ...])   | Align two recordings of the same music (a cover, a render, a remix).   |
|-------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| [`align_chroma`](_autosummary/denote.align.html.md#denote.align.align_chroma)(query, reference, \*[, ...])      | Align two precomputed pitch-class feature sequences (rows x frames).   |
| [`align_score`](_autosummary/denote.align.html.md#denote.align.align_score)(score, audio, \*[, sr, ...])       | Align a score to a recording of (part of) the same music.              |
| [`audio_chroma`](_autosummary/denote.align.html.md#denote.align.audio_chroma)(audio, \*[, sr, frame_rate, ...]) | L2-normalized 12 x frames constant-Q chroma of a recording.            |
| [`score_chroma`](_autosummary/denote.align.html.md#denote.align.score_chroma)(score, \*[, frame_rate])          | L2-normalized 12 x frames chroma of a score (drums excluded).          |

### Classes

| [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment)(score_times, audio_times, cost)   | A monotone time map between a score's timeline and a recording's.   |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|

### denote.align.DFLT_FRAME_RATE *= 10.0*

Default analysis rate (frames per second) for both score and audio.

### denote.align.N_PITCH_CLASSES *= 12*

Pitch classes per chroma column.

### denote.align.SILENT_NORM *= 1e-09*

A column with a smaller norm than this is a silent frame.

### *class* denote.align.ScoreAlignment(score_times, audio_times, cost, transpose=0, raw=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A monotone time map between a score’s timeline and a recording’s.

#### score_times

Score times in seconds, increasing (one per path step).

* **Type:**
  `ndarray`

#### audio_times

The matching recording times in seconds.

* **Type:**
  `ndarray`

#### cost

Mean cosine distance along the path (lower is a closer match).

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### transpose

Semitones the score was shifted to match the recording.

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### raw

Backend detail (the warping path in frames, the frame rate).

* **Type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

#### audio_to_score(t)

Score time(s) sounding at recording time(s) `t`.

#### *property* query_times *: ndarray*

`audio_times`, under [`align_chroma()`](_autosummary/denote.align.html.md#denote.align.align_chroma)’s name.

#### *property* reference_times *: ndarray*

`score_times`, under [`align_chroma()`](_autosummary/denote.align.html.md#denote.align.align_chroma)’s name.

#### *property* score_span *: [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)*

`(first, last)` score times covered by the recording.

#### score_to_audio(t)

Recording time(s) at which score time(s) `t` sound.

### denote.align.align_audio(audio, reference, `*`, sr=None, reference_sr=None, subsequence=False, transpose=0, frame_rate=10.0, audio_sr=22050)

Align two recordings of the same music (a cover, a render, a remix).

The same chroma DTW as [`align_score()`](_autosummary/denote.align.html.md#denote.align.align_score), with a recording in the
score’s place: `score_times` are times in `reference`. The `cost` is
a measure of how closely `audio` follows `reference`’s harmony and
melody, tolerant of tempo differences and blind to timbre, which makes it
a fidelity score for generated versions of a piece.

* **Parameters:**
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), `ndarray`]) – The recording to place on the reference’s timeline.
  * **reference** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), `ndarray`]) – The reference recording.
  * **sr** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Sample rate when `audio` is an array.
  * **reference_sr** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Sample rate when `reference` is an array.
  * **subsequence** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Match `audio` anywhere inside `reference` (default
    `False`: both start and end together).
  * **transpose** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Semitones, or `"auto"` to try all twelve.
  * **frame_rate** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Analysis frames per second.
  * **audio_sr** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Rate both are resampled to before analysis.
* **Return type:**
  [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment)
* **Returns:**
  A [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment) (`score_*` refers to `reference`).

### denote.align.align_chroma(query, reference, `*`, subsequence=True, transpose=0, frame_rate=10.0, steps=array([[1, 1], [1, 2], [2, 1]]), silent='uniform')

Align two precomputed pitch-class feature sequences (rows x frames).

The DTW behind [`align_score()`](_autosummary/denote.align.html.md#denote.align.align_score) and [`align_audio()`](_autosummary/denote.align.html.md#denote.align.align_audio), for callers
with their own features: a band-limited chroma, a chroma with a drone’s
steady background removed, a symbolic chroma at another resolution. Both
must have the same rows and be at `frame_rate` frames per second.

* **Parameters:**
  * **query** (`ndarray`) – The sequence to place (`query_times` / `audio_times`).
  * **reference** (`ndarray`) – The sequence it is placed on (`reference_times` /
    `score_times`).
  * **subsequence** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Match the shorter of the two anywhere inside the longer
    (default), else both start and end together.
  * **transpose** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Semitones to roll the reference’s pitch classes, or
    `"auto"` to try all twelve and keep the lowest-cost one (12-row
    chroma only).
  * **frame_rate** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Frames per second of both, to turn frames into seconds.
  * **steps** (`ndarray`) – DTW step sizes as (query frames, reference frames) rows. The
    default bounds the tempo ratio to half or double.
  * **silent** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – How a silent (zero) column counts: `"uniform"` (the flat
    chroma, the default) or `"zero"` (similar to nothing).
* **Return type:**
  [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment)
* **Returns:**
  A [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment); its `cost` is the mean cosine distance
  along the path (0 = same pitch content), its `raw["path"]` the
  (query, reference) frame pairs.

Example:

```default
a = denote.align_chroma(take_chroma, seed_chroma, frame_rate=10)
1 - a.cost  # mean cosine similarity along the alignment
```

### denote.align.align_score(score, audio, `*`, sr=None, subsequence=True, transpose=0, frame_rate=10.0, audio_sr=22050)

Align a score to a recording of (part of) the same music.

* **Parameters:**
  * **score** – A `pretty_midi.PrettyMIDI` or a `.mid` path (other score
    formats when `audiate` is installed).
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), `ndarray`]) – A recording: a path, or an array with `sr`.
  * **sr** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Sample rate when `audio` is an array.
  * **subsequence** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Match the recording anywhere inside the score (default),
    e.g. a one-minute clip against a full score. `False` forces the
    two to start and end together.
  * **transpose** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Semitones to shift the score’s pitch classes, or `"auto"`
    to try all twelve and keep the lowest-cost one.
  * **frame_rate** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Analysis frames per second for both sides.
  * **audio_sr** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Rate the audio is resampled to before analysis.
* **Return type:**
  [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment)
* **Returns:**
  A [`ScoreAlignment`](_autosummary/denote.align.html.md#denote.align.ScoreAlignment).

Example:

```default
a = denote.align_score("theme.mid", "recording_first_minute.wav")
a.audio_to_score(60.0)      # where the score is when the clip ends
a.cost                      # compare scores of the same piece
```

### denote.align.audio_chroma(audio, `*`, sr=None, frame_rate=10.0, audio_sr=22050)

L2-normalized 12 x frames constant-Q chroma of a recording.

* **Return type:**
  `ndarray`

### denote.align.score_chroma(score, `*`, frame_rate=10.0)

L2-normalized 12 x frames chroma of a score (drums excluded).

* **Return type:**
  `ndarray`


# _autosummary/denote.backends.html.md

# denote.backends

Backend packages for denote. Each subpackage provides a config.py and adapter.py.

### Modules

| [`basic_pitch`](_autosummary/denote.backends.basic_pitch.html.md#module-denote.backends.basic_pitch)               |                                                                                 |
|---------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`beat_this`](_autosummary/denote.backends.beat_this.html.md#module-denote.backends.beat_this)                   |                                                                                 |
| [`chroma_hmm`](_autosummary/denote.backends.chroma_hmm.html.md#module-denote.backends.chroma_hmm)                 | Model-free chord recognition: spectral-peak chroma, chord templates and an HMM. |
| [`demucs_mlx`](_autosummary/denote.backends.demucs_mlx.html.md#module-denote.backends.demucs_mlx)                 | HTDemucs source separation on MLX (demucs-mlx), run in its own environment.     |
| [`librosa_beats`](_autosummary/denote.backends.librosa_beats.html.md#module-denote.backends.librosa_beats)           |                                                                                 |
| [`librosa_key`](_autosummary/denote.backends.librosa_key.html.md#module-denote.backends.librosa_key)               | librosa key estimation backend: Krumhansl-Schmuckler over mean CQT chroma.      |
| [`librosa_pyin`](_autosummary/denote.backends.librosa_pyin.html.md#module-denote.backends.librosa_pyin)             |                                                                                 |
| [`pesto`](_autosummary/denote.backends.pesto.html.md#module-denote.backends.pesto)                           |                                                                                 |
| [`roformer`](_autosummary/denote.backends.roformer.html.md#module-denote.backends.roformer)                     | RoFormer source separation (audio-separator), run in its own environment.       |
| [`swift_f0`](_autosummary/denote.backends.swift_f0.html.md#module-denote.backends.swift_f0)                     |                                                                                 |
| [`torchaudio_hdemucs`](_autosummary/denote.backends.torchaudio_hdemucs.html.md#module-denote.backends.torchaudio_hdemucs) | torchaudio Hybrid Demucs source separation backend.                             |
| [`torchcrepe`](_autosummary/denote.backends.torchcrepe.html.md#module-denote.backends.torchcrepe)                 |                                                                                 |


# _autosummary/denote.backends.basic_pitch.html.md

# denote.backends.basic_pitch

### Modules

| [`adapter`](_autosummary/denote.backends.basic_pitch.adapter.html.md#module-denote.backends.basic_pitch.adapter)   | Adapter for Basic Pitch (Spotify) — audio to MIDI transcription.       |
|-------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| [`compat`](_autosummary/denote.backends.basic_pitch.compat.html.md#module-denote.backends.basic_pitch.compat)     | Make basic-pitch importable and runnable against today's dependencies. |
| [`config`](_autosummary/denote.backends.basic_pitch.config.html.md#module-denote.backends.basic_pitch.config)     | Configuration for the Basic Pitch (Spotify) backend.                   |


# _autosummary/denote.backends.basic_pitch.adapter.html.md

# denote.backends.basic_pitch.adapter

Adapter for Basic Pitch (Spotify) — audio to MIDI transcription.

### Classes

| [`Adapter`](_autosummary/denote.backends.basic_pitch.adapter.html.md#denote.backends.basic_pitch.adapter.Adapter)(config)   | Basic Pitch adapter for polyphonic note transcription.   |
|--------------------------------------------------------------------|----------------------------------------------------------|

### *class* denote.backends.basic_pitch.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Basic Pitch adapter for polyphonic note transcription.

#### transcribe(audio, `*`, sr=None, \*\*kwargs)

Transcribe audio to MIDI using Basic Pitch.

* **Parameters:**
  * **audio** – File path or numpy array.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters (onset_threshold, min_note_length, etc.)
* **Returns:**
  TranscriptionResult with .midi, .notes, and .raw fields.


# _autosummary/denote.backends.basic_pitch.compat.html.md

# denote.backends.basic_pitch.compat

Make basic-pitch importable and runnable against today’s dependencies.

basic-pitch pins old dependencies. On Python 3.12, pip resolves only 0.3.0 on
macOS, and no release at all on Linux (each pins a TensorFlow with no cp312
wheel), so it gets installed with `--no-deps`. Either way it runs against current
scipy, setuptools and stray TensorFlow leftovers. Three things then break (issue #2):

1. `import tensorflow` succeeds on an empty `tensorflow/` namespace folder (left
   by an uninstall), so basic-pitch sets `TF_PRESENT` and later fails on
   `import tensorflow.lite`.
2. resampy < 0.4.3, which basic-pitch pins, imports `pkg_resources`, removed
   from setuptools >= 81.
3. basic-pitch < 0.4 calls `scipy.signal.gaussian`, removed in scipy >= 1.13
   (now `scipy.signal.windows.gaussian`).

Each fix below is applied only when its failure condition holds, and each is scoped
as narrowly as the failure allows. Nothing is patched globally that a working
install would see: a real TensorFlow is left alone, `pkg_resources` is stubbed
only while resampy is imported, and the scipy alias is visible to basic-pitch’s
`note_creation` module only.

Use [`import_basic_pitch()`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.import_basic_pitch) rather than importing `basic_pitch` directly.

### Module Attributes

| [`MODEL_RUNTIMES`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.MODEL_RUNTIMES)     | Model runtimes basic-pitch can use, by import name, and the pip name to suggest.      |
|---------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| [`ONNX_MODEL_RELPATH`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.ONNX_MODEL_RELPATH) | The ONNX serialization of the ICASSP 2022 model, relative to the basic_pitch package. |

### Functions

| [`hide_broken_tensorflow`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.hide_broken_tensorflow)()              | Make `import tensorflow` fail if TensorFlow is only an empty folder.                 |
|----------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|
| [`import_basic_pitch`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.import_basic_pitch)()                  | Import basic-pitch with the fixes above; return `(predict, model_path)`.             |
| [`is_namespace_leftover`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.is_namespace_leftover)(name)           | True if `name` is importable only as an empty namespace package.                     |
| [`model_path`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.model_path)(basic_pitch)               | The model file to load: ONNX when onnxruntime is usable, else basic-pitch's default. |
| [`preload_resampy`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.preload_resampy)()                     | Import resampy even when `pkg_resources` is gone (setuptools >= 81).                 |
| [`restore_scipy_gaussian`](_autosummary/denote.backends.basic_pitch.compat.html.md#denote.backends.basic_pitch.compat.restore_scipy_gaussian)(note_creation) | Give `note_creation` a `scipy.signal.gaussian` if scipy no longer has one.           |

### denote.backends.basic_pitch.compat.MODEL_RUNTIMES *= {'coremltools': 'coremltools', 'onnxruntime': 'onnxruntime', 'tensorflow': 'tensorflow', 'tflite_runtime': 'tflite-runtime'}*

Model runtimes basic-pitch can use, by import name, and the pip name to suggest.

### denote.backends.basic_pitch.compat.ONNX_MODEL_RELPATH *= PosixPath('saved_models/icassp_2022/nmp.onnx')*

The ONNX serialization of the ICASSP 2022 model, relative to the basic_pitch package.

### denote.backends.basic_pitch.compat.hide_broken_tensorflow()

Make `import tensorflow` fail if TensorFlow is only an empty folder.

basic-pitch decides at import time whether TensorFlow is present from a bare
`import tensorflow`. If the leftover was already imported (say, by an earlier
`import basic_pitch`), it is evicted and basic-pitch’s `TF_PRESENT` reset,
which still takes effect as long as `basic_pitch.inference` is not yet
imported. Returns True if it hid a leftover.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### denote.backends.basic_pitch.compat.import_basic_pitch()

Import basic-pitch with the fixes above; return `(predict, model_path)`.

### denote.backends.basic_pitch.compat.is_namespace_leftover(name)

True if `name` is importable only as an empty namespace package.

That is what an uninstall leaves behind when stray files kept the folder: the
import succeeds, but nothing in it works.

```pycon
>>> is_namespace_leftover('json')
False
>>> is_namespace_leftover('surely_not_an_installed_module_xyz')
False
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### denote.backends.basic_pitch.compat.model_path(basic_pitch)

The model file to load: ONNX when onnxruntime is usable, else basic-pitch’s default.

ONNX loads the same everywhere, unlike the TensorFlow SavedModel, whose loader
breaks across TensorFlow versions.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### denote.backends.basic_pitch.compat.preload_resampy()

Import resampy even when `pkg_resources` is gone (setuptools >= 81).

resampy < 0.4.3 uses only `pkg_resources.resource_filename`. A stub providing
it is put in `sys.modules` for the duration of resampy’s import and removed
after, so no other library ever sees a partial `pkg_resources`. Returns True
if the stub was needed.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### denote.backends.basic_pitch.compat.restore_scipy_gaussian(note_creation)

Give `note_creation` a `scipy.signal.gaussian` if scipy no longer has one.

Only that module’s `scipy` name is replaced, by a proxy of the real scipy, so
scipy itself is not modified. Returns True if the alias was needed.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)


# _autosummary/denote.backends.basic_pitch.config.html.md

# denote.backends.basic_pitch.config

Configuration for the Basic Pitch (Spotify) backend.


# _autosummary/denote.backends.beat_this.html.md

# denote.backends.beat_this

### Modules

| [`adapter`](_autosummary/denote.backends.beat_this.adapter.html.md#module-denote.backends.beat_this.adapter)   | Adapter for Beat This! — transformer beat and downbeat tracking.     |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.beat_this.config.html.md#module-denote.backends.beat_this.config)     | Configuration for the Beat This! beat and downbeat tracking backend. |


# _autosummary/denote.backends.beat_this.adapter.html.md

# denote.backends.beat_this.adapter

Adapter for Beat This! — transformer beat and downbeat tracking.

### Module Attributes

| [`BEAT_THIS_SR`](_autosummary/denote.backends.beat_this.adapter.html.md#denote.backends.beat_this.adapter.BEAT_THIS_SR)       | The rate Beat This! computes its spectrogram at; audio is resampled to it here.   |
|---------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`MADMOM_PIP_INSTALL`](_autosummary/denote.backends.beat_this.adapter.html.md#denote.backends.beat_this.adapter.MADMOM_PIP_INSTALL) | What `dbn=True` needs.                                                            |

### Functions

| [`tempo_from_beats`](_autosummary/denote.backends.beat_this.adapter.html.md#denote.backends.beat_this.adapter.tempo_from_beats)(beats)   | BPM from the median inter-beat interval, or `None` with fewer than 2 beats.   |
|----------------------------------------------------------------------------|-------------------------------------------------------------------------------|

### Classes

| [`Adapter`](_autosummary/denote.backends.beat_this.adapter.html.md#denote.backends.beat_this.adapter.Adapter)(config)   | Beat This! adapter: beats and downbeats in seconds.   |
|--------------------------------------------------------------------|-------------------------------------------------------|

### *class* denote.backends.beat_this.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Beat This! adapter: beats and downbeats in seconds.

#### get_beats(audio, `*`, sr=None, \*\*kwargs)

Track beats and downbeats with Beat This!.

* **Parameters:**
  * **audio** – File path, numpy array or torch tensor.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters: `model` (checkpoint name, path or
    URL; default ‘final0’), `device`, `dbn` (madmom DBN
    post-processing), `float16`.
* **Returns:**
  BeatResult with .beats, .downbeats (seconds) and .tempo (BPM from the
  median inter-beat interval; None with fewer than two beats).

### denote.backends.beat_this.adapter.BEAT_THIS_SR *= 22050*

The rate Beat This! computes its spectrogram at; audio is resampled to it here.

### denote.backends.beat_this.adapter.MADMOM_PIP_INSTALL *= 'git+https://github.com/CPJKU/madmom.git'*

What `dbn=True` needs. PyPI’s madmom takes no Python that denote runs on.

### denote.backends.beat_this.adapter.tempo_from_beats(beats)

BPM from the median inter-beat interval, or `None` with fewer than 2 beats.

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/denote.backends.beat_this.config.html.md

# denote.backends.beat_this.config

Configuration for the Beat This! beat and downbeat tracking backend.


# _autosummary/denote.backends.chroma_hmm.html.md

# denote.backends.chroma_hmm

Model-free chord recognition: spectral-peak chroma, chord templates and an HMM.

### Modules

| [`adapter`](_autosummary/denote.backends.chroma_hmm.adapter.html.md#module-denote.backends.chroma_hmm.adapter)   | Adapter for the model-free chord recognizer in `denote.chords`.                     |
|------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.chroma_hmm.config.html.md#module-denote.backends.chroma_hmm.config)     | Configuration for the chroma_hmm chord backend (the single source of its defaults). |


# _autosummary/denote.backends.chroma_hmm.adapter.html.md

# denote.backends.chroma_hmm.adapter

Adapter for the model-free chord recognizer in `denote.chords`.

### Classes

| [`Adapter`](_autosummary/denote.backends.chroma_hmm.adapter.html.md#denote.backends.chroma_hmm.adapter.Adapter)(config)   | Chords as `[{start, end, label}]` in Harte syntax, free, vocabulary-restricted or aligned.   |
|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|

### *class* denote.backends.chroma_hmm.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Chords as `[{start, end, label}]` in Harte syntax, free, vocabulary-restricted or aligned.

#### get_chords(audio, `*`, sr=None, \*\*kwargs)

Recognize the chords of `audio`.

* **Parameters:**
  * **audio** – File path or numpy array.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – `vocabulary` (restrict the chords to this list), `sequence` (an ordered
    chord list the audio is known to follow, repeats allowed: returns when each
    happens, one segment per entry, `raw['positions']` giving the entry index;
    excludes `vocabulary` and `causal`), `qualities` (default vocabulary’s
    qualities: `("maj", "min")`; add `"7"`, `"maj7"`, `"min7"`…),
    `causal`, `dwell_s`, `kappa`, `harmonics`, `gate_db`, `no_chord_cos`, `window_s`,
    `hop_s`, `audio_sr`, `frontend` (`"peaks"` default, `"basic_pitch"`, or a callable;
    see `denote.chroma_frontends`). With `sequence`: `sections` (one key per entry; the order
    becomes tolerant: jumps between section starts at `jump_p`, skipped entries at
    `skip_p`).
* **Returns:**
  `intervals` (N, 2) seconds, Harte `labels` (`N` = no chord),
  `segments()` for `[{start, end, label}]`; `raw` holds the per-frame path,
  states and chroma.
* **Return type:**
  [*ChordResult*](_autosummary/denote.base.html.md#denote.base.ChordResult)


# _autosummary/denote.backends.chroma_hmm.config.html.md

# denote.backends.chroma_hmm.config

Configuration for the chroma_hmm chord backend (the single source of its defaults).


# _autosummary/denote.backends.demucs_mlx.html.md

# denote.backends.demucs_mlx

HTDemucs source separation on MLX (demucs-mlx), run in its own environment.

### Modules

| [`adapter`](_autosummary/denote.backends.demucs_mlx.adapter.html.md#module-denote.backends.demucs_mlx.adapter)   | Adapter for demucs-mlx: HTDemucs on MLX, in its own environment (`denote.isolated`).   |
|------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.demucs_mlx.config.html.md#module-denote.backends.demucs_mlx.config)     | Configuration for the demucs-mlx (HTDemucs on MLX) separation backend.                 |


# _autosummary/denote.backends.demucs_mlx.adapter.html.md

# denote.backends.demucs_mlx.adapter

Adapter for demucs-mlx: HTDemucs on MLX, in its own environment (`denote.isolated`).

### Classes

| [`Adapter`](_autosummary/denote.backends.demucs_mlx.adapter.html.md#denote.backends.demucs_mlx.adapter.Adapter)(config)   | HTDemucs (v4) on MLX: drums, bass, other, vocals (+ guitar, piano with htdemucs_6s).   |
|--------------------------------------------------------------------|----------------------------------------------------------------------------------------|

### *class* denote.backends.demucs_mlx.adapter.Adapter(config)

Bases: [`IsolatedSeparator`](_autosummary/denote.isolated.html.md#denote.isolated.IsolatedSeparator)

HTDemucs (v4) on MLX: drums, bass, other, vocals (+ guitar, piano with htdemucs_6s).

#### check(opts)

Refuse bad options before any environment is touched (default: none).

#### request(opts)

The `separate` request’s options (besides `mix`, `out_dir`, `sr`).


# _autosummary/denote.backends.demucs_mlx.config.html.md

# denote.backends.demucs_mlx.config

Configuration for the demucs-mlx (HTDemucs on MLX) separation backend.

### Module Attributes

| [`ENV_LOCK`](_autosummary/denote.backends.demucs_mlx.config.html.md#denote.backends.demucs_mlx.config.ENV_LOCK)   | Every package of the environment, pinned (`python -m denote.isolated lock demucs_mlx`).   |
|-------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| [`MODELS`](_autosummary/denote.backends.demucs_mlx.config.html.md#denote.backends.demucs_mlx.config.MODELS)     | The models this backend runs, with their stems (in the model's order).                    |

### denote.backends.demucs_mlx.config.ENV_LOCK *= PosixPath('/home/runner/work/denote/denote/denote/backends/demucs_mlx/env.lock')*

Every package of the environment, pinned (`python -m denote.isolated lock demucs_mlx`).

### denote.backends.demucs_mlx.config.MODELS *= {'htdemucs': ('drums', 'bass', 'other', 'vocals'), 'htdemucs_6s': ('drums', 'bass', 'other', 'vocals', 'guitar', 'piano'), 'htdemucs_ft': ('drums', 'bass', 'other', 'vocals')}*

The models this backend runs, with their stems (in the model’s order).


# _autosummary/denote.backends.librosa_beats.html.md

# denote.backends.librosa_beats

### Modules

| [`adapter`](_autosummary/denote.backends.librosa_beats.adapter.html.md#module-denote.backends.librosa_beats.adapter)   | Adapter for librosa beat tracking.                   |
|---------------------------------------------------------------------------------------------------------|------------------------------------------------------|
| [`config`](_autosummary/denote.backends.librosa_beats.config.html.md#module-denote.backends.librosa_beats.config)     | Configuration for the librosa beat tracking backend. |


# _autosummary/denote.backends.librosa_beats.adapter.html.md

# denote.backends.librosa_beats.adapter

Adapter for librosa beat tracking.

### Classes

| [`Adapter`](_autosummary/denote.backends.librosa_beats.adapter.html.md#denote.backends.librosa_beats.adapter.Adapter)(config)   | librosa beat tracker adapter.   |
|--------------------------------------------------------------------|---------------------------------|

### *class* denote.backends.librosa_beats.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

librosa beat tracker adapter.

#### get_beats(audio, `*`, sr=None, \*\*kwargs)

Track beats in audio using librosa.

* **Parameters:**
  * **audio** – File path or numpy array.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters (hop_length, start_bpm, tightness).
* **Returns:**
  BeatResult with .beats, .tempo fields.


# _autosummary/denote.backends.librosa_beats.config.html.md

# denote.backends.librosa_beats.config

Configuration for the librosa beat tracking backend.


# _autosummary/denote.backends.librosa_key.html.md

# denote.backends.librosa_key

librosa key estimation backend: Krumhansl-Schmuckler over mean CQT chroma.

### Modules

| [`adapter`](_autosummary/denote.backends.librosa_key.adapter.html.md#module-denote.backends.librosa_key.adapter)   | Adapter for key estimation from librosa chroma and published key profiles.                |
|-------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.librosa_key.config.html.md#module-denote.backends.librosa_key.config)     | Configuration for the librosa key estimation backend (the single source of its defaults). |


# _autosummary/denote.backends.librosa_key.adapter.html.md

# denote.backends.librosa_key.adapter

Adapter for key estimation from librosa chroma and published key profiles.

### Functions

| [`chroma_cens`](_autosummary/denote.backends.librosa_key.adapter.html.md#denote.backends.librosa_key.adapter.chroma_cens)(y, sr)                       | CENS chromagram: CQT chroma smoothed and quantized, robust to timbre.       |
|-------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`chroma_stft`](_autosummary/denote.backends.librosa_key.adapter.html.md#denote.backends.librosa_key.adapter.chroma_stft)(y, sr)                       | STFT chromagram: faster than CQT, coarser in the bass.                      |
| [`frame_rms`](_autosummary/denote.backends.librosa_key.adapter.html.md#denote.backends.librosa_key.adapter.frame_rms)(y, n_frames, \*[, hop_length]) | RMS per frame, resampled to `n_frames` (so any chroma callable can use it). |

### Classes

| [`Adapter`](_autosummary/denote.backends.librosa_key.adapter.html.md#denote.backends.librosa_key.adapter.Adapter)(config)   | Key estimation: weighted mean chroma correlated with 24 rotated key profiles.   |
|--------------------------------------------------------------------|---------------------------------------------------------------------------------|

### *class* denote.backends.librosa_key.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Key estimation: weighted mean chroma correlated with 24 rotated key profiles.

#### get_key(audio, `*`, sr=None, \*\*kwargs)

Estimate the key (tonic + mode) of a whole recording.

* **Parameters:**
  * **audio** – File path or numpy array.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – `profile` (a name in `denote.keys.KEY_PROFILES`, default
    `"krumhansl"`, or a `(major, minor)` pair of 12 weights),
    `chroma` (`"cqt"` default, `"stft"`, `"cens"`, or a callable
    `(y, sr) -> (12, frames)`), `audio_sr` (rate the audio is
    resampled to first, default 22050), `weighting` (`"energy"`
    default: frames weighted by RMS; or `"uniform"`), `min_rms`
    and `min_duration_s` (refuse quieter or shorter audio).
* **Returns:**
  KeyResult; `confidence` is the winning key’s Pearson correlation,
  `margin` its lead over the runner-up, `scores` all 24 keys best
  first, `raw` the averaged chroma, the RMS and the duration.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – audio shorter than `min_duration_s` or quieter than
      `min_rms`, or an unknown `chroma`/`weighting`/`profile`.

### denote.backends.librosa_key.adapter.chroma_cens(y, sr)

CENS chromagram: CQT chroma smoothed and quantized, robust to timbre.

### denote.backends.librosa_key.adapter.chroma_stft(y, sr)

STFT chromagram: faster than CQT, coarser in the bass.

### denote.backends.librosa_key.adapter.frame_rms(y, n_frames, `*`, hop_length=512)

RMS per frame, resampled to `n_frames` (so any chroma callable can use it).


# _autosummary/denote.backends.librosa_key.config.html.md

# denote.backends.librosa_key.config

Configuration for the librosa key estimation backend (the single source of its defaults).

### Module Attributes

| [`DFLT_MIN_RMS`](_autosummary/denote.backends.librosa_key.config.html.md#denote.backends.librosa_key.config.DFLT_MIN_RMS)        | Audio quieter than this overall RMS (-60 dBFS) is refused as "no music to key".   |
|----------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`DFLT_MIN_DURATION_S`](_autosummary/denote.backends.librosa_key.config.html.md#denote.backends.librosa_key.config.DFLT_MIN_DURATION_S) | too few notes to imply a key.                                                     |

### denote.backends.librosa_key.config.DFLT_MIN_DURATION_S *= 1.0*

too few notes to imply a key.

* **Type:**
  Audio shorter than this (seconds) is refused

### denote.backends.librosa_key.config.DFLT_MIN_RMS *= 0.001*

Audio quieter than this overall RMS (-60 dBFS) is refused as “no music to key”.


# _autosummary/denote.backends.librosa_pyin.html.md

# denote.backends.librosa_pyin

### Modules

| [`adapter`](_autosummary/denote.backends.librosa_pyin.adapter.html.md#module-denote.backends.librosa_pyin.adapter)   | Adapter for librosa pYIN — probabilistic pitch estimation.   |
|--------------------------------------------------------------------------------------------------------|--------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.librosa_pyin.config.html.md#module-denote.backends.librosa_pyin.config)     | Configuration for the librosa pYIN backend.                  |


# _autosummary/denote.backends.librosa_pyin.adapter.html.md

# denote.backends.librosa_pyin.adapter

Adapter for librosa pYIN — probabilistic pitch estimation.

### Classes

| [`Adapter`](_autosummary/denote.backends.librosa_pyin.adapter.html.md#denote.backends.librosa_pyin.adapter.Adapter)(config)   | librosa pYIN adapter for monophonic pitch estimation.   |
|--------------------------------------------------------------------|---------------------------------------------------------|

### *class* denote.backends.librosa_pyin.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

librosa pYIN adapter for monophonic pitch estimation.

#### get_pitch(audio, `*`, sr=None, \*\*kwargs)

Estimate pitch from audio using pYIN.

* **Parameters:**
  * **audio** – File path or numpy array.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters (min_frequency, max_frequency,
    hop_length, frame_length). Without `hop_length` the hop is a
    quarter of `frame_length`.
* **Returns:**
  PitchResult with .times, .frequencies, .confidence fields.


# _autosummary/denote.backends.librosa_pyin.config.html.md

# denote.backends.librosa_pyin.config

Configuration for the librosa pYIN backend.


# _autosummary/denote.backends.pesto.html.md

# denote.backends.pesto

### Modules

| [`adapter`](_autosummary/denote.backends.pesto.adapter.html.md#module-denote.backends.pesto.adapter)   | Adapter for PESTO — self-supervised pitch estimation (Sony CSL).   |
|-------------------------------------------------------------------------------------------------|--------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.pesto.config.html.md#module-denote.backends.pesto.config)     | Configuration for the PESTO pitch backend.                         |


# _autosummary/denote.backends.pesto.adapter.html.md

# denote.backends.pesto.adapter

Adapter for PESTO — self-supervised pitch estimation (Sony CSL).

### Functions

| [`frame_period`](_autosummary/denote.backends.pesto.adapter.html.md#denote.backends.pesto.adapter.frame_period)(step_size_ms, sr)   | Seconds between PESTO's frames for a `step_size_ms` step at `sr`.   |
|-----------------------------------------------------------------------------------|---------------------------------------------------------------------|

### Classes

| [`Adapter`](_autosummary/denote.backends.pesto.adapter.html.md#denote.backends.pesto.adapter.Adapter)(config)   | PESTO adapter for monophonic pitch/F0 estimation.   |
|--------------------------------------------------------------------|-----------------------------------------------------|

### *class* denote.backends.pesto.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

PESTO adapter for monophonic pitch/F0 estimation.

#### get_pitch(audio, `*`, sr=None, \*\*kwargs)

Estimate pitch from audio with PESTO.

* **Parameters:**
  * **audio** – File path, numpy array or torch tensor.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters: `step_size_ms` (default 10),
    `model` (checkpoint name or path), `reduction`, `device`,
    `confidence_threshold` (default 0.5), `normalize` (default
    True: peak-normalise first, since PESTO’s confidence falls with
    level and no frame is voiced at -30 dBFS; False passes the level
    through).
* **Returns:**
  PitchResult with .times, .frequencies (NaN where unvoiced) and
  .confidence; `.raw` holds the pitch, volume and activations.

### denote.backends.pesto.adapter.frame_period(step_size_ms, sr)

Seconds between PESTO’s frames for a `step_size_ms` step at `sr`.

PESTO rounds the step to whole samples (`int(step * sr / 1000 + 0.5)`), so
the true period is that hop over `sr`, not `step_size_ms / 1000`: at
22050 Hz a 10 ms step is 221 samples (10.023 ms), and times built from the
nominal step drift 0.23 % (0.7 s at 5 minutes).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)


# _autosummary/denote.backends.pesto.config.html.md

# denote.backends.pesto.config

Configuration for the PESTO pitch backend.


# _autosummary/denote.backends.roformer.html.md

# denote.backends.roformer

RoFormer source separation (audio-separator), run in its own environment.

### Modules

| [`adapter`](_autosummary/denote.backends.roformer.adapter.html.md#module-denote.backends.roformer.adapter)   | Adapter for RoFormer checkpoints via audio-separator, in its own environment.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.roformer.config.html.md#module-denote.backends.roformer.config)     | Configuration for the RoFormer separation backend (audio-separator).            |


# _autosummary/denote.backends.roformer.adapter.html.md

# denote.backends.roformer.adapter

Adapter for RoFormer checkpoints via audio-separator, in its own environment.

### Module Attributes

| [`MODEL_DIR_ENVVAR`](_autosummary/denote.backends.roformer.adapter.html.md#denote.backends.roformer.adapter.MODEL_DIR_ENVVAR)   | audio-separator's own variable for its weights folder (it wins when set).   |
|---------------------------------------------------------------------|-----------------------------------------------------------------------------|

### Functions

| [`checkpoint_license`](_autosummary/denote.backends.roformer.adapter.html.md#denote.backends.roformer.adapter.checkpoint_license)(model)   | `weights_license` and `commercial_use` of checkpoint `model`.   |
|------------------------------------------------------------------------------|-----------------------------------------------------------------|

### Classes

| [`Adapter`](_autosummary/denote.backends.roformer.adapter.html.md#denote.backends.roformer.adapter.Adapter)(config)   | RoFormer separation: the default checkpoint gives 'vocals' and 'other'.   |
|--------------------------------------------------------------------|---------------------------------------------------------------------------|

### *class* denote.backends.roformer.adapter.Adapter(config)

Bases: [`IsolatedSeparator`](_autosummary/denote.isolated.html.md#denote.isolated.IsolatedSeparator)

RoFormer separation: the default checkpoint gives ‘vocals’ and ‘other’.

#### separate(audio, `*`, sr=None, \*\*kwargs)

Separate a mix with a RoFormer checkpoint (see `IsolatedSeparator.separate`).

`result.raw` carries the checkpoint’s `weights_license` and
`commercial_use`: “unstated” / “unclear” for one whose card states none.

#### worker_init()

Keyword arguments of the worker’s `load`.

### denote.backends.roformer.adapter.MODEL_DIR_ENVVAR *= 'AUDIO_SEPARATOR_MODEL_DIR'*

audio-separator’s own variable for its weights folder (it wins when set).

### denote.backends.roformer.adapter.checkpoint_license(model)

`weights_license` and `commercial_use` of checkpoint `model`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)


# _autosummary/denote.backends.roformer.config.html.md

# denote.backends.roformer.config

Configuration for the RoFormer separation backend (audio-separator).

### Module Attributes

| [`ENV_LOCK`](_autosummary/denote.backends.roformer.config.html.md#denote.backends.roformer.config.ENV_LOCK)            | Every package of the environment, pinned (`python -m denote.isolated lock roformer`).   |
|----------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| [`DFLT_CHECKPOINT`](_autosummary/denote.backends.roformer.config.html.md#denote.backends.roformer.config.DFLT_CHECKPOINT)     | Kimberley Jensen's Mel-Band RoFormer vocals model.                                      |
| [`CHECKPOINTS`](_autosummary/denote.backends.roformer.config.html.md#denote.backends.roformer.config.CHECKPOINTS)         | Weights licence per checkpoint, for checkpoints whose card states one.                  |
| [`UNLISTED_CHECKPOINT`](_autosummary/denote.backends.roformer.config.html.md#denote.backends.roformer.config.UNLISTED_CHECKPOINT) | What is known of a community checkpoint whose card states no licence.                   |

### denote.backends.roformer.config.CHECKPOINTS *= {'vocals_mel_band_roformer.ckpt': {'commercial_use': 'yes', 'sha256': '87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e', 'source': 'https://huggingface.co/KimberleyJSN/melbandroformer', 'weights_license': 'MIT'}}*

Weights licence per checkpoint, for checkpoints whose card states one. Any other
checkpoint is reported with `UNLISTED_CHECKPOINT`.

### denote.backends.roformer.config.DFLT_CHECKPOINT *= 'vocals_mel_band_roformer.ckpt'*

Kimberley Jensen’s Mel-Band RoFormer
vocals model. audio-separator’s `vocals_mel_band_roformer.ckpt` is the file
published at [https://huggingface.co/KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer)
(`MelBandRoformer.ckpt`, same SHA-256 below), whose model card states
`license: mit`. (In UVR’s naming, “Kim Vocal 2” is a different, MDX-Net model.)

* **Type:**
  The checkpoint used when none is named

### denote.backends.roformer.config.ENV_LOCK *= PosixPath('/home/runner/work/denote/denote/denote/backends/roformer/env.lock')*

Every package of the environment, pinned (`python -m denote.isolated lock roformer`).

### denote.backends.roformer.config.UNLISTED_CHECKPOINT *= {'commercial_use': 'unclear', 'weights_license': 'unstated'}*

What is known of a community checkpoint whose card states no licence.


# _autosummary/denote.backends.swift_f0.html.md

# denote.backends.swift_f0

### Modules

| [`adapter`](_autosummary/denote.backends.swift_f0.adapter.html.md#module-denote.backends.swift_f0.adapter)   | Adapter for SwiftF0 — fast CNN pitch estimation on CPU (ONNX).   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.swift_f0.config.html.md#module-denote.backends.swift_f0.config)     | Configuration for the SwiftF0 pitch backend.                     |


# _autosummary/denote.backends.swift_f0.adapter.html.md

# denote.backends.swift_f0.adapter

Adapter for SwiftF0 — fast CNN pitch estimation on CPU (ONNX).

### Module Attributes

| [`SWIFT_F0_SR`](_autosummary/denote.backends.swift_f0.adapter.html.md#denote.backends.swift_f0.adapter.SWIFT_F0_SR)   | SwiftF0's model rate; audio is resampled to it here (so no soxr is needed).   |
|----------------------------------------------------------------|-------------------------------------------------------------------------------|

### Classes

| [`Adapter`](_autosummary/denote.backends.swift_f0.adapter.html.md#denote.backends.swift_f0.adapter.Adapter)(config)   | SwiftF0 adapter for monophonic pitch/F0 estimation.   |
|--------------------------------------------------------------------|-------------------------------------------------------|

### *class* denote.backends.swift_f0.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

SwiftF0 adapter for monophonic pitch/F0 estimation.

#### get_pitch(audio, `*`, sr=None, \*\*kwargs)

Estimate pitch from audio with SwiftF0.

* **Parameters:**
  * **audio** – File path, numpy array or torch tensor.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters: `min_frequency`, `max_frequency`
    (clipped to the model’s 46.875-2093.75 Hz), `confidence_threshold`
    (default 0.5, SwiftF0’s calibrated voicing threshold), `threads`,
    `normalize` (default True: peak-normalise first, since SwiftF0
    calls quiet input unvoiced; frames peaking below 1e-3 are forced
    unvoiced. False passes the level through).
* **Returns:**
  PitchResult with .times, .frequencies (NaN where unvoiced) and
  .confidence; `.raw` is SwiftF0’s own result (with loudness_db).

### denote.backends.swift_f0.adapter.SWIFT_F0_SR *= 16000*

SwiftF0’s model rate; audio is resampled to it here (so no soxr is needed).


# _autosummary/denote.backends.swift_f0.config.html.md

# denote.backends.swift_f0.config

Configuration for the SwiftF0 pitch backend.


# _autosummary/denote.backends.torchaudio_hdemucs.html.md

# denote.backends.torchaudio_hdemucs

torchaudio Hybrid Demucs source separation backend.

### Modules

| [`adapter`](_autosummary/denote.backends.torchaudio_hdemucs.adapter.html.md#module-denote.backends.torchaudio_hdemucs.adapter)   | Adapter for torchaudio's Hybrid Demucs bundles (`HDEMUCS_HIGH_MUSDB_PLUS` by default).   |
|--------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.torchaudio_hdemucs.config.html.md#module-denote.backends.torchaudio_hdemucs.config)     | Configuration for the torchaudio Hybrid Demucs separation backend.                       |


# _autosummary/denote.backends.torchaudio_hdemucs.adapter.html.md

# denote.backends.torchaudio_hdemucs.adapter

Adapter for torchaudio’s Hybrid Demucs bundles (`HDEMUCS_HIGH_MUSDB_PLUS` by default).

### Module Attributes

| [`MIN_FRAMES`](_autosummary/denote.backends.torchaudio_hdemucs.adapter.html.md#denote.backends.torchaudio_hdemucs.adapter.MIN_FRAMES)      | Shortest input HDemucs accepts for sure.                                       |
|------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`NORM_EPS`](_autosummary/denote.backends.torchaudio_hdemucs.adapter.html.md#denote.backends.torchaudio_hdemucs.adapter.NORM_EPS)        | Added to the mix's std before normalizing, so silence does not divide by zero. |
| [`HDEMUCS_BUNDLES`](_autosummary/denote.backends.torchaudio_hdemucs.adapter.html.md#denote.backends.torchaudio_hdemucs.adapter.HDEMUCS_BUNDLES) | The torchaudio.pipelines bundles this adapter runs (four-stem Hybrid Demucs).  |

### Classes

| [`Adapter`](_autosummary/denote.backends.torchaudio_hdemucs.adapter.html.md#denote.backends.torchaudio_hdemucs.adapter.Adapter)(config)   | Hybrid Demucs: drums, bass, other, vocals from a stereo mix.   |
|--------------------------------------------------------------------|----------------------------------------------------------------|

### *class* denote.backends.torchaudio_hdemucs.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Hybrid Demucs: drums, bass, other, vocals from a stereo mix.

#### separate(audio, `*`, sr=None, \*\*kwargs)

Separate a mix into stems.

* **Parameters:**
  * **audio** – File path, numpy array or torch tensor (mono, `(frames, channels)`
    or `(channels, frames)`); mono is duplicated to stereo.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters (see `config.param_map`):
    `segment_s` (chunk length; memory per chunk grows with it),
    `overlap_s` (crossfade between chunks, 0 allowed, shorter than
    `segment_s`), `device`, `bundle` (a torchaudio.pipelines name:
    `HDEMUCS_HIGH_MUSDB_PLUS` or `HDEMUCS_HIGH_MUSDB`), `sources`
    (stem names to keep, default all; the others are never stored).
* **Return type:**
  [`SeparationResult`](_autosummary/denote.base.html.md#denote.base.SeparationResult)
* **Returns:**
  SeparationResult with `(2, frames)` stems at the bundle’s rate (44.1 kHz).
  The model’s four stems add up to the mix up to its own error (a few %);
  `.vocals` is mono.

### denote.backends.torchaudio_hdemucs.adapter.HDEMUCS_BUNDLES *= ('HDEMUCS_HIGH_MUSDB_PLUS', 'HDEMUCS_HIGH_MUSDB')*

The torchaudio.pipelines bundles this adapter runs (four-stem Hybrid Demucs).

### denote.backends.torchaudio_hdemucs.adapter.MIN_FRAMES *= 1281*

Shortest input HDemucs accepts for sure. Measured on the torchaudio bundles
(nfft 4096, hop 1024): lengths 769..1024 and >= 1281 run, 1..768 and 1025..1280
fail inside `_spec` (“Spectrogram’s last dimension must be …”), because its
reflect padding falls back to extra zero padding that changes the frame count.
Shorter chunks are zero-padded to this and cropped back.

### denote.backends.torchaudio_hdemucs.adapter.NORM_EPS *= 1e-08*

Added to the mix’s std before normalizing, so silence does not divide by zero.


# _autosummary/denote.backends.torchaudio_hdemucs.config.html.md

# denote.backends.torchaudio_hdemucs.config

Configuration for the torchaudio Hybrid Demucs separation backend.


# _autosummary/denote.backends.torchcrepe.html.md

# denote.backends.torchcrepe

### Modules

| [`adapter`](_autosummary/denote.backends.torchcrepe.adapter.html.md#module-denote.backends.torchcrepe.adapter)   | Adapter for torchcrepe — GPU-accelerated pitch estimation.   |
|------------------------------------------------------------------------------------------------------|--------------------------------------------------------------|
| [`config`](_autosummary/denote.backends.torchcrepe.config.html.md#module-denote.backends.torchcrepe.config)     | Configuration for the torchcrepe backend.                    |


# _autosummary/denote.backends.torchcrepe.adapter.html.md

# denote.backends.torchcrepe.adapter

Adapter for torchcrepe — GPU-accelerated pitch estimation.

### Module Attributes

| [`CREPE_SR`](_autosummary/denote.backends.torchcrepe.adapter.html.md#denote.backends.torchcrepe.adapter.CREPE_SR)   | it resamples every input to it.   |
|-------------------------------------------------------------|-----------------------------------|

### Functions

| [`frame_period`](_autosummary/denote.backends.torchcrepe.adapter.html.md#denote.backends.torchcrepe.adapter.frame_period)(hop_length, sr)   | Seconds between torchcrepe's frames for `hop_length` samples at `sr`.   |
|---------------------------------------------------------------------------------|-------------------------------------------------------------------------|

### Classes

| [`Adapter`](_autosummary/denote.backends.torchcrepe.adapter.html.md#denote.backends.torchcrepe.adapter.Adapter)(config)   | torchcrepe adapter for pitch/F0 estimation.   |
|--------------------------------------------------------------------|-----------------------------------------------|

### *class* denote.backends.torchcrepe.adapter.Adapter(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

torchcrepe adapter for pitch/F0 estimation.

#### get_pitch(audio, `*`, sr=None, \*\*kwargs)

Estimate pitch from audio using CREPE.

* **Parameters:**
  * **audio** – File path or numpy array.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters (min_frequency, max_frequency,
    model, device, hop_length).
* **Returns:**
  PitchResult with .times, .frequencies, .confidence fields.

### denote.backends.torchcrepe.adapter.CREPE_SR *= 16000*

it resamples every input to it.

* **Type:**
  torchcrepe’s model rate

### denote.backends.torchcrepe.adapter.frame_period(hop_length, sr)

Seconds between torchcrepe’s frames for `hop_length` samples at `sr`.

torchcrepe resamples to 16 kHz and truncates the hop there
(`int(hop * 16000 / sr)`), so the frame period is that over 16000, not
`hop / sr`: at 22050 Hz a 220-sample hop is really 219.12 samples, and
times built from `hop / sr` drift 0.4 % (1.2 s at 5 minutes).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)


# _autosummary/denote.backends.torchcrepe.config.html.md

# denote.backends.torchcrepe.config

Configuration for the torchcrepe backend.


# _autosummary/denote.base.html.md

# denote.base

Core types and result dataclasses for denote.

### Module Attributes

| [`COMMERCIAL_USE_VALUES`](_autosummary/denote.base.html.md#denote.base.COMMERCIAL_USE_VALUES)   | What a backend's `commercial_use` config field may say, about using its OUTPUTS (what the model produces) commercially: the terms allow it (`"yes"`), forbid it (`"no"`), allow it under conditions such as a revenue cap or a use restriction (`"conditional"`), the terms are not settled: the licence is unstated, disputed or withdrawn, or the training-data chain is doubtful ("unclear"), or the weights are not public and a hosted service's own terms decide (`"provider terms"`, kept for a future hosted backend).   |
|--------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

### Classes

| [`BeatResult`](_autosummary/denote.base.html.md#denote.base.BeatResult)(beats[, downbeats, tempo, raw, ...])   | Result of beat/downbeat tracking.                                              |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`ChordResult`](_autosummary/denote.base.html.md#denote.base.ChordResult)(intervals[, labels, raw, backend])    | Result of chord recognition.                                                   |
| [`KeyResult`](_autosummary/denote.base.html.md#denote.base.KeyResult)(key, tonic, mode, confidence[, ...])    | Result of key estimation: tonic + mode, with every candidate key's score.      |
| [`NoteEvent`](_autosummary/denote.base.html.md#denote.base.NoteEvent)(start_time, end_time, pitch, velocity)  | A single note event with timing, pitch, and optional pitch bends.              |
| [`PitchResult`](_autosummary/denote.base.html.md#denote.base.PitchResult)(times, frequencies, confidence)       | Result of pitch/F0 estimation.                                                 |
| [`SeparationResult`](_autosummary/denote.base.html.md#denote.base.SeparationResult)(stems, sr[, raw, backend])       | Result of source separation: one `(channels, frames)` array per stem, at `sr`. |
| [`TranscriptionResult`](_autosummary/denote.base.html.md#denote.base.TranscriptionResult)(midi[, notes, raw, backend])  | Result of audio-to-MIDI transcription.                                         |

### *class* denote.base.BeatResult(beats, downbeats=<factory>, tempo=None, raw=None, backend='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of beat/downbeat tracking.

### denote.base.COMMERCIAL_USE_VALUES *= ('yes', 'no', 'conditional', 'unclear', 'provider terms')*

What a backend’s `commercial_use` config field may say, about using its
OUTPUTS (what the model produces) commercially: the terms allow it (`"yes"`),
forbid it (`"no"`), allow it under conditions such as a revenue cap or a use
restriction (`"conditional"`), the terms are not settled: the licence is
unstated, disputed or withdrawn, or the training-data chain is doubtful
(“unclear”), or the weights are not public and a hosted service’s own terms
decide (`"provider terms"`, kept for a future hosted backend). The field is
about using outputs commercially; obligations on redistributing the weights
themselves (LGPL and the like) belong in `weights_license` (with prose in
`weights_license_note`). The same tuple as arioso’s.

### *class* denote.base.ChordResult(intervals, labels=list(), raw=None, backend='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of chord recognition.

#### *classmethod* from_segments(segments, `*`, raw=None, backend='')

Build a result from `[{start, end, label}]`.

* **Return type:**
  [`ChordResult`](_autosummary/denote.base.html.md#denote.base.ChordResult)

#### segments()

`[{start, end, label}]`: the shape JAMS / Harte-label consumers read.

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### *class* denote.base.KeyResult(key, tonic, mode, confidence, margin=0.0, scores=dict(), profile='', raw=None, backend='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of key estimation: tonic + mode, with every candidate key’s score.

`confidence` is the winning key’s score: for profile backends (`librosa_key`)
the Pearson correlation, in [-1, 1], between the recording’s mean chroma and that
key’s profile. It measures fit, and is not a probability. `margin` is the
winner’s score minus the runner-up’s; a small margin means two keys fit about
equally well, most often the relative key (C major / A minor share every pitch
class), the parallel key or a key a fifth away. Look at `ranked` before
trusting the winner when the margin is small.

#### *property* ranked *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[Tuple](https://docs.python.org/3/library/typing.html#typing.Tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [float](https://docs.python.org/3/builtins/functions.html#float)]]*

`[(key, score), ...]` for every candidate key, best first (`scores`’ order).

#### *property* relative *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The relative key of the estimate (C major -> A minor); `""` if none applies.

Only major and minor have a relative key here; a backend reporting another
mode (dorian, …) gets `""`.

#### *property* runner_up *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The second-best key (`""` when only one was scored).

### *class* denote.base.NoteEvent(start_time, end_time, pitch, velocity, pitch_bends=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A single note event with timing, pitch, and optional pitch bends.

### *class* denote.base.PitchResult(times, frequencies, confidence, raw=None, backend='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of pitch/F0 estimation.

### *class* denote.base.SeparationResult(stems, sr, raw=None, backend='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of source separation: one `(channels, frames)` array per stem, at `sr`.

#### mono(name)

Stem `name` averaged to one channel.

* **Return type:**
  `ndarray`

#### *property* vocals *: ndarray*

`separate(song, sr=sr).vocals`.

* **Type:**
  The vocals stem, mono

### *class* denote.base.TranscriptionResult(midi, notes=list(), raw=None, backend='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of audio-to-MIDI transcription.


# _autosummary/denote.benchmark.html.md

# denote.benchmark

Score chord recognition against a labelled set with `mir_eval`, the same way for any backend.

A labelled set is an iterable of `(audio, reference)` pairs (or `ChordItem`); a reference is
`(intervals, labels)` or `[{start, end, label}]`, labels in Harte syntax. Scores are
`mir_eval.chord` weighted chord symbol recall (`root`, `majmin`, `sevenths`, …) plus
segmentation quality, per item and pooled (duration-weighted over the whole set).

```pycon
>>> from denote.benchmark import ChordItem, evaluate_chords
>>> report = evaluate_chords(items)
>>> report["pooled"]["majmin"]
0.71
```

`guitarset_items(root)` yields GuitarSet’s microphone comping takes (needs `jams`);
`load_jams_chords` reads any JAMS chord annotation. `mir_eval` is imported lazily and comes
with the `eval` extra.

### Module Attributes

| [`DFLT_METRICS`](_autosummary/denote.benchmark.html.md#denote.benchmark.DFLT_METRICS)   | mir_eval.chord comparison functions scored by default, loosest to strictest   |
|-----------------------------------------------------------------|-------------------------------------------------------------------------------|

### Functions

| [`evaluate_chords`](_autosummary/denote.benchmark.html.md#denote.benchmark.evaluate_chords)(items, \*[, backend, ...])       | Run a chord recogniser over a labelled set and score it.                                    |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| [`guitarset_items`](_autosummary/denote.benchmark.html.md#denote.benchmark.guitarset_items)(root, \*[, players, annotation]) | GuitarSet microphone comping takes as <br/><br/>```<br/>``<br/>```<br/><br/>ChordItem\`\`s. |
| [`load_jams_chords`](_autosummary/denote.benchmark.html.md#denote.benchmark.load_jams_chords)(path, \*[, index, namespace])   | `(intervals, labels)` of the `index`-th chord annotation of a JAMS file (needs `jams`).     |
| [`score_chords`](_autosummary/denote.benchmark.html.md#denote.benchmark.score_chords)(reference, estimate, \*[, ...])     | Score one estimate against one reference.                                                   |

### Classes

| [`ChordItem`](_autosummary/denote.benchmark.html.md#denote.benchmark.ChordItem)(audio, reference[, name, sr, kwargs])   | One labelled recording: audio (path or array + `sr`) and its reference chords.   |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|

### *class* denote.benchmark.ChordItem(audio, reference, name='', sr=None, kwargs=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One labelled recording: audio (path or array + `sr`) and its reference chords.

### denote.benchmark.DFLT_METRICS *= ('root', 'majmin', 'sevenths')*

mir_eval.chord comparison functions scored by default, loosest to strictest

### denote.benchmark.evaluate_chords(items, `*`, backend=None, recognizer=None, metrics=('root', 'majmin', 'sevenths'), \*\*backend_kwargs)

Run a chord recogniser over a labelled set and score it.

* **Parameters:**
  * **items** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)) – `(audio, reference)` pairs or `ChordItem`.
  * **backend** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – A chords backend name (default: the registry’s default for chords).
  * **recognizer** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)]) – Instead of a backend, any `f(audio, **kwargs) -> ChordResult`.
  * **metrics** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – `mir_eval.chord` comparison names.
  * **\*\*backend_kwargs** – passed to every call (e.g. `vocabulary=`, `causal=True`).
* **Returns:**
  {name: {metric: ratio, …, “segmentation”: …}}, “pooled”: {metric: ratio},
  “n_items”: n, “backend”: name}\`\`. Pooled ratios weight each item by its duration.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### denote.benchmark.guitarset_items(root, `*`, players=None, annotation='performed')

GuitarSet microphone comping takes as 

```
``
```

ChordItem\`\`s.

`root` holds `audio_mono-mic/*_comp_mic.wav` and `ann/*.jams` (the dataset’s layout,
CC BY 4.0). `players` restricts to those player numbers 0-5; `annotation` is `"performed"`
(what was played) or `"instructed"` (the lead sheet).

### denote.benchmark.load_jams_chords(path, `*`, index=0, namespace='chord')

`(intervals, labels)` of the `index`-th chord annotation of a JAMS file (needs `jams`).

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)]

### denote.benchmark.score_chords(reference, estimate, `*`, duration=None, metrics=('root', 'majmin', 'sevenths'))

Score one estimate against one reference. Both are `(intervals, labels)` or segment lists.

Returns `{metric: (credit_seconds, total_seconds), ..., "segmentation": {...}}`: seconds, not
ratios, so a set can be pooled by summing. Time outside either annotation counts as `N`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)


# _autosummary/denote.chords.html.md

# denote.chords

Model-free chord recognition: spectral-peak chroma, chord templates, a hidden Markov model.

The pieces behind the `chroma_hmm` backend, usable on their own:

- `peaks_chroma(y, sr)`: a `(frames, 12)` chroma from spectral peaks, log-compressed
- `chord_templates(vocabulary)`: unit templates with each tone’s overtones folded in
- `decode_chords(chroma, ...)`: free decoding (Viterbi, or the causal forward filter),
  optionally restricted to a `vocabulary`
- `align_sequence(chroma, sequence)`: a left-to-right decode through a known ordered
  chord list (chord-sequence-to-audio alignment: *when* each chord happens)

Labels are Harte syntax (`C:maj`, `A:min7`, `N` for no chord), the vocabulary of
`mir_eval.chord` and the JAMS chord namespace. All times are seconds.

```pycon
>>> chord_label(9, "min")
'A:min'
>>> parse_chord_label("Am7")
('A:min7', 9, (0, 3, 7, 10))
```

### Module Attributes

| [`QUALITY_INTERVALS`](_autosummary/denote.chords.html.md#denote.chords.QUALITY_INTERVALS)   | Harte shorthand -> semitone intervals above the root.                                                      |
|----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| [`DFLT_NO_CHORD_COS`](_autosummary/denote.chords.html.md#denote.chords.DFLT_NO_CHORD_COS)   | flat between 0.4 and 0.6).                                                                                 |
| [`DFLT_JUMP_P`](_autosummary/denote.chords.html.md#denote.chords.DFLT_JUMP_P)         | Per-transition probabilities of the order-tolerant alignment (a jump to a section start, a skipped entry). |

### Functions

| [`align_sequence`](_autosummary/denote.chords.html.md#denote.chords.align_sequence)(chroma, sequence[, level_db, ...])   | Force the decode through `sequence` (repeats allowed): a left-to-right HMM.                                                                                                                                                                                                                                                                                      |
|------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`chord_label`](_autosummary/denote.chords.html.md#denote.chords.chord_label)(root, quality)                          | Harte label of a pitch class and a quality shorthand.                                                                                                                                                                                                                                                                                                            |
| [`chord_templates`](_autosummary/denote.chords.html.md#denote.chords.chord_templates)(vocabulary, \*[, harmonics, ...])   | `(K, 12)` unit-norm templates and the Harte labels, one per vocabulary entry.                                                                                                                                                                                                                                                                                    |
| [`decode_chords`](_autosummary/denote.chords.html.md#denote.chords.decode_chords)(chroma[, level_db, ...])              | `(path, states)`: the state index per frame and the Harte labels (`N` last).                                                                                                                                                                                                                                                                                     |
| [`default_vocabulary`](_autosummary/denote.chords.html.md#denote.chords.default_vocabulary)([qualities])                     | Every root x quality as Harte labels, qualities outermost (<br/><br/>```<br/>``<br/>```<br/><br/>C:maj .                                                                                                                                                                                                                                                         |
| [`emissions`](_autosummary/denote.chords.html.md#denote.chords.emissions)(chroma, templates[, level_db, ...])       | `(frames, K + 1)` normalised likelihoods `exp(kappa * cosine)`; the last column is the no-chord state: a fixed cosine `no_chord_cos` (a frame is a chord only when some template matches better; `None` uses the cosine with flat chroma instead, which log compression makes far too high), and it wins in frames more than `gate_db` below the loudest so far. |
| [`frame_starts`](_autosummary/denote.chords.html.md#denote.chords.frame_starts)(n_samples, frame_length, hop)          | The first sample of each whole frame, frame `t` starting at `t * hop` rounded.                                                                                                                                                                                                                                                                                   |
| [`parse_chord_label`](_autosummary/denote.chords.html.md#denote.chords.parse_chord_label)(label)                            | `(harte_label, root_pc, intervals)` of a chord given as Harte (`A:min7`) or in common symbols (`F#m`, `Bb`; sevenths and the like need `chordsym`).                                                                                                                                                                                                              |
| [`path_to_segments`](_autosummary/denote.chords.html.md#denote.chords.path_to_segments)(path, labels, \*, hop_s[, ...])    | Run-length the per-frame path into `[{start, end, label}]` (frame `t` spans `t * hop_s` +- half a hop).                                                                                                                                                                                                                                                          |
| [`peaks_chroma`](_autosummary/denote.chords.html.md#denote.chords.peaks_chroma)(y, sr, \*[, window_s, hop_s, ...])     | `(chroma (frames, 12), level_db (frames,))` from spectral peaks only (HPCP-like).                                                                                                                                                                                                                                                                                |

### denote.chords.DFLT_JUMP_P *= 0.01*

Per-transition probabilities of the order-tolerant alignment (a jump to a section start, a skipped entry).

### denote.chords.DFLT_NO_CHORD_COS *= 0.5*

flat between 0.4 and 0.6).

* **Type:**
  Cosine a frame must beat to be a chord (measured on GuitarSet

### denote.chords.QUALITY_INTERVALS *= {'6': (0, 4, 7, 9), '7': (0, 4, 7, 10), 'aug': (0, 4, 8), 'dim': (0, 3, 6), 'dim7': (0, 3, 6, 9), 'hdim7': (0, 3, 6, 10), 'maj': (0, 4, 7), 'maj7': (0, 4, 7, 11), 'min': (0, 3, 7), 'min6': (0, 3, 7, 9), 'min7': (0, 3, 7, 10), 'sus2': (0, 2, 7), 'sus4': (0, 5, 7)}*

Harte shorthand -> semitone intervals above the root. The SSOT for template tones.

### denote.chords.align_sequence(chroma, sequence, level_db=None, `*`, hop_s=0.046, kappa=20.0, gate_db=45.0, no_chord_cos=0.5, harmonics=0.6, stay=None, sections=None, jump_p=0.01, skip_p=0.02)

Force the decode through `sequence` (repeats allowed): a left-to-right HMM.

With `sections` the order is tolerant, as in JumpDTW (Fremerey et al. 2010): `sections` is
one key per entry (a system or page number, a section name): a new section starts where the
key changes. At the end of a section the decode may jump
to the start of any section (a repeat, a skip, a D.S.), at cost `jump_p`; within a section
it may skip one entry (a chord the recording leaves out), at cost `skip_p`; it may start
at any section and stop after any. Without `sections` the order is strict.

Returns `(path, labels, positions)`: `path[t]` indexes `labels`, one label per
position of `[N, *sequence, N]` (a no-chord state may precede and follow the sequence, for
an intro or an outro); `positions[t]` is the sequence index of frame `t` (`-1` for the
no-chord ends), which keeps two equal neighbouring chords apart.

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### denote.chords.chord_label(root, quality)

Harte label of a pitch class and a quality shorthand.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.chords.chord_templates(vocabulary, `*`, harmonics=0.6, n_harmonics=6)

`(K, 12)` unit-norm templates and the Harte labels, one per vocabulary entry.

`harmonics` > 0 adds each chord tone’s overtones (harmonic `h` weighted `harmonics**(h-1)`),
which is how a played chord actually fills the chroma; 0 gives binary templates.

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### denote.chords.decode_chords(chroma, level_db=None, `*`, vocabulary=None, hop_s=0.046, dwell_s=2.0, kappa=20.0, gate_db=45.0, no_chord_cos=0.5, harmonics=0.6, causal=False)

`(path, states)`: the state index per frame and the Harte labels (`N` last).

`vocabulary` restricts the states to those chords (default: every major and minor triad).
A chord stays for `dwell_s` seconds on average. `causal=True` reads a frame’s decision
from the frames up to it only (what a live follower can know); default is offline Viterbi.

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### denote.chords.default_vocabulary(qualities=('maj', 'min'))

Every root x quality as Harte labels, qualities outermost (`C:maj ... B:maj, C:min ...`).

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### denote.chords.emissions(chroma, templates, level_db=None, `*`, kappa=20.0, gate_db=45.0, no_chord_cos=0.5)

`(frames, K + 1)` normalised likelihoods `exp(kappa * cosine)`; the last column is the
no-chord state: a fixed cosine `no_chord_cos` (a frame is a chord only when some template
matches better; `None` uses the cosine with flat chroma instead, which log compression
makes far too high), and it wins in frames more than `gate_db` below the loudest so far.

* **Return type:**
  `ndarray`

### denote.chords.frame_starts(n_samples, frame_length, hop)

The first sample of each whole frame, frame `t` starting at `t * hop` rounded.

`hop` may be fractional (seconds times a rate rarely gives whole samples): each start is
rounded by itself, so the frames stay within half a sample of `t * hop` however long the
signal, where a hop rounded once would drift.

```pycon
>>> frame_starts(12, 4, 2.6).tolist()
[0, 3, 5, 8]
```

* **Return type:**
  `ndarray`

### denote.chords.parse_chord_label(label)

`(harte_label, root_pc, intervals)` of a chord given as Harte (`A:min7`) or in common
symbols (`F#m`, `Bb`; sevenths and the like need `chordsym`). Raises `ValueError` when unreadable.

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]

### denote.chords.path_to_segments(path, labels, `*`, hop_s, duration=None, split_on=None)

Run-length the per-frame path into `[{start, end, label}]` (frame `t` spans
`t * hop_s` +- half a hop). `split_on` (e.g. sequence positions) also cuts where it changes.

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### denote.chords.peaks_chroma(y, sr, `*`, window_s=0.186, hop_s=0.046, min_hz=55.0, max_hz=2100.0, floor_db=50.0, log_compression=100.0)

`(chroma (frames, 12), level_db (frames,))` from spectral peaks only (HPCP-like).

Local maxima within `floor_db` of the frame’s top and between `min_hz` and `max_hz`;
frequency refined by parabolic interpolation; each peak goes to its nearest pitch class,
weighted by `cos^2` of its distance in semitones, and its magnitude is compressed as
`log(1 + log_compression * |X| / frame max)`. Frame `t` is centred at `t * hop_s`.

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, `ndarray`]


# _autosummary/denote.chroma_frontends.html.md

# denote.chroma_frontends

Chroma front ends for chord recognition: strategies `(y, sr, *, hop_s, window_s) -> (chroma, level_db)`.

`chroma` is `(frames, 12)` with frame `t` centred at `t * hop_s` seconds, `level_db` the
frame energy in dB (for the no-chord gate). `FRONTENDS` maps a name to its function; add one
with `FRONTENDS["mine"] = f` or pass the callable as `frontend=`.

- `peaks`: spectral-peak chroma, no model (`denote.chords.peaks_chroma`); the default.
- `basic_pitch`: Basic Pitch’s note posteriors (a learned polyphonic note model, Apache-2.0)
  folded to 12 pitch classes. Needs `basic-pitch` (the `basic_pitch` extra).
- madmom’s deep chroma (`DeepChromaProcessor`) is a good fit for full mixes but its weights are
  CC BY-NC-SA: wrap it as a callable of this shape for non-commercial use; it is not a default.

### Module Attributes

| [`BASIC_PITCH_LOWEST_MIDI`](_autosummary/denote.chroma_frontends.html.md#denote.chroma_frontends.BASIC_PITCH_LOWEST_MIDI)   | Basic Pitch's lowest output pitch (A0) as a MIDI number; its note posteriors cover 88 semitones.                                                                                                                                         |
|----------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`BASIC_PITCH_FPS`](_autosummary/denote.chroma_frontends.html.md#denote.chroma_frontends.BASIC_PITCH_FPS)           | 22050 Hz audio, 256-sample hop.                                                                                                                                                                                                          |
| [`FRONTEND_TUNING`](_autosummary/denote.chroma_frontends.html.md#denote.chroma_frontends.FRONTEND_TUNING)           | Decoder settings each front end was tuned with (GuitarSet dev takes), used when the caller passes none: Basic Pitch's posteriors are sparse and already note-like, so no overtone templates, a softer match and a lower no-chord cosine. |

### Functions

| [`basic_pitch_chroma`](_autosummary/denote.chroma_frontends.html.md#denote.chroma_frontends.basic_pitch_chroma)(y, sr, \*, hop_s, window_s)   | Basic Pitch `posterior` ('note' or 'onset' or 'contour') folded to pitch classes, averaged to the `hop_s` grid; `power` compresses it (`< 1`) before the fold.   |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`frame_level_db`](_autosummary/denote.chroma_frontends.html.md#denote.chroma_frontends.frame_level_db)(y, sr, hop_s, window_s)           | Frame energy in dB, frames centred at `t * hop_s`.                                                                                                               |
| [`resolve_frontend`](_autosummary/denote.chroma_frontends.html.md#denote.chroma_frontends.resolve_frontend)(frontend)                       | A front-end callable from a name in `FRONTENDS` or a callable.                                                                                                   |

### denote.chroma_frontends.BASIC_PITCH_FPS *= 86.1328125*

22050 Hz audio, 256-sample hop.

* **Type:**
  Basic Pitch’s model output frame rate

### denote.chroma_frontends.BASIC_PITCH_LOWEST_MIDI *= 21*

Basic Pitch’s lowest output pitch (A0) as a MIDI number; its note posteriors cover 88 semitones.

### denote.chroma_frontends.FRONTEND_TUNING *: [Dict](https://docs.python.org/3/library/typing.html#typing.Dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)]* *= {'basic_pitch': {'harmonics': 0.0, 'kappa': 10.0, 'no_chord_cos': 0.4}}*

Decoder settings each front end was tuned with (GuitarSet dev takes), used when the caller
passes none: Basic Pitch’s posteriors are sparse and already note-like, so no overtone
templates, a softer match and a lower no-chord cosine.

### denote.chroma_frontends.basic_pitch_chroma(y, sr, `*`, hop_s, window_s, posterior='note', power=1.0)

Basic Pitch `posterior` (‘note’ or ‘onset’ or ‘contour’) folded to pitch classes, averaged
to the `hop_s` grid; `power` compresses it (`< 1`) before the fold.

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, `ndarray`]

### denote.chroma_frontends.frame_level_db(y, sr, hop_s, window_s)

Frame energy in dB, frames centred at `t * hop_s`.

* **Return type:**
  `ndarray`

### denote.chroma_frontends.resolve_frontend(frontend)

A front-end callable from a name in `FRONTENDS` or a callable.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)


# _autosummary/denote.compare.html.md

# denote.compare

Compare a version of a piece with a reference: harmony and sound, on the same moments (denote#3).

[`align_audio()`](_autosummary/denote.align.html.md#denote.align.align_audio) measures how closely a version follows the
reference’s harmony and melody (chroma DTW), and is blind to timbre on purpose.
[`compare_audio()`](_autosummary/denote.compare.html.md#denote.compare.compare_audio) adds the other half, how close the *sound* is, and keeps
both on one footing: the two recordings are aligned once, and every metric reads
the same warping path, so each compares the same musical moments.

Metrics are a registry ([`METRICS`](_autosummary/denote.compare.html.md#denote.compare.METRICS), a `name -> metric` mapping you can
extend or replace through `metrics=`): a metric is a callable taking an
[`AlignedPair`](_autosummary/denote.compare.html.md#denote.compare.AlignedPair) and returning a distance (lower is closer). An embedding
metric (CLAP, MERT, a Fréchet-style distance) is one more entry, with no change
to callers.

Built in:

- `"chroma"`: the alignment’s own cost, mean cosine distance between chroma
  frames along the path (0 identical pitch content, 1 unrelated). Measured on an
  orchestral minute, an unrelated piece in the same key and style scored about
  0.16-0.21 against the reference, so it discriminates mainly below about 0.15.
- `"timbre"`: MFCCs `c1..c19` (`c0`, loudness, left out) of both
  recordings, each coefficient z-scored with statistics pooled over both (so a
  global difference in spectral shape is kept, not normalised away), then the
  root-mean-square difference per coefficient, averaged along the path. 0 is the
  same sound; two unrelated timbres are typically around 1. The starter it
  replaces (z-scored per recording) separated a General MIDI render
  (0.46-0.79) from a light audio-to-audio pass of the original (0.41); it is a
  coarse spectral-envelope measure, not a perceptual one.

### Module Attributes

| [`Metric`](_autosummary/denote.compare.html.md#denote.compare.Metric)       | an aligned pair -> a distance (lower is closer).                                                            |
|---------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| [`METRICS`](_autosummary/denote.compare.html.md#denote.compare.METRICS)      | The built-in metrics, by name.                                                                              |
| [`DFLT_METRICS`](_autosummary/denote.compare.html.md#denote.compare.DFLT_METRICS) | What [`compare_audio()`](_autosummary/denote.compare.html.md#denote.compare.compare_audio) computes when `metrics` is not given. |

### Functions

| [`compare_audio`](_autosummary/denote.compare.html.md#denote.compare.compare_audio)(audio, reference, \*[, ...])   | How close `audio` is to `reference`, metric by metric, on the same musical moments.   |
|-----------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| [`chroma_metric`](_autosummary/denote.compare.html.md#denote.compare.chroma_metric)(pair)                          | The alignment's chroma cost: mean cosine distance along the path.                     |
| [`timbre_metric`](_autosummary/denote.compare.html.md#denote.compare.timbre_metric)(pair, \*[, n_mfcc])            | Mean RMS difference of pooled-z-scored MFCCs `c1..` along the path; see the module.   |

### Classes

| [`AlignedPair`](_autosummary/denote.compare.html.md#denote.compare.AlignedPair)(audio, reference, sr, ...)   | Two recordings at one rate, and the alignment between them, as metrics see them.    |
|-------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`AudioComparison`](_autosummary/denote.compare.html.md#denote.compare.AudioComparison)(scores, alignment)       | Distances between a version and a reference (lower is closer), and their alignment. |

### *class* denote.compare.AlignedPair(audio, reference, sr, frame_rate, alignment)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Two recordings at one rate, and the alignment between them, as metrics see them.

`audio` and `reference` are mono samples at `sr`; `alignment.raw["path"]`
holds the warping path as `(audio frame, reference frame)` rows at
`frame_rate` frames per second (hop `hop_length` samples).

### *class* denote.compare.AudioComparison(scores, alignment)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Distances between a version and a reference (lower is closer), and their alignment.

`scores` maps each metric name to its distance; `comparison["timbre"]`
reads one.

### denote.compare.DFLT_METRICS *= ('chroma', 'timbre')*

What [`compare_audio()`](_autosummary/denote.compare.html.md#denote.compare.compare_audio) computes when `metrics` is not given.

### denote.compare.METRICS *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Callable](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[AlignedPair](_autosummary/denote.compare.html.md#denote.compare.AlignedPair)], [float](https://docs.python.org/3/builtins/functions.html#float)]]* *= mappingproxy({'chroma': <function chroma_metric>, 'timbre': <function timbre_metric>})*

The built-in metrics, by name.

### denote.compare.Metric

an aligned pair -> a distance (lower is closer).

* **Type:**
  A metric

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`AlignedPair`](_autosummary/denote.compare.html.md#denote.compare.AlignedPair)], [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### denote.compare.chroma_metric(pair)

The alignment’s chroma cost: mean cosine distance along the path.

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### denote.compare.compare_audio(audio, reference, \*, metrics=('chroma', 'timbre'), registry=mappingproxy({'chroma': <function chroma_metric>, 'timbre': <function timbre_metric>}), sr=None, reference_sr=None, subsequence=False, transpose=0, frame_rate=10.0, audio_sr=22050)

How close `audio` is to `reference`, metric by metric, on the same musical moments.

* **Parameters:**
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), `ndarray`]) – The version to judge: a path, or an array with `sr`.
  * **reference** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), `ndarray`]) – The reference: a path, or an array with `reference_sr`.
  * **metrics** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`AlignedPair`](_autosummary/denote.compare.html.md#denote.compare.AlignedPair)], [`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – Metric names looked up in `registry`, or a `{name: metric}`
    mapping used as is (to add one without registering it).
  * **registry** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`AlignedPair`](_autosummary/denote.compare.html.md#denote.compare.AlignedPair)], [`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – Where names are looked up (default [`METRICS`](_autosummary/denote.compare.html.md#denote.compare.METRICS)).
  * **subsequence** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – As for
    [`align_audio()`](_autosummary/denote.align.html.md#denote.align.align_audio), which is run once and shared.
  * **transpose** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – As for
    [`align_audio()`](_autosummary/denote.align.html.md#denote.align.align_audio), which is run once and shared.
  * **frame_rate** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – As for
    [`align_audio()`](_autosummary/denote.align.html.md#denote.align.align_audio), which is run once and shared.
  * **audio_sr** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – As for
    [`align_audio()`](_autosummary/denote.align.html.md#denote.align.align_audio), which is run once and shared.
* **Return type:**
  [`AudioComparison`](_autosummary/denote.compare.html.md#denote.compare.AudioComparison)
* **Returns:**
  An [`AudioComparison`](_autosummary/denote.compare.html.md#denote.compare.AudioComparison).

Example:

```default
c = denote.compare_audio("render.wav", "original.wav")
c["chroma"], c["timbre"]
```

### denote.compare.timbre_metric(pair, `*`, n_mfcc=20)

Mean RMS difference of pooled-z-scored MFCCs `c1..` along the path; see the module.

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)


# _autosummary/denote.isolated.html.md

# denote.isolated

Backends that run in their own Python environment, through `ps.isolated`.

Some models cannot share an environment with denote (or with each other):
`demucs-mlx` pins its own MLX, `audio-separator` needs a recent torch. Their
backends declare an `isolated_env` in `BACKEND_CONFIG` (top-level requirements, a
lock file resolved from them, and the Python version) and keep the model code in a
**worker file**
(`denote/workers/<backend>_worker.py`): a plain module, importing nothing from
denote, that `ps.isolated.Worker` runs with the environment’s interpreter. Requests
and replies are JSON lines; audio crosses as `.npy` files in a temporary folder.

Where things live (`DENOTE_DATA_DIR` replaces the root):

```default
~/.local/share/denote/
    envs/<backend>/      the backend's environment (built by uv)
    models/<backend>/    weights a backend keeps itself (when its library has no
                         cache of its own outside a temporary folder)
```

Nothing is built implicitly: a missing environment raises [`EnvNotBuilt`](_autosummary/denote.isolated.html.md#denote.isolated.EnvNotBuilt), whose
message is the command that builds it (`python -m denote.isolated build <backend>`),
unless the caller passes `build_env=True`.

An environment is installed from its backend’s **lock** (`env.lock` next to its
config: every package pinned, with platform markers, as `uv pip compile --universal`
resolves the top-level requirements), so it is the same wherever and whenever it is
built, and changing the lock changes the spec’s digest (the next build starts afresh).
`python -m denote.isolated lock <backend>` re-resolves it.

A worker keeps its model in memory (several GB for these models) until it is closed
(`denote.services[<backend>].close()`) or the host process exits.

```pycon
>>> spec = env_spec({"name": "toy", "isolated_env": {"requirements": ["numpy==2.1.0"]}})
>>> spec.name, spec.requirements
('toy', ('numpy==2.1.0',))
>>> build_command("toy")
'python -m denote.isolated build toy'
```

### Module Attributes

| [`DATA_DIR_ENVVAR`](_autosummary/denote.isolated.html.md#denote.isolated.DATA_DIR_ENVVAR)   | Environment variable naming denote's data root.                  |
|--------------------------------------------------------------------|------------------------------------------------------------------|
| [`DFLT_DATA_DIR`](_autosummary/denote.isolated.html.md#denote.isolated.DFLT_DATA_DIR)     | The data root when `DENOTE_DATA_DIR` is not set.                 |
| [`DFLT_ENV_PYTHON`](_autosummary/denote.isolated.html.md#denote.isolated.DFLT_ENV_PYTHON)   | Python of an isolated environment when its config names none.    |
| [`WORKERS_DIR`](_autosummary/denote.isolated.html.md#denote.isolated.WORKERS_DIR)       | The folder holding the worker files.                             |
| [`MIX_FILE`](_autosummary/denote.isolated.html.md#denote.isolated.MIX_FILE)          | The file a worker reads its input from, in the request's folder. |

### Functions

| [`build_command`](_autosummary/denote.isolated.html.md#denote.isolated.build_command)(name)                        | The shell command that builds backend `name`'s environment.                                   |
|---------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| [`build_env`](_autosummary/denote.isolated.html.md#denote.isolated.build_env)(name, \*\*ensure_kwargs)         | Build backend `name`'s environment (no-op if built from this spec); its Python.               |
| [`compile_lock`](_autosummary/denote.isolated.html.md#denote.isolated.compile_lock)(name, \*[, run])              | Re-resolve backend `name`'s lock from its top-level requirements; the lock's path.            |
| [`data_dir`](_autosummary/denote.isolated.html.md#denote.isolated.data_dir)(\*parts)                          | `$DENOTE_DATA_DIR/<parts>` (default root `~/.local/share/denote`), not created.               |
| [`env_dir`](_autosummary/denote.isolated.html.md#denote.isolated.env_dir)(name)                              | The folder of backend `name`'s environment (it may not exist).                                |
| [`env_python`](_autosummary/denote.isolated.html.md#denote.isolated.env_python)(config, \*[, build])            | The interpreter of the backend's environment, building it only if `build`.                    |
| [`env_size_hint`](_autosummary/denote.isolated.html.md#denote.isolated.env_size_hint)(config)                      | The rough download size a config states for its environment.                                  |
| [`env_spec`](_autosummary/denote.isolated.html.md#denote.isolated.env_spec)(config)                           | The `ps.isolated.EnvSpec` of a backend config's `isolated_env`.                               |
| [`is_env_ready`](_autosummary/denote.isolated.html.md#denote.isolated.is_env_ready)(config)                       | True if the backend's environment exists and was built from its current spec.                 |
| [`lock_requirements`](_autosummary/denote.isolated.html.md#denote.isolated.lock_requirements)(text)                    | The requirement lines of a lock (`uv pip compile` output): `ps.isolated.lock_requirements()`. |
| [`make_worker`](_autosummary/denote.isolated.html.md#denote.isolated.make_worker)(config, \*[, init, build])     | A `ps.isolated.Worker` running the backend's worker file in its environment.                  |
| [`separate_in_worker`](_autosummary/denote.isolated.html.md#denote.isolated.separate_in_worker)(call, mix, \*\*request) | Run a worker's `separate` on `mix` (`(channels, frames)`), return `(stems, reply)`.           |
| [`worker_file`](_autosummary/denote.isolated.html.md#denote.isolated.worker_file)(name)                          | The worker file of backend `name`.                                                            |

### Classes

| [`IsolatedSeparator`](_autosummary/denote.isolated.html.md#denote.isolated.IsolatedSeparator)(config)   | Host side of a separation backend whose model runs in a worker (see module doc).   |
|------------------------------------------------------------------------------|------------------------------------------------------------------------------------|

### Exceptions

| [`EnvNotBuilt`](_autosummary/denote.isolated.html.md#denote.isolated.EnvNotBuilt)   | A backend's isolated environment is not built; the message says how to build it.   |
|----------------------------------------------------------------|------------------------------------------------------------------------------------|

### denote.isolated.DATA_DIR_ENVVAR *= 'DENOTE_DATA_DIR'*

Environment variable naming denote’s data root.

### denote.isolated.DFLT_DATA_DIR *= '~/.local/share/denote'*

The data root when `DENOTE_DATA_DIR` is not set.

### denote.isolated.DFLT_ENV_PYTHON *= '3.12'*

Python of an isolated environment when its config names none.

### *exception* denote.isolated.EnvNotBuilt

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

A backend’s isolated environment is not built; the message says how to build it.

### *class* denote.isolated.IsolatedSeparator(config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Host side of a separation backend whose model runs in a worker (see module doc).

Subclasses set [`MODEL_SR`](_autosummary/denote.isolated.html.md#denote.isolated.IsolatedSeparator.MODEL_SR) and may override [`worker_init()`](_autosummary/denote.isolated.html.md#denote.isolated.IsolatedSeparator.worker_init) (the
worker’s `load` arguments) and [`request()`](_autosummary/denote.isolated.html.md#denote.isolated.IsolatedSeparator.request) (one `separate` call’s). The
worker starts on the first call (the model loads once) and is reused; `close()`
stops it. Config needs `param_map` with `model`, `sources` and `build_env`.

#### CHANNELS *= 2*

Channels the model takes (mono is duplicated, extra channels dropped).

#### MODEL_SR *= 44100*

The rate the model runs at; the mix is resampled to it on the host.

#### check(opts)

Refuse bad options before any environment is touched (default: none).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### close()

Stop the worker (the next call starts a fresh one).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### request(opts)

The `separate` request’s options (besides `mix`, `out_dir`, `sr`).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### separate(audio, `*`, sr=None, \*\*kwargs)

Separate a mix into stems in the backend’s own environment.

* **Parameters:**
  * **audio** – File path or numpy array (mono, `(frames, channels)` or
    `(channels, frames)`); mono is duplicated to stereo.
  * **sr** – Sample rate (required if audio is an array).
  * **\*\*kwargs** – Normalized parameters (see the backend’s `param_map`);
    `build_env=True` builds a missing environment instead of raising.
* **Returns:**
  SeparationResult with `(2, frames)` float32 stems at the model’s rate.
* **Raises:**
  [**EnvNotBuilt**](_autosummary/denote.isolated.html.md#denote.isolated.EnvNotBuilt) – The environment is not built and `build_env` is false.

#### worker_init()

Keyword arguments of the worker’s `load`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### denote.isolated.MIX_FILE *= 'mix.npy'*

The file a worker reads its input from, in the request’s folder.

### denote.isolated.WORKERS_DIR *= PosixPath('/home/runner/work/denote/denote/denote/workers')*

The folder holding the worker files.

### denote.isolated.build_command(name)

The shell command that builds backend `name`’s environment.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.isolated.build_env(name, \*\*ensure_kwargs)

Build backend `name`’s environment (no-op if built from this spec); its Python.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### denote.isolated.compile_lock(name, `*`, run=None)

Re-resolve backend `name`’s lock from its top-level requirements; the lock’s path.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### denote.isolated.data_dir(\*parts)

`$DENOTE_DATA_DIR/<parts>` (default root `~/.local/share/denote`), not created.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### denote.isolated.env_dir(name)

The folder of backend `name`’s environment (it may not exist).

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### denote.isolated.env_python(config, `*`, build=False, \*\*ensure_kwargs)

The interpreter of the backend’s environment, building it only if `build`.

* **Raises:**
  [**EnvNotBuilt**](_autosummary/denote.isolated.html.md#denote.isolated.EnvNotBuilt) – The environment is missing or stale and `build` is false.
* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### denote.isolated.env_size_hint(config)

The rough download size a config states for its environment.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.isolated.env_spec(config)

The `ps.isolated.EnvSpec` of a backend config’s `isolated_env`.

Its requirements are the lock’s pinned lines when the config names a `lock`
(so the lock’s content is in the digest), else the top-level `requirements`.

### denote.isolated.is_env_ready(config)

True if the backend’s environment exists and was built from its current spec.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### denote.isolated.lock_requirements(text)

The requirement lines of a lock (`uv pip compile` output): `ps.isolated.lock_requirements()`.

```pycon
>>> lock_requirements("# header\nnumpy==2.1.0\n    # via x\ntorch==2.15.0 ; sys_platform == 'darwin'\n")
('numpy==2.1.0', "torch==2.15.0 ; sys_platform == 'darwin'")
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)

### denote.isolated.make_worker(config, `*`, init=None, build=False)

A `ps.isolated.Worker` running the backend’s worker file in its environment.

### denote.isolated.separate_in_worker(call, mix, \*\*request)

Run a worker’s `separate` on `mix` (`(channels, frames)`), return `(stems, reply)`.

The mix goes to the worker as `mix.npy` in a temporary folder; the worker writes
one `.npy` per stem there and replies `{"stems": {name: path}, ...}`. The
folder is removed before this returns.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### denote.isolated.worker_file(name)

The worker file of backend `name`.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)


# _autosummary/denote.keys.html.md

# denote.keys

Key estimation from pitch-class profiles (the Krumhansl-Schmuckler method).

Correlate a 12-bin pitch-class vector (the mean chroma of a recording, or a note
histogram of a score) with a major and a minor *key profile* rotated to each of the
12 tonics. The best of the 24 Pearson correlations names the key. This module is the
audio-free core; `denote.get_key` computes the chroma and calls it.

```pycon
>>> major = KEY_PROFILES["krumhansl"].major
>>> r = key_from_chroma(major)  # the C major profile itself
>>> r.key, round(r.confidence, 3)
('C major', 1.0)
>>> r.relative
'A minor'
>>> key_from_chroma(np.roll(major, 3)).key  # rotated up three semitones
'Eb major'
>>> parse_key("F# minor")
(6, 'minor')
```

Profiles (`KEY_PROFILES`), each a published table of how well each pitch class
fits a key, tonic first:

- `"krumhansl"`: Krumhansl and Kessler’s probe-tone ratings (Krumhansl & Kessler
  1982; Krumhansl, *Cognitive Foundations of Musical Pitch*, 1990, Table 2.1).
- `"temperley"`: Temperley’s profiles from the Kostka-Payne corpus (Temperley,
  *Music and Probability*, 2007), as listed by Humdrum `keycor`.

Both sets of numbers are as given at [https://extras.humdrum.org/man/keycor/](https://extras.humdrum.org/man/keycor/) (and in
music21’s `analysis.discrete`). Any other `(major, minor)` pair of 12 numbers
can be passed as `profile`.

Key names follow the fewest-accidentals convention (Eb major, C# minor, Gb major,
Eb minor), the one `chordsym` uses for chord spelling.

### Module Attributes

| [`FLAT_RTOL`](_autosummary/denote.keys.html.md#denote.keys.FLAT_RTOL)   | A vector whose spread is below this fraction of its largest value is flat.   |
|--------------------------------------------------------------|------------------------------------------------------------------------------|

### Functions

| [`key_from_chroma`](_autosummary/denote.keys.html.md#denote.keys.key_from_chroma)(chroma, \*[, profile, ...])   | The best of the 24 keys for a chroma vector or chromagram.                    |
|------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`key_name`](_autosummary/denote.keys.html.md#denote.keys.key_name)(tonic_pc, mode)                      | `"Eb major"`: the key on pitch class `tonic_pc` (C = 0) in `mode`.            |
| [`key_scores`](_autosummary/denote.keys.html.md#denote.keys.key_scores)(chroma, \*[, profile])             | `{key name: Pearson correlation}` for all 24 keys, best first.                |
| [`parse_key`](_autosummary/denote.keys.html.md#denote.keys.parse_key)(name)                               | `(tonic_pc, mode)` from a key name.                                           |
| [`pitch_class_vector`](_autosummary/denote.keys.html.md#denote.keys.pitch_class_vector)(chroma, \*[, weights])     | A `(12,)` vector: `chroma` itself, or its mean over frames if `(12, frames)`. |
| [`relative_key`](_autosummary/denote.keys.html.md#denote.keys.relative_key)(name)                            | The key sharing `name`'s key signature: C major <-> A minor.                  |
| [`resolve_profile`](_autosummary/denote.keys.html.md#denote.keys.resolve_profile)(profile)                      | A `KeyProfile` from a name in `KEY_PROFILES`, a `KeyProfile` or a pair.       |

### Classes

| [`KeyProfile`](_autosummary/denote.keys.html.md#denote.keys.KeyProfile)(major, minor[, source])   | A major and a minor key profile: 12 weights each, tonic first (C = index 0).   |
|---------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|

### denote.keys.FLAT_RTOL *= 1e-06*

A vector whose spread is below this fraction of its largest value is flat.

### *class* denote.keys.KeyProfile(major, minor, source='')

Bases: [`NamedTuple`](https://docs.python.org/3/library/typing.html#typing.NamedTuple)

A major and a minor key profile: 12 weights each, tonic first (C = index 0).

#### major *: [Tuple](https://docs.python.org/3/library/typing.html#typing.Tuple)[[float](https://docs.python.org/3/builtins/functions.html#float), ...]*

Alias for field number 0

#### minor *: [Tuple](https://docs.python.org/3/library/typing.html#typing.Tuple)[[float](https://docs.python.org/3/builtins/functions.html#float), ...]*

Alias for field number 1

#### source *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

Alias for field number 2

### denote.keys.key_from_chroma(chroma, `*`, profile='krumhansl', weights=None, backend='')

The best of the 24 keys for a chroma vector or chromagram.

* **Parameters:**
  * **chroma** – `(12,)` pitch-class weights (C first) or a `(12, frames)`
    chromagram, averaged over frames.
  * **profile** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`KeyProfile`](_autosummary/denote.keys.html.md#denote.keys.KeyProfile), [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`float`](https://docs.python.org/3/builtins/functions.html#float)], [`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A name in `KEY_PROFILES` (default `"krumhansl"`), a
    `KeyProfile`, or a `(major, minor)` pair of 12 weights each.
  * **weights** – Optional per-frame weights for the average (e.g. frame RMS).
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Recorded on the result.
* **Return type:**
  [`KeyResult`](_autosummary/denote.base.html.md#denote.base.KeyResult)
* **Returns:**
  KeyResult whose `confidence` is the winner’s correlation, `margin` the
  gap to the runner-up, `scores` every key’s correlation (best first), and
  `raw["chroma"]` the 12-bin vector correlated.

### denote.keys.key_name(tonic_pc, mode)

`"Eb major"`: the key on pitch class `tonic_pc` (C = 0) in `mode`.

```pycon
>>> key_name(3, "major"), key_name(1, "minor")
('Eb major', 'C# minor')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.keys.key_scores(chroma, `*`, profile='krumhansl')

`{key name: Pearson correlation}` for all 24 keys, best first.

Raises `ValueError` when the vector is flat to within `FLAT_RTOL` (silence,
or no pitched content), since a correlation with a constant is undefined.
Level gating (very quiet or very short audio) is the audio adapter’s job:
per-frame chroma normalization makes even faint noise look pitched here.

* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### denote.keys.parse_key(name)

`(tonic_pc, mode)` from a key name.

Accepted: `"Eb major"`, `"c# minor"`, `"A min"`, `"Am"`, `"Amin"`,
`"Amaj"` and a bare uppercase tonic (`"Bb"`, major). A bare *lowercase*
tonic (`"a"`) is rejected, because some conventions read it as minor; say
`"a minor"` or `"am"`.

```pycon
>>> parse_key("Eb major"), parse_key("Am"), parse_key("Bbmaj")
((3, 'major'), (9, 'minor'), (10, 'major'))
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### denote.keys.pitch_class_vector(chroma, `*`, weights=None)

A `(12,)` vector: `chroma` itself, or its mean over frames if `(12, frames)`.

`weights` (one non-negative number per frame) makes it a weighted mean, e.g.
by frame energy so quiet frames count less.

* **Return type:**
  `ndarray`

### denote.keys.relative_key(name)

The key sharing `name`’s key signature: C major <-> A minor.

```pycon
>>> relative_key("C major"), relative_key("F# minor")
('A minor', 'A major')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.keys.resolve_profile(profile)

A `KeyProfile` from a name in `KEY_PROFILES`, a `KeyProfile` or a pair.

* **Return type:**
  [`KeyProfile`](_autosummary/denote.keys.html.md#denote.keys.KeyProfile)


# _autosummary/denote.registry.html.md

# denote.registry

Backend discovery, registration, and lazy loading.

### Functions

| [`clear_registry`](_autosummary/denote.registry.html.md#denote.registry.clear_registry)()                          | Clear all registered backends.                                              |
|--------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`get_backend`](_autosummary/denote.registry.html.md#denote.registry.get_backend)(name)                         | Get a backend's config and lazily-loaded adapter.                           |
| [`get_config`](_autosummary/denote.registry.html.md#denote.registry.get_config)(name)                          | Get a backend's config without loading its adapter.                         |
| [`get_default_backend`](_autosummary/denote.registry.html.md#denote.registry.get_default_backend)(task)                 | Return the name of the backend that runs `task` when none is named.         |
| [`list_backends`](_autosummary/denote.registry.html.md#denote.registry.list_backends)([task])                     | List registered backends, optionally filtered by task.                      |
| [`register_backend`](_autosummary/denote.registry.html.md#denote.registry.register_backend)(name, config[, adapter]) | Register a backend (for third-party plugins).                               |
| [`tool_import`](_autosummary/denote.registry.html.md#denote.registry.tool_import)(name, \*[, pip_install])      | Around the import of backend `name`'s tool: a failure says what to install. |

### denote.registry.clear_registry()

Clear all registered backends. Useful for testing.

### denote.registry.get_backend(name)

Get a backend’s config and lazily-loaded adapter.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Returns:**
  Dict with ‘config’ and ‘adapter’ keys.

### denote.registry.get_config(name)

Get a backend’s config without loading its adapter.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### denote.registry.get_default_backend(task)

Return the name of the backend that runs `task` when none is named.

That is the backend whose `default_for` holds the task if it is installed, else the
first installed backend for the task, by name. When none is installed it is still the
declared default, so that running it says what to install.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.registry.list_backends(task=None)

List registered backends, optionally filtered by task.

* **Parameters:**
  **task** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – If set, only return backends that support this task
  (‘transcribe’, ‘pitch’, ‘chords’, ‘beats’, ‘separate’).
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]
* **Returns:**
  Sorted list of backend names.

### denote.registry.register_backend(name, config, adapter=None)

Register a backend (for third-party plugins).

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Unique backend identifier.
  * **config** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – BACKEND_CONFIG dict with at minimum ‘name’ and ‘tasks’. Its
    `commercial_use` must be one of `denote.base.COMMERCIAL_USE_VALUES`;
    a config without one is registered as `"unclear"` (the caller’s
    dict is not modified).
  * **adapter** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – Optional pre-instantiated adapter. If None, will be loaded
    lazily from the module path if available.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If `commercial_use` is not a known value.

### denote.registry.tool_import(name, `*`, pip_install=None)

Around the import of backend `name`’s tool: a failure says what to install.

That is `pip_install`, by default the config’s: requirements with spaces between them.

Adapters import their tool only when they run, so each does it inside this. The error
keeps its kind (`ModuleNotFoundError` when the module is not there) and its `name`.


# _autosummary/denote.services.html.md

# denote.services

### denote.services *= <ServiceCollection backends=['basic_pitch', 'beat_this', 'chroma_hmm', 'demucs_mlx', 'librosa_beats', 'librosa_key', 'librosa_pyin', 'pesto', 'roformer', 'swift_f0', 'torchaudio_hdemucs', 'torchcrepe']>*

Lazy mapping of backend names → ServiceHandle instances.

Supports both dict-style and attribute-style access:

```default
services['basic_pitch']
services.basic_pitch
```


# _autosummary/denote.translation.html.md

# denote.translation

Parameter translation between normalized and native backend interfaces.

### Functions

| [`make_kwargs_translator`](_autosummary/denote.translation.html.md#denote.translation.make_kwargs_translator)(param_map, \*[, ...])   | Create a function that translates normalized kwargs to native kwargs.   |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`validate_param`](_autosummary/denote.translation.html.md#denote.translation.validate_param)(name, value, config)            | Validate a single parameter against its config constraints.             |

### denote.translation.make_kwargs_translator(param_map, `*`, on_unsupported=None)

Create a function that translates normalized kwargs to native kwargs.

* **Parameters:**
  * **param_map** ([`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]) – 

    Mapping of normalized_name -> native config dict.
    Each config dict can have:
    - ’native_name’: str — the backend’s parameter name
    - ’coerce’: callable — normalized value -> native value
    - ’default’: Any — default value if not provided, given in the
      normalized unit (so it goes through ‘coerce’ too)
    - None — parameter is not supported by this backend
  * **on_unsupported** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – What to do with a parameter the backend cannot take:
    ‘raise’, ‘warn’ (and drop it) or ‘ignore’. By default a name that is not
    in `param_map` (a typo, or another backend’s option) raises, and a
    name `param_map` lists as unsupported (None) is warned about.
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)
* **Returns:**
  A function that translates kwargs dicts.

### denote.translation.validate_param(name, value, config)

Validate a single parameter against its config constraints.

Checks ‘min’, ‘max’, and ‘choices’ constraints.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)


# _autosummary/denote.util.html.md

# denote.util

Audio loading (any layout to `(channels, frames)`), and chunked overlap-add for models
that take bounded lengths (`chunked_apply`).

### Module Attributes

| [`DFLT_AUDIO_SR`](_autosummary/denote.util.html.md#denote.util.DFLT_AUDIO_SR)   | Sample rate audio is resampled to before chroma extraction.   |
|------------------------------------------------------------------|---------------------------------------------------------------|
| [`DFLT_CHROMA_HOP`](_autosummary/denote.util.html.md#denote.util.DFLT_CHROMA_HOP) | Hop between chroma frames, in samples (librosa's default).    |

### Functions

| [`audio_file`](_autosummary/denote.util.html.md#denote.util.audio_file)(audio, \*[, sr])                  | `audio` as a file path while the block runs.                                                                                                |
|-----------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| [`channels_first`](_autosummary/denote.util.html.md#denote.util.channels_first)(y)                            | A multichannel array as `(channels, frames)`, whichever way it came.                                                                        |
| [`chunk_bounds`](_autosummary/denote.util.html.md#denote.util.chunk_bounds)(n, \*, segment, overlap)        | `(start, end)` of the chunks that cover `n` frames, `segment` long and overlapping by at least `overlap`.                                   |
| [`chunked_apply`](_autosummary/denote.util.html.md#denote.util.chunked_apply)(fn, x, \*, segment, overlap)   | Apply `fn` to overlapping chunks of `x` along its last axis and overlap-add the results, so `fn` only ever sees `segment` frames at a time. |
| [`cqt_chroma`](_autosummary/denote.util.html.md#denote.util.cqt_chroma)(y, sr, \*[, hop_length])          | Constant-Q chroma `(12, frames)` of a mono signal, as librosa returns it.                                                                   |
| [`ensure_file_path`](_autosummary/denote.util.html.md#denote.util.ensure_file_path)(audio, \*[, sr])            | Ensure audio is available as a file path.                                                                                                   |
| [`load_audio`](_autosummary/denote.util.html.md#denote.util.load_audio)(audio, \*[, sr, mono, target_sr]) | Load audio from a file path or validate an existing array.                                                                                  |
| [`peak_normalize`](_autosummary/denote.util.html.md#denote.util.peak_normalize)(y, \*[, peak])                | `y` scaled so its largest absolute sample is `peak` (a new float32 array).                                                                  |

### denote.util.DFLT_AUDIO_SR *= 22050*

Sample rate audio is resampled to before chroma extraction. librosa’s CQT chroma
needs more than about 8.2 kHz (its top wavelets exceed Nyquist below that), so
every chroma path in denote (align, compare, get_key) loads at this rate.

### denote.util.DFLT_CHROMA_HOP *= 512*

Hop between chroma frames, in samples (librosa’s default).

### denote.util.audio_file(audio, `*`, sr=None)

`audio` as a file path while the block runs.

A path is given back as it is (and never deleted); an array is written to a temporary
WAV file, deleted at the end.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### denote.util.channels_first(y)

A multichannel array as `(channels, frames)`, whichever way it came.

librosa and torchaudio give `(channels, frames)`, soundfile
`(frames, channels)`. Leading size-1 axes (a batch of one) are dropped. An
axis of size 2 or less beside a longer one is the channels axis, so a
one-frame stereo clip stays stereo; otherwise the longer axis is time.

* **Return type:**
  `ndarray`

### denote.util.chunk_bounds(n, `*`, segment, overlap)

`(start, end)` of the chunks that cover `n` frames, `segment` long and
overlapping by at least `overlap`.

Every chunk is exactly `segment` long (one chunk of `n` when `n <= segment`):
the last one ends at `n`, so it may overlap its neighbour by more than
`overlap`.

```pycon
>>> chunk_bounds(10, segment=4, overlap=1)
[(0, 4), (3, 7), (6, 10)]
>>> chunk_bounds(9, segment=4, overlap=0)
[(0, 4), (4, 8), (5, 9)]
>>> chunk_bounds(3, segment=4, overlap=1)
[(0, 3)]
```

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### denote.util.chunked_apply(fn, x, `*`, segment, overlap)

Apply `fn` to overlapping chunks of `x` along its last axis and overlap-add
the results, so `fn` only ever sees `segment` frames at a time.

* **Parameters:**
  * **fn** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[`ndarray`], `ndarray`]) – Takes a `(..., m)` chunk of `x` and returns a `(..., m)` array (any
    leading shape, the same for every chunk; `m` frames, as given).
  * **x** (`ndarray`) – Array, typically `(channels, frames)`.
  * **segment** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Chunk length in frames. Every chunk has this length unless `x` is
    shorter (see `chunk_bounds`).
  * **overlap** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Minimum overlap between neighbouring chunks, in frames (0 allowed).
* **Returns:**
  where chunks overlap, a weighted average of their outputs,
  crossfaded linearly over the actual overlap. The output is divided by the
  summed weights, so it is an average even where ramps collide (an overlap
  above half the segment); the ramps alone sum to one wherever exactly two
  chunks overlap and do not collide.
* **Return type:**
  `ndarray`

Only the output, a `(frames,)` weight vector and one chunk’s temporaries are
held in memory; the division is done in place.

```pycon
>>> x = np.arange(10.0)[None]
>>> np.allclose(chunked_apply(lambda c: 2 * c, x, segment=4, overlap=1), 2 * x)
True
```

### denote.util.cqt_chroma(y, sr, `*`, hop_length=512)

Constant-Q chroma `(12, frames)` of a mono signal, as librosa returns it.

The one CQT chroma call denote makes, shared by `align` and `get_key`.
Load the audio at `DFLT_AUDIO_SR` first (`load_audio(..., target_sr=...)`):
below about 8.2 kHz librosa refuses the transform.

### denote.util.ensure_file_path(audio, `*`, sr=None)

Ensure audio is available as a file path.

If audio is already a path, return it as a string.
If it’s an array, write to a temporary WAV file and return the path; the file is the
caller’s to delete (`audio_file` does it).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.util.load_audio(audio, `*`, sr=None, mono=True, target_sr=None)

Load audio from a file path or validate an existing array.

* **Parameters:**
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), `ndarray`]) – File path (str/Path) or numpy array of audio samples.
  * **sr** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Sample rate. Required when audio is an array. Ignored for file paths
    (detected automatically).
  * **mono** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, convert to mono.
  * **target_sr** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – If set, resample to this rate.
* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]
* **Returns:**
  Tuple of (audio_array, sample_rate).
* **Raises:**
  * [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If audio is an array and sr is not provided.
  * [**FileNotFoundError**](https://docs.python.org/3/builtins/exceptions.html#FileNotFoundError) – If audio is a path that doesn’t exist.

### denote.util.peak_normalize(y, `*`, peak=1.0)

`y` scaled so its largest absolute sample is `peak` (a new float32 array).

For models whose voicing decisions depend on input level. All-zero audio is
returned unscaled (as a copy): there is nothing to normalise.

* **Return type:**
  `ndarray`


# _autosummary/denote.workers.html.md

# denote.workers

Worker files: model code that runs in a backend’s own environment (`denote.isolated`).

Each `<backend>_worker.py` is loaded standalone by `ps.isolated.Worker` with the
environment’s interpreter, so it imports nothing from denote: it defines
`load(**init) -> state` and operations `op(state, **request) -> dict`.

### Modules

| [`demucs_mlx_worker`](_autosummary/denote.workers.demucs_mlx_worker.html.md#module-denote.workers.demucs_mlx_worker)   | demucs-mlx worker: HTDemucs on Apple's MLX, run in the `demucs_mlx` environment.            |
|--------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| [`roformer_worker`](_autosummary/denote.workers.roformer_worker.html.md#module-denote.workers.roformer_worker)       | RoFormer worker: audio-separator's RoFormer checkpoints, run in the `roformer` environment. |


# _autosummary/denote.workers.demucs_mlx_worker.html.md

# denote.workers.demucs_mlx_worker

demucs-mlx worker: HTDemucs on Apple’s MLX, run in the `demucs_mlx` environment.

Loaded standalone by `ps.isolated.Worker` (it imports nothing from denote). The
mix arrives as a `(channels, frames)` float32 `.npy` file at the model’s rate
(44.1 kHz); each requested stem is written back as `<stem>.npy` in the request’s
folder, in the order requested (the model’s order by default).

Normalization is Demucs’s own (`demucs.separate`): the mix minus the mean of its
mono reference, divided by that reference’s std, and undone on the way out; the
mean comes back as `mean / n_sources` per stem, so the stems add up to the mix.
Weights download on first use into demucs-mlx’s cache (`~/.cache/demucs-mlx`, or
`$DEMUCS_MLX_CACHE_DIR`), verified against digests shipped with the package.

### Module Attributes

| [`NORM_EPS`](_autosummary/denote.workers.demucs_mlx_worker.html.md#denote.workers.demucs_mlx_worker.NORM_EPS)          | Added to the reference's std, so a silent mix does not divide by zero.              |
|--------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`SINGLE_STEM_MODEL`](_autosummary/denote.workers.demucs_mlx_worker.html.md#denote.workers.demucs_mlx_worker.SINGLE_STEM_MODEL) | The model that has one specialist sub-model per stem (single-stem runs are faster). |
| [`SAMPLE_RATE`](_autosummary/denote.workers.demucs_mlx_worker.html.md#denote.workers.demucs_mlx_worker.SAMPLE_RATE)       | The rate every demucs model runs at.                                                |

### Functions

| [`load`](_autosummary/denote.workers.demucs_mlx_worker.html.md#denote.workers.demucs_mlx_worker.load)(\*\*_)                                  | The worker's state: the separator in use, built on first request.             |
|-----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`separate`](_autosummary/denote.workers.demucs_mlx_worker.html.md#denote.workers.demucs_mlx_worker.separate)(state, \*, mix, out_dir, sr[, ...]) | Separate the mix in `mix` (a `.npy` path); write `<stem>.npy` into `out_dir`. |

### denote.workers.demucs_mlx_worker.NORM_EPS *= 1e-08*

Added to the reference’s std, so a silent mix does not divide by zero.

### denote.workers.demucs_mlx_worker.SAMPLE_RATE *= 44100*

The rate every demucs model runs at.

### denote.workers.demucs_mlx_worker.SINGLE_STEM_MODEL *= 'htdemucs_ft'*

The model that has one specialist sub-model per stem (single-stem runs are faster).

### denote.workers.demucs_mlx_worker.load(\*\*\_)

The worker’s state: the separator in use, built on first request.

demucs-mlx downloads weights with urllib, which verifies TLS against the
interpreter’s OpenSSL defaults; an interpreter built without a CA bundle (some
system and MacPorts Pythons) fails there. certifi’s bundle is used unless
`SSL_CERT_FILE` already names one.

### denote.workers.demucs_mlx_worker.separate(state, `*`, mix, out_dir, sr, model='htdemucs', sources=None, shifts=1, overlap=0.25, segment=None, seed=None)

Separate the mix in `mix` (a `.npy` path); write `<stem>.npy` into `out_dir`.

* **Returns:**
  {name: path}, “sr”: rate, “sources”: the model’s stems,
  “model”: model}\`\`; only `sources` (default: all) are written, in that order.
* **Return type:**
  ```
  ``
  ```

  {“stems”


# _autosummary/denote.workers.roformer_worker.html.md

# denote.workers.roformer_worker

RoFormer worker: audio-separator’s RoFormer checkpoints, run in the `roformer` environment.

Loaded standalone by `ps.isolated.Worker` (it imports nothing from denote). The
mix arrives as a `(channels, frames)` float32 `.npy` file at 44.1 kHz; it is
written, next to it, as a 32-bit float WAV (audio-separator reads files), separated,
and each stem read back and written as `<stem>.npy` (lower-case stem name) in the
request’s folder. Output WAVs are float too (audio-separator keeps the input’s
subtype), so no level is lost to 16-bit quantization; audio-separator scales a stem
down only if its peak exceeds `normalization_threshold` (1.0 here, its maximum).

Stems come back target first (the checkpoint’s primary stem, e.g. `vocals`), then
the rest in the order audio-separator wrote them (it writes the secondary stem first).
audio-separator writes its outputs into one folder fixed when it is built: a
temporary folder of this worker, emptied after each request and removed at exit.

### Module Attributes

| [`STEM_IN_FILENAME`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.STEM_IN_FILENAME)        | audio-separator names outputs `<input>_(<Stem>)_<model>.<ext>`.                   |
|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`MIX_WAV`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.MIX_WAV)                 | The input's file name in the request's folder (its stem prefixes outputs).        |
| [`SAMPLE_RATE`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.SAMPLE_RATE)             | The rate audio-separator resamples to and writes at.                              |
| [`NORMALIZATION_THRESHOLD`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.NORMALIZATION_THRESHOLD) | Peak above which audio-separator scales a stem down (1.0 is its largest allowed). |

### Functions

| [`load`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.load)(\*, model_file_dir[, log_level])        | The worker's state: audio-separator's settings and its output folder.         |
|-----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`separate`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.separate)(state, \*, mix, out_dir, sr, model) | Separate the mix in `mix` (a `.npy` path); write `<stem>.npy` into `out_dir`. |
| [`stem_name`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.stem_name)(path)                              | The lower-cased stem name in an audio-separator output file name.             |
| [`target_first`](_autosummary/denote.workers.roformer_worker.html.md#denote.workers.roformer_worker.target_first)(names, primary)                 | `names` with `primary` (case-insensitive) moved to the front, if present.     |

### denote.workers.roformer_worker.MIX_WAV *= 'mix.wav'*

The input’s file name in the request’s folder (its stem prefixes outputs).

### denote.workers.roformer_worker.NORMALIZATION_THRESHOLD *= 1.0*

Peak above which audio-separator scales a stem down (1.0 is its largest allowed).

### denote.workers.roformer_worker.SAMPLE_RATE *= 44100*

The rate audio-separator resamples to and writes at.

### denote.workers.roformer_worker.STEM_IN_FILENAME *= re.compile('_\\\\(([^)]+)\\\\)_')*

audio-separator names outputs `<input>_(<Stem>)_<model>.<ext>`.

### denote.workers.roformer_worker.load(`*`, model_file_dir, log_level='WARNING')

The worker’s state: audio-separator’s settings and its output folder.

### denote.workers.roformer_worker.separate(state, `*`, mix, out_dir, sr, model, sources=None)

Separate the mix in `mix` (a `.npy` path); write `<stem>.npy` into `out_dir`.

* **Returns:**
  {name: path}, “sr”: rate, “sources”: the checkpoint’s stems,
  “model”: model}\`\`; only `sources` (default: all, target first) are kept,
  in that order.
* **Return type:**
  ```
  ``
  ```

  {“stems”

### denote.workers.roformer_worker.stem_name(path)

The lower-cased stem name in an audio-separator output file name.

### denote.workers.roformer_worker.target_first(names, primary)

`names` with `primary` (case-insensitive) moved to the front, if present.

```pycon
>>> target_first(["other", "vocals"], "Vocals")
['vocals', 'other']
```


# ai-agents.html.md

# For AI agents

`denote` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `opsward`

Run opsward to assess and improve this project’s AI agent setup. Use when the user says ‘opsward’, ‘check my setup’, ‘improve my AI config’, or wants a full audit and remediation.

Source: [`.claude/skills/opsward`](https://github.com/thorwhalen/denote/tree/HEAD/.claude/skills/opsward).

### `opsward-diagnose`

Diagnose the health of this project’s AI agent setup. Use when the user asks to check, audit, or score the project’s CLAUDE.md, skills, docs, or agent configuration.

Source: [`.claude/skills/opsward-diagnose`](https://github.com/thorwhalen/denote/tree/HEAD/.claude/skills/opsward-diagnose).

### `opsward-generate`

Generate missing AI setup artifacts for this project. Use when the user asks to scaffold, create, or bootstrap CLAUDE.md, docs, skills, or agent configuration.

Source: [`.claude/skills/opsward-generate`](https://github.com/thorwhalen/denote/tree/HEAD/.claude/skills/opsward-generate).

### `opsward-maintain`

Check documentation and AI setup for staleness, drift, or inconsistency. Use when the user asks to maintain, refresh, or update project docs and AI configuration.

Source: [`.claude/skills/opsward-maintain`](https://github.com/thorwhalen/denote/tree/HEAD/.claude/skills/opsward-maintain).

## Subagents

Subagents are Markdown files with a frontmatter (`name`, `description`, `tools`) and a system prompt as the body. Copy one into your project’s `.claude/agents/` (or your agent host’s equivalent) to delegate the task it describes.

### `setup-auditor`

Read-only diagnostic agent that audits the project’s AI setup (CLAUDE.md, skills, docs, rules). Use when you want to check the health of the project’s agent configuration without making changes.

Source: [`.claude/agents/setup-auditor.md`](https://github.com/thorwhalen/denote/tree/HEAD/.claude/agents/setup-auditor.md).

## Instruction files

Files agents read before working in this repository.

- [`CLAUDE.md`](https://github.com/thorwhalen/denote/tree/HEAD/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/denote/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`denote.md`](https://thorwhalen.github.io/denote/denote.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/denote/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 20:19 UTC** from commit 2c4aced on branch main, for **denote 0.0.21** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.21) is behind the latest release on PyPI (0.0.22): `pip install denote` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 2c4aced8fefbf9f9977268d9f926fe890447e7ad |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/denote     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/denote                                                             |
| Run          | 52605234012                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 2c4aced8fefbf9f9977268d9f926fe890447e7ad (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #8c3f00                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.22, newer than the documented version (0.0.21).

## Reproduce

```bash
git clone https://github.com/thorwhalen/denote && cd denote
git checkout 2c4aced8fefbf9f9977268d9f926fe890447e7ad
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


