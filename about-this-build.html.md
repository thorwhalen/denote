# About this build

This documentation was built on **2026-12-29 20:22 UTC** from commit 9ae8904 on branch main, for **denote 0.0.22** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.22) is behind the latest release on PyPI (0.0.23): `pip install denote` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 9ae890490a93abddf7166687c88d8a5d5bb685f4 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/denote     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/denote                                                             |
| Run          | 52605847905                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 9ae890490a93abddf7166687c88d8a5d5bb685f4 (in the history of the built commit) |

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

Latest release: 0.0.23, newer than the documented version (0.0.22).

## Reproduce

```bash
git clone https://github.com/thorwhalen/denote && cd denote
git checkout 9ae890490a93abddf7166687c88d8a5d5bb685f4
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
