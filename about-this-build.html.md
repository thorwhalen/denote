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
