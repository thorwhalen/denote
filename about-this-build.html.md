# About this build

This documentation was built on **2026-12-27 05:29 UTC** from commit cfa6bd3 on branch main, for **denote 0.0.19** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.19) is behind the latest release on PyPI (0.0.20): `pip install denote` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | cfa6bd3bf3fdd6b51ed1162be9d1d40496eeb1fb |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/denote     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/denote                                                             |
| Run          | 52062729255                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | cfa6bd3bf3fdd6b51ed1162be9d1d40496eeb1fb (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.0.20, newer than the documented version (0.0.19).

## Reproduce

```bash
git clone https://github.com/thorwhalen/denote && cd denote
git checkout cfa6bd3bf3fdd6b51ed1162be9d1d40496eeb1fb
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
