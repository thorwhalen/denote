# About this build

This documentation was built on **2026-12-22 04:38 UTC** from commit 74b0b9d on branch main, for **denote 0.0.16** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.16) is behind the latest release on PyPI (0.0.17): `pip install denote` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 74b0b9d456feef17f6d586ba1c23e6ede00fceba |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/denote     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/denote                                                             |
| Run          | 50973450146                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 74b0b9d456feef17f6d586ba1c23e6ede00fceba (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.0.17, newer than the documented version (0.0.16).

## Reproduce

```bash
git clone https://github.com/thorwhalen/denote && cd denote
git checkout 74b0b9d456feef17f6d586ba1c23e6ede00fceba
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
