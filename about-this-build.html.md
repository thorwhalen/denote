# About this build

This documentation was built on **2026-12-29 20:16 UTC** from commit 0ac0b8f on branch main, for **denote 0.0.21** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 0ac0b8f768accae3b4aeb995c92d398a50028c8c |
| Branch              | main                                     |
| Tags at this commit | 0.0.21                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/denote     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/denote                                                             |
| Run          | 52604533346                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 1921cfea37fcb16dccd58909d4b0749188cfb39b (in the history of the built commit) |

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

Latest release: 0.0.21, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/denote && cd denote
git checkout 0ac0b8f768accae3b4aeb995c92d398a50028c8c
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
