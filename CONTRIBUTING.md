# Contributing

Thanks for helping. Bug reports with a before image (or a description of the backdrop, lighting and settings)
are the most useful thing you can send.

## Setup

```bash
uv sync --extra test
uv run pytest -q
```

The tests use stored subject masks, so they run without the 973 MB segmentation model. Tests marked `model`
run only once `clean-backdrop prepare` has downloaded it.

## Rules for changes

- **Output must not change by accident.** `tests/test_regression.py` compares every setting against the reference
  implementation in `tests/legacy_reference.py`, bit for bit. A change that is meant to alter output updates the
  reference in the same pull request and says why, with before/after images.
- Never commit photos of real people unless you shot them and have their permission to publish. Test images are
  synthetic (`tests/make_fixtures.py`) or public domain.
- The CLI follows the [tool contract](https://github.com/isaacrowntree/siftshot/blob/main/docs/tools/contract.md);
  `tests/test_contract.py` checks it.

## Licence

By contributing you agree your work is released under the MIT licence in `LICENSE`.
