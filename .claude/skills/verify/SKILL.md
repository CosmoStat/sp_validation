---
name: verify
description: >
  Verify changes in `CosmoStat/sp_validation` before committing or opening a PR:
  fast local lint and ASTRA validation, plus container-based pytest and
  decision-record checks.
---

# Verify `sp_validation`

## Fast local checks (no container required)

Run from the repository root before every commit:

```bash
# 1. Lint
ruff check

# 2. ASTRA 0.1 schema and evidence validation across all paper specs
uvx --prerelease allow astra-tools@0.3.0rc5 validate --verify-evidence
```

## Container tests (required for Python, config, or ASTRA `@sc` changes)

Tests live in `src/sp_validation/tests/` and import the scientific stack, so run them inside the `sp_validation` container (`spv-container`):

```bash
# Fast unit and decision-record suite
spv-container exec pytest -m "not slow"

# Decision-record and @sc contract checks specifically
spv-container exec pytest \
  src/sp_validation/tests/test_catalogue_match.py \
  src/sp_validation/tests/test_nz_record.py \
  src/sp_validation/tests/test_sample_record.py

# Targeted test during iteration
spv-container exec pytest src/sp_validation/tests/test_<module>.py::test_<name>
```

## Reporting

- State the exact commands run and pass/fail counts in the commit message or PR description (or `"not verified"` if skipped).
- Attach plots in the PR body (hosted in a public gist) for any change that moves a scientific quantity.
- Remember the CI lint-autofix caveat in `AGENTS.md`: pull before pushing again if the lint workflow pushed a ruff fix commit.
