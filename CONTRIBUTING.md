# Contributing to FabricEval Pro

Thank you for considering a contribution to FabricEval Pro.  This document
explains how to set up a development environment, what our coding standards
are, how to add new scorers, and how to get a pull request merged.

---

## Table of Contents

1. [Dev Environment Setup](#dev-environment-setup)
   - [Dev Container (recommended)](#dev-container-recommended)
   - [Local Setup](#local-setup)
2. [Branch Strategy](#branch-strategy)
3. [How to Add a New Scorer](#how-to-add-a-new-scorer)
4. [Testing Guide](#testing-guide)
5. [Code Style Guide](#code-style-guide)
6. [Pull Request Checklist](#pull-request-checklist)
7. [Release Process](#release-process)

---

## Dev Environment Setup

### Dev Container (recommended)

The easiest way to get a fully configured environment is via the included
VS Code Dev Container.  It pre-installs Java 17 (needed for PySpark), all
Python dependencies, and configures Black and Ruff as formatters.

**Prerequisites:** Docker Desktop, VS Code, and the
[Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers).

```bash
# 1. Clone the repository
git clone https://github.com/your-org/fabriceval-pro.git
cd fabriceval-pro

# 2. Open in VS Code — it will prompt to "Reopen in Container"
code .

# 3. After the container builds, credentials are loaded from .env automatically
#    (postCreateCommand in devcontainer.json copies .env.example → .env)
```

The container forwards ports 8888 (Jupyter) and 4040 (Spark UI).

### Local Setup

```bash
# 1. Python 3.10+ is required
python --version

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.\.venv\Scripts\Activate.ps1       # Windows PowerShell

# 3. Install in editable mode with all dev dependencies
pip install -e ".[dev]"

# 4. Copy and fill in the .env file
cp .env.example .env
# Edit .env with your Azure OpenAI and Fabric workspace credentials

# 5. Bootstrap the Lakehouse tables
python scripts/setup_lakehouse.py

# 6. (Optional) Insert sample data for testing
python scripts/generate_test_data.py

# 7. Run the unit test suite to confirm the setup
pytest tests/unit/ -v
```

---

## Branch Strategy

We use a simple trunk-based development model:

| Branch prefix | Purpose | Example |
|---|---|---|
| `main` | Always releasable, protected | — |
| `feature/` | New features | `feature/add-bleu-scorer` |
| `fix/` | Bug fixes | `fix/numeric-zero-division` |
| `hotfix/` | Urgent production patches (branched from a release tag) | `hotfix/v1.0.1-null-config` |
| `chore/` | Dependency bumps, CI config, docs | `chore/bump-openai-1.52` |
| `release/` | Release preparation | `release/v1.1.0` |

Rules:

- **Never commit directly to `main`.**  All changes arrive via pull request.
- Branch names use lowercase kebab-case after the prefix.
- Keep branches short-lived — open a PR as soon as possible.
- Rebase (do not merge) feature branches onto `main` before opening a PR.

---

## How to Add a New Scorer

Follow these five steps to add a scorer named `MyCustomScorer` as an example.

### Step 1 — Create the scorer file

Create `fabriceval/scorers/my_custom.py`:

```python
"""MyCustomScorer — one-line description of what it measures."""

from __future__ import annotations

from fabriceval.scorers.base import BaseScorer, ScorerResult
from fabriceval.utils.normalizer import TextNormalizer


class MyCustomScorer(BaseScorer):
    """Short docstring explaining the scoring approach."""

    NAME: str = "my_custom"

    def __init__(self, normalizer: TextNormalizer, **kwargs: object) -> None:
        self._normalizer = normalizer
        # Store any custom hyper-parameters from kwargs

    def score(self, predicted: str, expected: str, **kwargs: object) -> ScorerResult:
        """Compute and return a ScorerResult.

        Args:
            predicted: The agent's answer.
            expected:  The ground-truth answer.
            **kwargs:  Optional context (e.g. question text).

        Returns:
            ScorerResult with score in [0, 1] and is_correct flag.
        """
        # --- Implement your logic here ---
        score_value = 0.0
        is_correct = score_value >= 1.0

        return ScorerResult(
            scorer_name=self.NAME,
            score=score_value,
            is_correct=is_correct,
            metadata={
                "normalized_predicted": self._normalizer.normalize(predicted),
                "normalized_expected": self._normalizer.normalize(expected),
            },
        )
```

**Requirements:**

- Inherit from `fabriceval.scorers.base.BaseScorer`.
- Set a unique class-level `NAME` string (snake_case).
- `score()` must always return a `ScorerResult`; never raise.
- Type-annotate all parameters and the return value.
- Write a module-level docstring and a class-level docstring.

### Step 2 — Implement the `BaseScorer` interface

`BaseScorer` requires only one method:

```python
from abc import ABC, abstractmethod

class BaseScorer(ABC):
    @abstractmethod
    def score(self, predicted: str, expected: str, **kwargs: object) -> ScorerResult:
        ...
```

Your scorer must call `super().__init__()` if `BaseScorer` gains `__init__`
in a future version — doing so now is safe and recommended.

### Step 3 — Register the scorer in `EnsembleScorer`

Open `fabriceval/scorers/ensemble.py` and:

1. Import your new class.
2. Add a constructor parameter `my_custom_scorer: MyCustomScorer`.
3. Add a weight entry to the `weights` dict (weights must still sum to 1.0 —
   adjust the others proportionally).
4. Call `self._my_custom_scorer.score(...)` in `_compute_individual_scores()`.
5. Include the result in the weighted sum.

```python
# fabriceval/scorers/ensemble.py  (excerpt)

from fabriceval.scorers.my_custom import MyCustomScorer

class EnsembleScorer:
    def __init__(
        self,
        ...
        my_custom_scorer: MyCustomScorer,
    ) -> None:
        ...
        self._my_custom = my_custom_scorer
        self.weights = {
            "sql_match":         0.30,   # reduced from 0.35 to make room
            "exact_match":       0.20,
            "numeric_tolerance": 0.15,   # reduced from 0.20
            "semantic":          0.15,
            "llm_judge":         0.10,
            "my_custom":         0.10,   # new weight
        }
```

### Step 4 — Add unit tests

Create `tests/unit/test_my_custom_scorer.py` following the pattern in
`tests/unit/test_exact_scorer.py`:

- Instantiate a real `MyCustomScorer` (no mocks in unit tests).
- Cover at least: match case, no-match case, edge cases (empty strings,
  numbers, special characters).
- Assert `result.scorer_name == "my_custom"`.
- Assert `result.metadata` contains the expected keys.

**Minimum test count:** 6 test cases.

### Step 5 — Update the ensemble mock in `test_ensemble.py`

Add your scorer's mock result to `mock_scorers` in
`tests/unit/test_ensemble.py` and update `test_ensemble_weights_sum` if
the number of scorers changed.

---

## Testing Guide

### Unit Tests

Unit tests live in `tests/unit/` and use only in-process logic — no network,
no Spark, no Delta tables.

```bash
# Run all unit tests
pytest tests/unit/ -v

# Run with coverage report
pytest tests/unit/ --cov=fabriceval --cov-report=term-missing

# Run a single file
pytest tests/unit/test_exact_scorer.py -v
```

### Integration Tests

Integration tests live in `tests/integration/` and require a live Fabric
workspace.  They are skipped by default.

```bash
# Run integration tests (requires .env configured and live Fabric access)
pytest tests/integration/ --run-integration -v
```

Each integration test has a docstring explaining exactly which Fabric resources
are needed.

### Coverage Requirements

- **Overall coverage must be >= 80%** before a PR can be merged.
- New scorers must have >= 90% coverage on their own module.
- Coverage is enforced in CI:

```bash
pytest --cov=fabriceval --cov-fail-under=80
```

### Test Markers

| Marker | Description |
|---|---|
| `@pytest.mark.integration` | Requires live Fabric; skipped unless `--run-integration` |
| `@pytest.mark.slow` | Takes > 10 s; not excluded by default but useful for CI filtering |

---

## Code Style Guide

### Formatting

We use **Black** (line length 100) for formatting and **Ruff** for linting.

```bash
# Format all Python files
black .

# Lint (check only)
ruff check .

# Lint with auto-fix
ruff check --fix .
```

Both tools are configured in `pyproject.toml`.  CI will fail if either check
fails.  Configure your editor to format on save (the Dev Container does this
automatically).

### Type Hints

**Type hints are required on all function signatures.**  Exceptions:

- `**kwargs` in scorer constructors may use `object` as the value type.
- Test helper functions may omit return type if the return is always `None`.

Run `mypy fabriceval/` to check types locally.

### Docstrings

**Every public module, class, and method must have a docstring.**

- Module docstring: one-line summary + usage example if non-trivial.
- Class docstring: what the class does and when to use it.
- Method docstring: what it does, its parameters, and what it returns.
  Use Google-style docstrings:

```python
def score(self, predicted: str, expected: str) -> ScorerResult:
    """Compute exact-match score after text normalization.

    Args:
        predicted: The agent's raw text response.
        expected:  The canonical ground-truth answer.

    Returns:
        ScorerResult with score 1.0 for a match, 0.0 otherwise.
    """
```

### Imports

- Use `from __future__ import annotations` at the top of every file.
- Absolute imports only — no relative `from . import` style.
- Ruff's `I` rule set enforces import ordering (isort-compatible).

### Error Handling

- Scorers must never raise exceptions from `score()`.  Catch all exceptions
  internally and return a `ScorerResult` with `score=0.0` and
  `metadata={"error": str(exc)}`.
- Connectors may raise `FabricConnectionError` (a project-defined exception)
  for unrecoverable connection failures.
- Log warnings with `logging.getLogger(__name__)` — do not use `print()` in
  library code.

---

## Pull Request Checklist

Before opening a PR, confirm all items below:

- [ ] **Tests pass** locally: `pytest tests/unit/ -v`
- [ ] **Coverage >= 80%**: `pytest --cov=fabriceval --cov-fail-under=80`
- [ ] **Black formatting applied**: `black .` produces no diff
- [ ] **Ruff lint passes**: `ruff check .` reports no errors
- [ ] **mypy passes**: `mypy fabriceval/` reports no errors
- [ ] **New public APIs have docstrings and type hints**
- [ ] **New scorer registered in `EnsembleScorer` with updated weights (sum = 1.0)**
- [ ] **`CHANGELOG.md` entry added** (if applicable)
- [ ] **PR title is descriptive** (e.g. "Add BleuScorer for multi-word answer evaluation")
- [ ] **PR description explains the motivation** and links to any related issue

---

## Release Process

Releases follow [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`).

1. **Create a release branch** from `main`:
   ```bash
   git checkout -b release/vX.Y.Z main
   ```

2. **Bump the version** in `pyproject.toml`:
   ```toml
   version = "X.Y.Z"
   ```

3. **Update `CHANGELOG.md`** with the release date and summary.

4. **Open a PR** from `release/vX.Y.Z` → `main`.
   - CI must be fully green.
   - At least one maintainer review is required.

5. **Merge the PR** (squash merge is acceptable for small releases;
   merge commit preferred for significant ones).

6. **Tag the release** on `main`:
   ```bash
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```

7. **Publish to PyPI** (maintainers only):
   ```bash
   python -m build
   twine upload dist/*
   ```

8. **Create a GitHub Release** from the tag with the CHANGELOG entry as the
   release notes.

Hotfixes branch from the relevant release tag, not from `main`, and are tagged
as a patch version bump (e.g. `v1.0.1`).
