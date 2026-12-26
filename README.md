# commit-chef

Automated Python agent that checks **one function per run** using OpenAI-compatible Structured Outputs (OpenAI or Google Gemini), verifies with `pytest-cov`, `ruff`, and `pytest`, and opens at most **one PR per run**.

## How It Works

```text
Preflight (fetch optimizer-state, reconcile merged/closed test PRs)
  -> scanner.py     : pick 1 unprocessed function
  -> validator.py   : baseline ruff + pytest-cov (exit code 5 = OK, secrets stripped)
  -> If UNTESTED    : test_writer.py writes tests/test_<mod>_<fn>.py -> 3x pass + cov -> test PR
  -> If TESTED      : llm.py -> patcher.py -> validate -> perf PR (or docs comment fallback)
  -> Publish step   : push branch, open PR, save hash on `optimizer-state`
```

## Modules

| File | Role |
| --- | --- |
| `optimizer/state.py` | Hash tracking & PR lifecycle (`test_pr_open` → `test_merged` / `test_pr_closed`, `test_failed`, `optimized`, `documented`, `no_change`, `failed`) on `optimizer-state` |
| `optimizer/scanner.py` | `optimizer.yaml` loader, protected-path guard, AST picker & `body_lines` |
| `optimizer/patcher.py` | Exact-span patcher keeping decorators, indent, CRLF/LF, and signature |
| `optimizer/validator.py` | Syntax, `ruff`, `pytest`, and `pytest-cov` runner with allowlist env sanitization |
| `optimizer/test_writer.py` | Writes unique offline unit tests for untested functions (3x pass + coverage proof) |
| `optimizer/llm.py` | OpenAI/Gemini Structured Outputs client + offline `FakeLLMClient` |
| `optimizer/main.py` | CLI orchestrator (`--dry-run`, `--result-file`, `--state-file`, `--pr-statuses-file`) |

## Local Setup (Windows PowerShell)

Requires **Python 3.11+** and **Git**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest
```

**Dry-run (offline, no API key, no push):**
```powershell
python -m optimizer.main --dry-run
```

**Real run (Gemini or OpenAI):**
```powershell
# Gemini (https://aistudio.google.com/apikey)
$env:OPENAI_API_KEY = "your-gemini-key"
$env:OPENAI_MODEL = "gemini-2.5-flash"
$env:OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# OpenAI: leave OPENAI_BASE_URL unset and set OPENAI_MODEL = "gpt-4o-mini"

python -m optimizer.main --result-file .commit-chef-result.json --state-file .commit-chef-state.json
```

## Connect Any Repo (No Existing Tests Required)

`commit-chef` runs as a **reusable workflow (`workflow_call`)**. Target repos do **not** need `optimizer/` copied in and do **not** need pre-existing tests — `commit-chef` writes missing tests first, then optimizes those functions after the test PR is merged.

Add just **2 files** to the target repo:

**1. `<repo>/optimizer.yaml`**
```yaml
target_dirs:
  - src          # your Python source folder(s)
test_dirs:
  - tests        # where existing/generated tests live
exclude_globs:
  - "**/__init__.py"
  - "**/migrations/**"
min_lines: 4
max_attempts: 3
max_functions_per_run: 5
enable_comment_fallback: true
base_branch: main
state_branch: optimizer-state
pr_label: commit-chef
```

**2. `<repo>/.github/workflows/commit-chef.yml`**
```yaml
name: commit-chef

on:
  schedule:
    - cron: "47 22 * * *" # 4:17 AM IST daily (off-peak)
  workflow_dispatch:
    inputs:
      dry_run:
        type: boolean
        default: false

permissions:
  contents: write
  pull-requests: write

jobs:
  optimize:
    uses: dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main
    with:
      dry_run: ${{ inputs.dry_run || false }}
      base_branch: main      # change if using master
      python_version: "3.12" # match repo Python version (3.11+)
      skip_if_pr_open: false # true = max 1 open PR at a time
      # install_command: "python -m pip install -r backend/requirements.txt"
    secrets:
      OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      OPENAI_MODEL: ${{ secrets.OPENAI_MODEL }}
      OPENAI_BASE_URL: ${{ secrets.OPENAI_BASE_URL }}
      # COMMIT_CHEF_TOKEN: ${{ secrets.COMMIT_CHEF_TOKEN }} # only if commit-chef is private
```

## One-Time GitHub Settings (Each Target Repo)

1. **Secrets** (*Settings → Secrets and variables → Actions*): add `OPENAI_API_KEY`, `OPENAI_MODEL`, and (for Gemini) `OPENAI_BASE_URL`.
2. **Permissions** (*Settings → Actions → General → Workflow permissions*): select **Read and write permissions** and check **Allow GitHub Actions to create and approve pull requests**.
3. Run **Actions → commit-chef → Run workflow** with `dry_run: true` first.
4. *(Optional)* Protect `main` (require PR review). Leave `optimizer-state` unprotected.

## Target Repo Checklist & Safety Rules

- Python **3.11+**, `.gitignore` excludes `.env`, `.env.*`, `.venv/`, caches.
- `ruff check .` must pass at baseline.
- `pytest` from repo root must pass (or return exit code `5` if no tests exist yet).
- Tests run in a secret-free allowlist environment (`OPENAI_*`, `GITHUB_TOKEN`, `GH_TOKEN` stripped).
- Never edits `tests/` (only creates new `test_<module>_<function>.py`), `optimizer/`, `.github/`, configs, or `.env*`.
- Never commits directly to `main`.

## AI Prompt: Check & Configure Any Repo

Paste this into an AI coding assistant inside any target Python repo:

```text
Check if this repo is ready for the reusable GitHub Actions workflow `commit-chef` (`dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main`). Do NOT copy `optimizer/`, commit, or push.

Verify:
1. Default branch, clean `.gitignore` (`.env`, `.env.*`, `.venv/`, `.ruff_cache/`, `.pytest_cache/`), no tracked secrets.
2. Python 3.11+ and root dependency file (`pyproject.toml` or `requirements.txt`, or note needed `install_command`).
3. `optimizer.yaml` (real `target_dirs` and `test_dirs`, matching `base_branch`). Existing tests are NOT required (commit-chef writes missing tests automatically).
4. `.github/workflows/commit-chef.yml` calling `dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main` with cron `"47 22 * * *"`, `workflow_dispatch` (`dry_run`), `contents: write`, `pull-requests: write`, matching `python_version`, and the 3 OpenAI secrets.
5. Baseline `ruff check .` passes (0 errors) and `python -m pytest` from repo root exits 0 or 5 (no tests collected) without real API keys.

Report a short PASS/WARN/FAIL table and list the exact minimal fixes needed.
```
