# commit-chef

`commit-chef` is a minimal, zero-framework agentic Python tool that safely optimizes **one tested Python function per day** using OpenAI Structured Outputs, verifies every edit with `ast`, `ruff`, and `pytest`, and opens a GitHub Pull Request with the explanation.

## How It Works

```text
Preflight (skip if an optimizer PR is already open)
  -> state.py     : load processed function hashes from `optimizer-state`
  -> scanner.py   : AST-pick 1 unprocessed function in a file that has tests
  -> validator.py : baseline `ruff` + `pytest` (sanitized env, no secrets)
  -> llm.py       : ask OpenAI for { updated_code, changed, reason }
  -> patcher.py   : replace only that function (keep decorators, indent, signature)
  -> validator.py : syntax check -> `ruff` -> `pytest` (up to 3 attempts, rollback on error)
  -> Publish step : push branch, open PR, record hash on `optimizer-state`
```

Every outcome (`optimized`, `no_change`, and `failed`) is saved on a separate orphan Git branch named **`optimizer-state`** (`state.json`), so `main` stays clean and already-evaluated functions are skipped until their code changes.

## Project Structure

| File | Purpose |
| --- | --- |
| `optimizer/state.py` | SHA-256 hashing & isolated read/write of `state.json` on `optimizer-state` |
| `optimizer/scanner.py` | `optimizer.yaml` loader, protected-path guard, AST function picker |
| `optimizer/patcher.py` | Exact-span replacement keeping decorators, indentation, CRLF/LF, and signature |
| `optimizer/validator.py` | `ast.parse`, `ruff`, and `pytest` runner with allowlist secret stripping |
| `optimizer/llm.py` | OpenAI Structured Outputs client + offline `FakeLLMClient` (`--dry-run`) |
| `optimizer/main.py` | CLI orchestrator (`--dry-run`, `--result-file`, `--state-file`) |
| `optimizer.yaml` | Target folders, test folders, exclusions, attempt limits, and timeouts |
| `.github/workflows/optimize.yml` | Daily schedule (`30 3 * * *` = 9:00 AM IST) + `workflow_dispatch` |
| `src/sample_app/metrics.py` | Small sample module (with `tests/test_metrics.py`) for out-of-the-box dry-runs |

## Local Setup (Windows PowerShell)

Requirements: **Python 3.11+**, **Git**, and (optionally) **GitHub CLI (`gh`)**.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install commit-chef and dev tools (pytest, ruff)
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

# 3. Run checks
python -m ruff check .
python -m pytest
```

## Running `--dry-run` (Safe, Offline, No API Key Required)

`--dry-run` uses `FakeLLMClient`, runs the full scan -> baseline -> patch -> `ruff` -> `pytest` loop, restores the edited file byte-for-byte afterward, and **never** commits or pushes:

```powershell
python -m optimizer.main --dry-run
```

## Running Against Gemini or OpenAI Locally

Set environment variables in your current shell (do **not** commit a `.env` file; `commit-chef` never reads or sends `.env` files to the LLM):

**Option A — Google Gemini (free-tier key from [Google AI Studio](https://aistudio.google.com/apikey)):**

```powershell
$env:OPENAI_API_KEY = "your-gemini-api-key-here"
$env:OPENAI_MODEL = "gemini-2.5-flash"
$env:OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

python -m optimizer.main --result-file .commit-chef-result.json --state-file .commit-chef-state.json
```

**Option B — OpenAI (leave `OPENAI_BASE_URL` unset):**

```powershell
$env:OPENAI_API_KEY = "sk-your-key-here"
$env:OPENAI_MODEL = "gpt-4o-mini"

python -m optimizer.main --result-file .commit-chef-result.json --state-file .commit-chef-state.json
```

> **Note:** When `ruff` and `pytest` run inside `validator.py`, all secret environment variables (`OPENAI_*`, `GITHUB_TOKEN`, `GH_TOKEN`, etc.) are stripped via a strict allowlist.

## Configuring `optimizer.yaml`

Edit `optimizer.yaml` to point at your repository's source and test folders:

- `target_dirs`: Folders eligible for optimization (e.g., `["src"]`).
- `test_dirs`: Folders searched for matching tests (`test_<module>.py` or `<module>_test.py`).
- `exclude_globs`: Extra globs to ignore (protected paths like `tests/`, `optimizer/`, `.github/`, `optimizer.yaml`, `pyproject.toml`, and `.env*` are always blocked in code).
- `min_lines`: Minimum function length to consider (default: `4`).
- `max_attempts`: Maximum LLM -> patch -> validate retries (default: `3`).
- `base_branch`: Target branch for PRs (default: `main`).
- `state_branch`: Orphan branch holding `state.json` (default: `optimizer-state`).
- `pr_label`: Label applied to PRs and checked during preflight (default: `commit-chef`).

## GitHub Actions Setup

### 1. GitHub Secrets

Go to **Settings -> Secrets and variables -> Actions -> New repository secret** and add:

| Secret Name | Value |
| --- | --- |
| `OPENAI_API_KEY` | Your Gemini API key (Google AI Studio) or OpenAI API key |
| `OPENAI_MODEL` | e.g. `gemini-2.5-flash` (for Gemini) or `gpt-4o-mini` (for OpenAI) |
| `OPENAI_BASE_URL` | Optional. For Gemini set `https://generativelanguage.googleapis.com/v1beta/openai/`; leave unset for OpenAI |

### 2. Repository Permissions

Go to **Settings -> Actions -> General**:

1. Under **Workflow permissions**, select **Read and write permissions**.
2. Check **Allow GitHub Actions to create and approve pull requests**.
3. Click **Save**.

The workflow itself declares:

```yaml
permissions:
  contents: write
  pull-requests: write
```

- Checkout runs with `persist-credentials: false`.
- The `Run commit-chef` step receives **no** `GITHUB_TOKEN` / `GH_TOKEN`.
- Only the final **Publish** step receives write credentials (via an ephemeral HTTP auth header) to push the feature branch, update `optimizer-state`, and open the PR.

### 3. Schedule & Manual Runs

- **Automatic:** Runs daily at `30 3 * * *` (**9:00 AM IST / 03:30 UTC**).
- **Manual:** Go to **Actions -> commit-chef -> Run workflow**. Toggle `dry_run` on to verify the workflow end to end without pushing or opening a PR.

### 4. Use `commit-chef` on Any Other Repo (e.g. `hireme-ai`)

`commit-chef` works as a **centralized reusable GitHub Actions workflow (`workflow_call`)**. You do **not** need to copy `optimizer/` into your other repositories.

> **Prerequisite in the target repo:** `commit-chef` only optimizes Python files that have a matching test file (`test_<name>.py` or `<name>_test.py`) inside `test_dirs`, and both `ruff check` and `pytest` must pass before editing starts.

Add these **2 files** to the target repository:

#### File 1: `optimizer.yaml`
- **Where to add:** Root of the target repository (e.g. `<target-repo>/optimizer.yaml`)

```yaml
# ---------------------------------------------------------------------------
# optimizer.yaml — Tells commit-chef which folders to scan in THIS repository.
# ---------------------------------------------------------------------------

target_dirs:
  - src            # folders containing Python code to optimize (e.g. src, app, backend)

test_dirs:
  - tests          # folders containing matching test_<module>.py files

exclude_globs:
  - "**/__init__.py"
  - "**/migrations/**"

min_lines: 4
max_attempts: 3
base_branch: main
state_branch: optimizer-state
pr_label: commit-chef
ruff_timeout_seconds: 60
pytest_timeout_seconds: 300
max_error_chars: 4000
```

**Minimal changes needed:**
| Field | What to change |
| --- | --- |
| `target_dirs` | Replace with the folder(s) containing your Python code (e.g. `backend`, `src`, or `app`). |
| `test_dirs` | Replace with the folder(s) containing your `test_*.py` files (e.g. `tests` or `backend/tests`). |
| `base_branch` | Change only if the repo uses `master` instead of `main`. |
| Everything else | Leave as default. |

#### File 2: `.github/workflows/commit-chef.yml`
- **Where to add:** `<target-repo>/.github/workflows/commit-chef.yml` *(must be inside `.github/workflows/` at the repo root so GitHub Actions detects it)*

```yaml
# ---------------------------------------------------------------------------
# .github/workflows/commit-chef.yml — Calls the centralized commit-chef workflow.
# ---------------------------------------------------------------------------

name: commit-chef

on:
  schedule:
    - cron: "30 3 * * *" # 9:00 AM IST daily
  workflow_dispatch:
    inputs:
      dry_run:
        description: "Test without pushing or opening a PR"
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
      base_branch: main          # change only if default branch is not main
      python_version: "3.12"     # match the repo's Python version (e.g. "3.11")
      # install_command: "python -m pip install -r backend/requirements.txt"
    secrets:
      OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      OPENAI_MODEL: ${{ secrets.OPENAI_MODEL }}
      OPENAI_BASE_URL: ${{ secrets.OPENAI_BASE_URL }}
      # COMMIT_CHEF_TOKEN: ${{ secrets.COMMIT_CHEF_TOKEN }} # only if commit-chef repo is private
```

**Minimal changes needed:**
| Field | What to change |
| --- | --- |
| `uses` | Already points to `dhruv-gautam-dev/commit-chef`; change only if you fork or rename it. |
| `python_version` | Match the target repo's `.python-version` (for example `"3.11"` for `hireme-ai`). |
| `base_branch` | Change only if the repo uses `master` instead of `main`. |
| `install_command` | Uncomment only if dependencies live in a subfolder (e.g. `backend/requirements.txt`) instead of root `pyproject.toml` / `requirements.txt`. |
| `COMMIT_CHEF_TOKEN` | Uncomment only if the `commit-chef` repository itself is private. |

#### Target Repo GitHub Settings (one-time)
1. **Settings -> Secrets and variables -> Actions**: add `OPENAI_API_KEY`, `OPENAI_MODEL`, and (for Gemini) `OPENAI_BASE_URL`.
2. **Settings -> Actions -> General**: select **Read and write permissions** and check **Allow GitHub Actions to create and approve pull requests**, then click **Save**.
3. If `commit-chef` is **private**, allow access in `commit-chef`'s **Settings -> Actions -> General -> Access** and pass a read-only `COMMIT_CHEF_TOKEN` secret.
4. Run **Actions -> commit-chef -> Run workflow** with `dry_run: true` first to verify before running for real.

### 5. Safety Rules Enforced

- Never commits directly to `main`.
- Never edits `tests/`, `optimizer/`, `.github/`, config files, or `.env*` files.
- Keeps exact function name, sync/async kind, signature, type annotations, decorators, and indentation.
- Skips the entire run if an open `commit-chef` PR already exists.
- Restores the target file byte-for-byte after every failed attempt.
- Saves `optimized`, `no_change`, and `failed` hashes on `optimizer-state`.

## Recommended Branch Protection

On GitHub (**Settings -> Branches -> Add rule** for `main`):

- Enable **Require a pull request before merging**.
- Enable **Require status checks to pass before merging** (so you always review every PR `commit-chef` opens before merging).
- Do **not** add branch protection to `optimizer-state` so the bot can update `state.json`.
