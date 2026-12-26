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
| `.github/workflows/optimize.yml` | Daily schedule (`47 22 * * *` = 4:17 AM IST) + `workflow_dispatch` |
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
- `max_attempts`: Maximum LLM -> patch -> validate retries per function (default: `3`).
- `max_functions_per_run`: Maximum unprocessed functions to try in one run before stopping (stops early as soon as 1 function is optimized; default: `5`).
- `enable_comment_fallback`: If no optimization PR is generated, add a docstring/inline comments to one undocumented/complex function (verified AST-identical in logic; default: `true`).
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

- **Automatic:** Runs daily at `47 22 * * *` (**4:17 AM IST / 22:47 UTC** — off-peak minute to avoid GitHub cron delays).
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
max_functions_per_run: 5
enable_comment_fallback: true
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
    - cron: "47 22 * * *" # 4:17 AM IST daily (off-peak minute)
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

## Rulebook: Project Structure & Rules for Target Repos

Follow this rulebook for **any** Python repository you connect to `commit-chef` so it runs cleanly on the first try.

### 1. Required Root Folder Layout

```text
<your-repo>/
├── optimizer.yaml                     # Required at repo root (target_dirs, test_dirs, etc.)
├── .github/
│   └── workflows/
│       └── commit-chef.yml            # Required at .github/workflows/ (GitHub Actions rule)
├── pyproject.toml                     # Or requirements.txt (or pass install_command)
├── src/                               # Your Python source folder(s) listed in target_dirs
│   └── app/
│       └── billing.py
├── tests/                             # Your test folder(s) listed in test_dirs
│   └── test_billing.py                # Must match test_<module>.py or <module>_test.py
└── .gitignore                         # Must ignore .env, .venv/, __pycache__/, caches
```

### 2. File & Test Naming Rules

- **Matching test filename is mandatory:** To make `<module>.py` eligible for optimization, a matching **`test_<module>.py`** or **`<module>_test.py`** file must exist inside `test_dirs`.
- **Keep tests offline & fast:** Tests should mock external APIs, databases, and network calls. Because `commit-chef` strips all API keys and GitHub tokens when running `pytest`, any test that expects a real secret or live internet call will fail.
- **Avoid side effects at import time:** If a module initializes API clients or reads files when imported (e.g. `client = Groq(...)` at top level), tests must mock them before import — or better, initialize clients lazily inside functions.
- **Do not copy `optimizer/` into target repos:** Keep `optimizer/` only in `commit-chef` and call the reusable workflow via `workflow_call`.

### 3. Function Eligibility Rules

`commit-chef` picks **one** function per run. A function is eligible only if **all** of these are true:

- Lives inside a `.py` file under `target_dirs` (and does not match `exclude_globs`).
- Its file has a matching test file under `test_dirs`.
- Has valid Python syntax.
- Is at least `min_lines` long (default: `4` lines, including the `def` line).
- Is a **top-level function** or a **class method** (nested inner functions and class `__init__` methods are skipped).
- Its normalized SHA-256 code hash is **not** already recorded on the `optimizer-state` branch (`optimized`, `no_change`, or `failed`).

### 4. Baseline Quality Rules

- **Python version:** Must be **Python 3.11+**. Set `python_version` in `.github/workflows/commit-chef.yml` to match the repo's `.python-version`.
- **Dependencies:** Root `pyproject.toml` or `requirements.txt` are auto-installed in CI. If dependencies live in a subfolder or need a special tool (e.g. `backend/requirements.txt`), set `install_command` in `.github/workflows/commit-chef.yml`.
- **Clean baseline required:** Both **`ruff check .`** and **`pytest`** must pass cleanly on `main` *before* `commit-chef` runs. If either fails, `commit-chef` stops immediately without touching any code.
- **Zero syntax or undefined-name errors:** Fix lint issues (`F821`, `F401`, `I001`, etc.) before enabling scheduled runs.

### 5. Protected Paths (Never Edited)

`commit-chef` strictly blocks scanning and editing of these paths — even if someone adds them to `optimizer.yaml`:

- `tests/`
- `optimizer/`
- `.github/`
- `.git/`, `.venv/`, `venv/`
- `optimizer.yaml`, `optimizer.yml`, `pyproject.toml`, `setup.cfg`, `setup.py`
- Any `.env` or `.env.*` file anywhere in the repo

### 6. Code Preservation Rules

Every AI edit must pass automated AST checks before validation:

- Function **name** and **sync/async** kind stay identical.
- Function **parameters, defaults, `*args`/`**kwargs`, type annotations, and return annotation** stay identical.
- Original **decorators**, **indentation**, **line endings** (`CRLF`/`LF`), **comments**, and surrounding code stay untouched.
- No extra top-level code or new external dependencies may be added.
- Returning **"no change needed"** is valid and recorded on `optimizer-state` so the function is not retried until its code changes.

### 7. Security & GitHub Rules

- **Never commit `.env` files or API keys** to the repository. Store keys only in GitHub Secrets (`OPENAI_API_KEY`, `OPENAI_MODEL`, and optional `OPENAI_BASE_URL`).
- **Parallel PRs allowed by default:** Even if an earlier `commit-chef` PR is still open, `commit-chef` skips functions already recorded on `optimizer-state`, picks the next unprocessed function, and opens a new PR on its own branch (duplicate open PRs for the same branch are skipped automatically). Set `skip_if_pr_open: true` in the workflow if you prefer at most one open PR at a time.
- **Never commit directly to `main`:** `commit-chef` always pushes to `commit-chef/<function>-<short-hash>` and opens a PR for human review.
- **Leave `optimizer-state` unprotected:** Do not add branch protection rules to `optimizer-state` so the workflow can update `state.json`.
- **Actions permissions:** Every target repo must enable **Read and write permissions** and **Allow GitHub Actions to create and approve pull requests**.

### 8. Quick "Is My Repo Ready?" Checklist

- [ ] `optimizer.yaml` exists at repo root with correct `target_dirs`, `test_dirs`, and `base_branch`.
- [ ] `.github/workflows/commit-chef.yml` exists with matching `python_version` (3.11+).
- [ ] At least one module in `target_dirs` has a matching `test_<module>.py` in `test_dirs`.
- [ ] `ruff check .` passes with `All checks passed!`.
- [ ] `pytest` passes without needing real API keys or network access.
- [ ] GitHub Secrets and Actions PR permissions are configured.
- [ ] First manual run with `dry_run: true` turned green ✅.

## AI Prompt Templates (Audit & Configure Any Repo)

Anyone can copy and paste these prompts into an AI coding assistant inside **any** Python repository to check readiness or integrate with `commit-chef` automatically. Replace `<COMMIT_CHEF_OWNER>` if you forked this repository (default: `dhruv-gautam-dev`).

### Template 1: Readiness Audit Prompt (Read-Only)

Use this **first** to check what is already ready and what is missing without modifying any files:

````text
Audit this repository (READ-ONLY — do NOT modify, create, commit, or push any files) to check whether it is ready to integrate with the centralized reusable GitHub Actions workflow `commit-chef` (`dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main`).

CHECK EVERY ITEM BELOW

1. Git & Security Hygiene
   - Confirm the default branch (`main` vs `master`) and whether a GitHub remote is configured.
   - Check that no `.env` file or hardcoded API keys/secrets are tracked by Git.
   - Check that `.gitignore` ignores `.env`, `.env.*` (keeping `!.env.example`), `.venv/`, `__pycache__/`, `.pytest_cache/`, and `.ruff_cache/`.
   - Confirm there is NO copied `optimizer/` directory in this repo (it should use the reusable workflow only).

2. Python Version & Dependencies
   - Check `.python-version` and/or `requires-python` in `pyproject.toml` (must be Python 3.11+).
   - Check whether root `pyproject.toml` or `requirements.txt` exists (or if a custom `install_command` is needed for subfolder deps).
   - Flag any obvious dependency issues or typos.

3. `optimizer.yaml` (at repo root)
   - Check if it exists and parses as valid YAML.
   - Verify `target_dirs`, `test_dirs`, `base_branch`, `exclude_globs`, `min_lines`, `max_attempts`, `max_functions_per_run`, and `enable_comment_fallback`.
   - Confirm `target_dirs` and `test_dirs` point to real folders in this repo.

4. `.github/workflows/commit-chef.yml`
   - Check if it exists at `.github/workflows/commit-chef.yml` and parses as valid YAML.
   - Confirm it calls `uses: dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main`.
   - Confirm `permissions:` includes `contents: write` and `pull-requests: write`.
   - Confirm triggers include `schedule` (recommended off-peak: `"47 22 * * *"` = 4:17 AM IST) and `workflow_dispatch` with optional boolean `dry_run`.
   - Confirm `python_version` and `base_branch` match this repo.
   - Confirm it passes secrets: `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` (and note `COMMIT_CHEF_TOKEN` only if `commit-chef` is private).
   - Check whether `skip_if_pr_open` is set (default `false` allows parallel PRs).

5. Test Coverage & Eligible Functions
   - List every Python file inside `target_dirs` (excluding `__init__.py` and `migrations/`).
   - For each file, check if a matching test file (`test_<module>.py` or `<module>_test.py`) exists inside `test_dirs`.
   - List eligible functions (>= `min_lines`, top-level functions or class methods, excluding `__init__` and nested inner functions).
   - Check whether tests are offline-safe (no real API keys or live network calls required, since `commit-chef` strips all secrets before running `pytest`).
   - Flag any module that creates API clients or reads secrets at import time.

6. Baseline Health (run from repo root with NO extra path args, matching commit-chef)
   - Run `ruff check .` (if installed) and report exact errors, if any.
   - Run `pytest` (if installed) from the repo root with no folder argument and report pass/fail count or missing dependencies.

OUTPUT FORMAT
1. A concise **Readiness Table**: `Check | Status (PASS / WARN / FAIL) | Details`.
2. Overall verdict: **READY**, **READY WITH WARNINGS**, or **NOT READY**.
3. If anything is `FAIL` or `WARN`, list the exact minimal fixes needed (in priority order).
4. Short reminder of the one-time GitHub Settings checklist (3 Secrets: `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`; plus *Settings -> Actions -> General -> Read and write permissions* and *Allow GitHub Actions to create and approve pull requests*).
````

### Template 2: Auto-Configure Prompt (Set Up Any Repo)

Use this **after** running the audit prompt to generate the minimal files and make the repo pass baseline checks:

````text
Configure this repository to integrate with the centralized reusable GitHub Actions workflow `commit-chef` (`dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main`).

Keep changes minimal and safe. Do NOT copy the `optimizer/` package into this repo, do NOT commit or push, and do NOT modify unrelated app logic without asking me first.

TASKS
1. Inspect the repository first:
   - Identify source folder(s), test folder(s), Python version, default branch (`main` vs `master`), and dependency file (`pyproject.toml` or `requirements.txt`).

2. Create `optimizer.yaml` at the repo root:
   - `target_dirs`: list the real Python source folder(s).
   - `test_dirs`: list the real test folder(s).
   - `exclude_globs: ["**/__init__.py", "**/migrations/**"]`
   - `min_lines: 4`, `max_attempts: 3`, `max_functions_per_run: 5`, `enable_comment_fallback: true`
   - `base_branch`: match this repo's default branch.
   - `state_branch: "optimizer-state"`, `pr_label: "commit-chef"`
   - `ruff_timeout_seconds: 60`, `pytest_timeout_seconds: 300`, `max_error_chars: 4000`
   - Add a short header comment explaining the file's purpose.

3. Create `.github/workflows/commit-chef.yml`:
   - Triggers:
     - `schedule`: `- cron: "47 22 * * *"` (4:17 AM IST daily, off-peak)
     - `workflow_dispatch`: optional boolean input `dry_run` (default `false`)
   - Permissions: `contents: write` and `pull-requests: write`
   - Job `optimize` calling `uses: dhruv-gautam-dev/commit-chef/.github/workflows/optimize.yml@main`
   - Pass `with:` inputs: `dry_run`, `base_branch`, `python_version` (3.11+, matching this repo), `skip_if_pr_open: false`, and `install_command` only if dependencies live in a subfolder.
   - Pass `secrets:`: `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` (plus commented `COMMIT_CHEF_TOKEN` if `commit-chef` is private).
   - Add a short header comment explaining the file's purpose.

4. Hygiene files:
   - Update `.gitignore` to ignore `.env`, `.env.*` (keeping `!.env.example`), `.venv/`, `__pycache__/`, `.pytest_cache/`, and `.ruff_cache/`.
   - Add or verify `.python-version` (3.11+) matching `commit-chef.yml`.
   - Ensure `pyproject.toml` sets `[tool.pytest.ini_options]` `testpaths` if tests live in a non-default folder so `python -m pytest` works from the repo root with no arguments.

5. Ensure matching offline unit tests exist:
   - For any module to be optimized, add a fast, 100% offline `test_<module>.py` (mock external APIs/DB/network calls; do not delete existing tests).
   - Ensure existing tests that accidentally call live network APIs are mocked cleanly.

6. Verify YAML, `ruff`, and `pytest` baseline:
   - Validate `optimizer.yaml` and `.github/workflows/commit-chef.yml` with `yaml.safe_load`.
   - Run `ruff check .` (install `ruff` into `.venv` if missing).
     - If existing app files have `ruff` errors, list them clearly and ask before changing app code or adding `[tool.ruff.lint]` ignores.
     - Ensure all new/edited test files pass `ruff check` cleanly.
   - Run `python -m pytest` from the repo root with no path arguments and confirm all tests pass offline.

RULES
- Never hardcode secrets or create/commit `.env` files.
- Keep changes minimal and clean.
- Do NOT commit or push.

WHEN DONE
Summarize:
1. All files created/updated and which modules/functions are now eligible for `commit-chef`.
2. `ruff check .` and `pytest` baseline results (and any remaining blockers).
3. Reminder of the one-time GitHub Settings (3 Secrets + Actions read/write & PR permissions) and running `dry_run: true` first.
````

## Recommended Branch Protection

On GitHub (**Settings -> Branches -> Add rule** for `main`):

- Enable **Require a pull request before merging**.
- Enable **Require status checks to pass before merging** (so you always review every PR `commit-chef` opens before merging).
- Do **not** add branch protection to `optimizer-state` so the bot can update `state.json`.
