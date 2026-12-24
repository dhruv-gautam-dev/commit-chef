"""commit-chef optimizer package.

Purpose:
    Automates one safe, test-verified Python function optimization per day and
    prepares a GitHub Pull Request with the explanation.

Architecture (module flow):
    1. ``state.py``     - Tracks processed function hashes on the ``optimizer-state`` branch.
    2. ``scanner.py``   - Uses ``ast`` to pick one unprocessed function in a tested file.
    3. ``validator.py`` - Runs syntax check, ``ruff``, and ``pytest`` with sanitized env vars.
    4. ``llm.py``       - Calls OpenAI Structured Outputs (or a fake LLM in dry-run mode).
    5. ``patcher.py``   - Replaces only the target function, preserving decorators & indent.
    6. ``main.py``      - Orchestrates baseline -> up to 3 attempts -> rollback or PR result export.
"""

__all__ = [
    "__version__",
]

__version__ = "0.1.0"
