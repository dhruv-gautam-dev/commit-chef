"""Unit tests for ``sample_app.metrics``.

Purpose:
    Proves that ``src/sample_app/metrics.py`` has test coverage so
    ``scanner.py`` treats it as eligible, and verifies that any optimization
    produced by commit-chef preserves exact runtime behavior.

Architecture note:
    commit-chef never modifies files under ``tests/``.
"""

from __future__ import annotations

import pytest

from sample_app.metrics import ScoreStats, sum_even_squares, summarize_scores


def test_sum_even_squares_basic() -> None:
    assert sum_even_squares([1, 2, 3, 4, 5]) == 20


def test_sum_even_squares_empty_and_negatives() -> None:
    assert sum_even_squares([]) == 0
    assert sum_even_squares([-2, -3, 0, 6]) == 40


def test_summarize_scores_basic() -> None:
    result = summarize_scores([10.0, 20.0, 30.0])
    assert result == {"count": 3.0, "min": 10.0, "max": 30.0, "avg": 20.0}


def test_summarize_scores_empty_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        summarize_scores([])


def test_score_stats_count_above_threshold() -> None:
    stats = ScoreStats(threshold=50.0)
    assert stats.count_above_threshold([10.0, 50.0, 50.1, 99.0]) == 2
