"""Small collection of pure numeric helpers targeted by commit-chef's dry-run.

Purpose:
    Provides real, tested Python functions that ``scanner.py`` can discover,
    ``patcher.py`` can safely rewrite, and ``validator.py`` can verify.

How it works:
    - ``sum_even_squares`` computes the sum of squares of even integers in a sequence.
    - ``summarize_scores`` returns count, min, max, and average for non-empty score lists.
    - ``ScoreStats.above_threshold`` demonstrates method scanning & indentation handling.
"""

from __future__ import annotations


def sum_even_squares(numbers: list[int]) -> int:
    """Return the sum of squares of all even integers in ``numbers``."""
    total = 0
    for value in numbers:
        if value % 2 == 0:
            squared = value * value
            total = total + squared
    return total


def summarize_scores(scores: list[float]) -> dict[str, float]:
    if not scores:
        raise ValueError("scores must not be empty")

    return {
        "count": float(len(scores)),
        "min": float(min(scores)),
        "max": float(max(scores)),
        "avg": sum(scores) / len(scores),
    }


class ScoreStats:
    """Utility class showing how commit-chef handles indented class methods."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def count_above_threshold(self, scores: list[float]) -> int:
        """Count how many scores are strictly greater than ``self.threshold``."""
        count = 0
        for score in scores:
            if score > self.threshold:
                count += 1
        return count
