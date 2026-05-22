"""Unit tests for NumericToleranceScorer.

Key behaviour change from v1: returns None (not 0.0) when either string
is non-numeric, allowing the ensemble to distinguish "no numeric signal"
from "wrong number".
"""

import pytest

from fabriceval.scoring.numeric_scorer import NumericToleranceScorer


def make_scorer(tolerance_pct: float = 0.05) -> NumericToleranceScorer:
    return NumericToleranceScorer(tolerance_pct=tolerance_pct)


class TestNumericToleranceScorer:
    def test_exact_numeric_match(self) -> None:
        assert make_scorer().score("100", "100") == 1.0

    def test_within_tolerance_5pct(self) -> None:
        # 4% deviation — inside 5% (0.05) tolerance
        assert make_scorer(0.05).score("104", "100") == 1.0

    def test_outside_tolerance(self) -> None:
        # 15% deviation — outside 5% tolerance
        assert make_scorer(0.05).score("115", "100") == 0.0

    def test_boundary_exactly_at_tolerance(self) -> None:
        # Exactly 5% — should be accepted (<=)
        assert make_scorer(0.05).score("105", "100") == 1.0

    def test_zero_values(self) -> None:
        assert make_scorer().score("0", "0") == 1.0

    def test_negative_numbers_within_tolerance(self) -> None:
        # 5% deviation from -100
        assert make_scorer(0.05).score("-95", "-100") == 1.0

    def test_negative_numbers_outside_tolerance(self) -> None:
        assert make_scorer(0.05).score("-80", "-100") == 0.0

    def test_decimal_numbers_within_tolerance(self) -> None:
        # ~1.9% deviation — within 2% tolerance
        assert make_scorer(0.02).score("10.7", "10.5") == 1.0

    def test_non_numeric_strings_returns_none(self) -> None:
        """Non-parseable strings must return None, not 0.0."""
        result = make_scorer().score("hello", "world")
        assert result is None

    def test_non_numeric_predicted_returns_none(self) -> None:
        assert make_scorer().score("N/A", "100") is None

    def test_non_numeric_expected_returns_none(self) -> None:
        assert make_scorer().score("100", "not a number") is None

    def test_currency_symbols_stripped(self) -> None:
        assert make_scorer().score("$1000", "1000") == 1.0

    def test_percentage_signs_stripped(self) -> None:
        assert make_scorer(0.10).score("95%", "100") == 1.0

    def test_comma_formatted_numbers(self) -> None:
        assert make_scorer().score("1,000", "1000") == 1.0

    def test_custom_tolerance_10pct(self) -> None:
        # 9% deviation — within 10% (0.10)
        assert make_scorer(0.10).score("109", "100") == 1.0

    def test_custom_tolerance_10pct_outside(self) -> None:
        assert make_scorer(0.10).score("112", "100") == 0.0

    def test_per_call_tolerance_override(self) -> None:
        scorer = make_scorer(tolerance_pct=0.05)
        # 12% deviation — fails default but passes per-call 0.15
        assert scorer.score("112", "100", tolerance_pct=0.15) == 1.0
        assert scorer.score("112", "100") == 0.0

    def test_score_is_float_or_none(self) -> None:
        result = make_scorer().score("50", "50")
        assert isinstance(result, float) or result is None
