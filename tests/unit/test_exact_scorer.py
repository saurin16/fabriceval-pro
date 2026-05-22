"""Unit tests for ExactMatchScorer."""

import pytest

from fabriceval.scoring.exact_scorer import ExactMatchScorer
from fabriceval.utils.normalizer import TextNormalizer


@pytest.fixture(scope="module")
def scorer() -> ExactMatchScorer:
    return ExactMatchScorer(normalizer=TextNormalizer())


class TestExactMatchScorer:
    def test_identical_strings(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("hello world", "hello world") == 1.0

    def test_different_strings(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("foo bar", "baz qux") == 0.0

    def test_case_insensitive(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("Hello", "hello") == 1.0

    def test_whitespace_normalization(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("  hello  ", "hello") == 1.0

    def test_punctuation_removal(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("Hello, world!", "hello world") == 1.0

    def test_numeric_strings(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("42", "42") == 1.0

    def test_empty_strings(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("", "") == 1.0

    def test_partial_match_is_not_exact(self, scorer: ExactMatchScorer) -> None:
        assert scorer.score("hello world", "hello") == 0.0

    def test_returns_float(self, scorer: ExactMatchScorer) -> None:
        result = scorer.score("test", "test")
        assert isinstance(result, float)

    def test_score_range(self, scorer: ExactMatchScorer) -> None:
        for r, e, expected in [("a", "a", 1.0), ("a", "b", 0.0)]:
            s = scorer.score(r, e)
            assert 0.0 <= s <= 1.0
            assert s == expected
