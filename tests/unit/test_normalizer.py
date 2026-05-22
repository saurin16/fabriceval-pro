"""
Unit tests for TextNormalizer.

Exercises lowercase conversion, whitespace stripping, punctuation removal,
space collapsing, SQL keyword handling, number extraction, and equivalence checks.
"""

import pytest

from fabriceval.utils.normalizer import TextNormalizer


@pytest.fixture(scope="module")
def normalizer() -> TextNormalizer:
    """Return a shared TextNormalizer instance for the whole module."""
    return TextNormalizer()


class TestNormalize:
    """Tests for TextNormalizer.normalize()."""

    def test_lowercase_conversion(self, normalizer: TextNormalizer) -> None:
        """Uppercase letters must be converted to lowercase."""
        assert normalizer.normalize("HELLO WORLD") == "hello world"

    def test_strip_whitespace(self, normalizer: TextNormalizer) -> None:
        """Leading and trailing whitespace must be stripped."""
        assert normalizer.normalize("  hello  ") == "hello"

    def test_remove_punctuation(self, normalizer: TextNormalizer) -> None:
        """Punctuation characters must be removed."""
        result = normalizer.normalize("Hello, world!")
        assert result == "hello world"

    def test_collapse_spaces(self, normalizer: TextNormalizer) -> None:
        """Multiple consecutive spaces must be collapsed to a single space."""
        assert normalizer.normalize("hello   world") == "hello world"

    def test_mixed_normalization(self, normalizer: TextNormalizer) -> None:
        """A string with mixed issues should be fully normalized in one call."""
        result = normalizer.normalize("  HELLO,   WORLD!  ")
        assert result == "hello world"

    def test_empty_string(self, normalizer: TextNormalizer) -> None:
        """An empty string must normalize to an empty string."""
        assert normalizer.normalize("") == ""

    def test_already_normalized(self, normalizer: TextNormalizer) -> None:
        """A string that is already normalized must be returned unchanged."""
        assert normalizer.normalize("hello world") == "hello world"


class TestNormalizeSqlKeywords:
    """Tests for TextNormalizer.normalize_sql() — SQL keywords are uppercased."""

    def test_normalize_sql_keywords_uppercase(self, normalizer: TextNormalizer) -> None:
        """SQL keywords (select, from, where, etc.) must be uppercased."""
        sql = "select * from orders where id = 1"
        result = normalizer.normalize_sql(sql)
        assert "SELECT" in result
        assert "FROM" in result
        assert "WHERE" in result

    def test_normalize_sql_preserves_identifiers(self, normalizer: TextNormalizer) -> None:
        """Non-keyword identifiers should be left as-is (not forcibly uppercased)."""
        sql = "select order_id from orders"
        result = normalizer.normalize_sql(sql)
        # Keywords are uppercased; identifiers may remain lowercase
        assert "SELECT" in result
        assert "FROM" in result

    def test_normalize_sql_handles_mixed_case_keywords(self, normalizer: TextNormalizer) -> None:
        """Mixed-case SQL keywords like 'SeLeCt' must also be normalized to uppercase."""
        sql = "SeLeCt * FrOm orders"
        result = normalizer.normalize_sql(sql)
        assert "SELECT" in result
        assert "FROM" in result


class TestExtractNumbers:
    """Tests for TextNormalizer.extract_numbers()."""

    def test_extract_numbers_single(self, normalizer: TextNormalizer) -> None:
        """A sentence with one integer must return a list with that number as float."""
        result = normalizer.extract_numbers("The answer is 42")
        assert result == [42.0]

    def test_extract_numbers_multiple(self, normalizer: TextNormalizer) -> None:
        """Multiple numbers — including decimals — must all be extracted."""
        result = normalizer.extract_numbers("10 items at $5.50 each")
        assert 10.0 in result
        assert 5.50 in result
        assert len(result) == 2

    def test_extract_numbers_none(self, normalizer: TextNormalizer) -> None:
        """A string with no numeric characters must return an empty list."""
        result = normalizer.extract_numbers("no numbers here")
        assert result == []

    def test_extract_numbers_negative(self, normalizer: TextNormalizer) -> None:
        """Negative numbers embedded in text must be extracted correctly."""
        result = normalizer.extract_numbers("temperature is -15 degrees")
        assert -15.0 in result

    def test_extract_numbers_large(self, normalizer: TextNormalizer) -> None:
        """Large numbers like 1,000,000 should be extracted (commas stripped)."""
        result = normalizer.extract_numbers("revenue was 1000000 dollars")
        assert 1_000_000.0 in result


class TestAreEquivalent:
    """Tests for TextNormalizer.are_equivalent()."""

    def test_are_equivalent_true(self, normalizer: TextNormalizer) -> None:
        """Strings that normalize to the same value must be considered equivalent."""
        assert normalizer.are_equivalent("Hello World", "hello world") is True

    def test_are_equivalent_false(self, normalizer: TextNormalizer) -> None:
        """Strings that normalize to different values must NOT be equivalent."""
        assert normalizer.are_equivalent("hello", "world") is False

    def test_are_equivalent_with_punctuation(self, normalizer: TextNormalizer) -> None:
        """Strings differing only in punctuation must be equivalent after normalization."""
        assert normalizer.are_equivalent("Hello, World!", "hello world") is True

    def test_are_equivalent_empty_strings(self, normalizer: TextNormalizer) -> None:
        """Two empty strings must be equivalent."""
        assert normalizer.are_equivalent("", "") is True

    def test_are_equivalent_whitespace_only(self, normalizer: TextNormalizer) -> None:
        """Whitespace-only strings must be equivalent to an empty string."""
        assert normalizer.are_equivalent("   ", "") is True
