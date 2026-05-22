"""Text normalization utilities for answer comparison."""

from __future__ import annotations

import re
import string


class TextNormalizer:
    """Normalizes text strings for comparison and numeric extraction."""

    _SQL_KEYWORDS = (
        "SELECT", "FROM", "WHERE", "AND", "OR", "NOT", "IN", "LIKE", "BETWEEN",
        "GROUP BY", "ORDER BY", "HAVING", "JOIN", "LEFT JOIN", "RIGHT JOIN",
        "INNER JOIN", "OUTER JOIN", "ON", "AS", "DISTINCT", "UNION", "ALL",
        "INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER", "TABLE",
        "WITH", "LIMIT", "OFFSET", "TOP", "CASE", "WHEN", "THEN", "ELSE", "END",
        "IS NULL", "IS NOT NULL", "ASC", "DESC", "COUNT", "SUM", "AVG", "MIN",
        "MAX", "COALESCE", "CAST", "CONVERT", "ROUND", "FLOOR", "CEIL",
    )

    def normalize(self, text: str) -> str:
        """Normalize text to lowercase with no punctuation and collapsed whitespace.

        Args:
            text: Raw input string.

        Returns:
            Normalized string suitable for comparison.
        """
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def normalize_sql(self, sql: str) -> str:
        """Normalize a SQL string by upper-casing keywords and collapsing whitespace.

        Args:
            sql: Raw SQL string.

        Returns:
            Normalized SQL string.
        """
        if not isinstance(sql, str):
            sql = str(sql)

        # Collapse whitespace first
        sql = re.sub(r"\s+", " ", sql.strip())

        # Upper-case known SQL keywords (word-boundary aware)
        for kw in sorted(self._SQL_KEYWORDS, key=len, reverse=True):
            pattern = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
            sql = pattern.sub(kw, sql)

        return sql.strip()

    def extract_numbers(self, text: str) -> list[float]:
        """Extract all numeric values from a text string.

        Args:
            text: Input string potentially containing numbers.

        Returns:
            List of floats found in text order.
        """
        if not isinstance(text, str):
            text = str(text)
        # Match integers, decimals, and numbers with currency symbols / commas
        raw = re.findall(r"-?\d[\d,]*\.?\d*|-?\.\d+", text)
        results: list[float] = []
        for r in raw:
            try:
                results.append(float(r.replace(",", "")))
            except ValueError:
                continue
        return results

    def are_equivalent(self, text1: str, text2: str) -> bool:
        """Return True if two strings are equivalent after normalization.

        Args:
            text1: First string.
            text2: Second string.

        Returns:
            True if normalized forms are identical.
        """
        return self.normalize(text1) == self.normalize(text2)
