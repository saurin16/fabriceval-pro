"""SQLResultSetScorer — compare agent and ground-truth SQL result sets."""

from __future__ import annotations

import logging

import pandas as pd

from fabriceval.config import FabricEvalConfig
from fabriceval.lakehouse.connector import FabricConnector

logger = logging.getLogger(__name__)


class SQLResultSetScorer:
    """Execute two SQL statements and compare their result sets.

    Result sets are compared order-insensitively: both DataFrames are sorted
    before comparison.  Numeric columns are compared within the tolerance
    configured in :class:`~fabriceval.config.FabricEvalConfig`.
    """

    def __init__(self, config: FabricEvalConfig, connector: FabricConnector) -> None:
        self._config = config
        self._connector = connector

    def score(
        self,
        generated_sql: str,
        expected_sql: str,
    ) -> tuple[float, bool, str]:
        """Execute both SQL statements and compare their results.

        Args:
            generated_sql: SQL produced by the agent under evaluation.
            expected_sql: Ground truth SQL from the benchmark.

        Returns:
            Tuple of (score 0.0-1.0, sets_match bool, diff_summary string).
            Score is 1.0 when sets match, 0.0 otherwise.
            If either query fails to execute, returns (0.0, False, error message).
        """
        if not generated_sql.strip() or not expected_sql.strip():
            return 0.0, False, "One or both SQL strings are empty."

        try:
            df_generated = self._connector.execute_query(generated_sql)
        except Exception as exc:
            return 0.0, False, f"Generated SQL execution failed: {exc}"

        try:
            df_expected = self._connector.execute_query(expected_sql)
        except Exception as exc:
            return 0.0, False, f"Expected SQL execution failed: {exc}"

        sets_match, diff_summary = self.compare_dataframes(df_generated, df_expected)
        score = 1.0 if sets_match else 0.0
        return score, sets_match, diff_summary

    def compare_dataframes(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
    ) -> tuple[bool, str]:
        """Compare two DataFrames order-insensitively.

        Columns are matched by name (case-insensitive).  Numeric values are
        compared within the configured tolerance.

        Args:
            df1: First result set (agent output).
            df2: Second result set (expected ground truth).

        Returns:
            Tuple of (are_equal bool, human-readable diff summary).
        """
        if df1.shape != df2.shape:
            return (
                False,
                f"Shape mismatch: agent={df1.shape}, expected={df2.shape}. "
                f"Row count: agent={len(df1)}, expected={len(df2)}.",
            )

        # Normalize column names for comparison
        df1 = df1.copy()
        df2 = df2.copy()
        df1.columns = [c.lower() for c in df1.columns]
        df2.columns = [c.lower() for c in df2.columns]

        missing_cols = set(df2.columns) - set(df1.columns)
        if missing_cols:
            return False, f"Agent result is missing columns: {sorted(missing_cols)}"

        extra_cols = set(df1.columns) - set(df2.columns)
        if extra_cols:
            return False, f"Agent result has unexpected columns: {sorted(extra_cols)}"

        # Sort both by all columns to enable order-insensitive comparison
        shared_cols = sorted(df2.columns.tolist())
        try:
            df1_sorted = df1[shared_cols].sort_values(by=shared_cols).reset_index(drop=True)
            df2_sorted = df2[shared_cols].sort_values(by=shared_cols).reset_index(drop=True)
        except Exception as exc:
            return False, f"Sort failed: {exc}"

        tol = self._config.numeric_tolerance_pct / 100.0

        for col in shared_cols:
            s1 = df1_sorted[col]
            s2 = df2_sorted[col]

            # Try numeric comparison with tolerance
            try:
                n1 = pd.to_numeric(s1, errors="raise")
                n2 = pd.to_numeric(s2, errors="raise")
                diffs = ((n1 - n2).abs() / (n2.abs().replace(0, 1))).max()
                if diffs > tol:
                    return (
                        False,
                        f"Column '{col}': numeric values differ by {diffs:.2%} (tolerance={tol:.2%})",
                    )
            except (ValueError, TypeError):
                # String comparison
                if not s1.astype(str).equals(s2.astype(str)):
                    mismatches = (s1.astype(str) != s2.astype(str)).sum()
                    return (
                        False,
                        f"Column '{col}': {mismatches} string value(s) differ.",
                    )

        return True, "Result sets match."
