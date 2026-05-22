"""SchemaInspector — introspect Fabric Lakehouse/Warehouse table schemas."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from fabriceval.config import FabricEvalConfig
from fabriceval.lakehouse.connector import FabricConnector

logger = logging.getLogger(__name__)


class SchemaInspector:
    """Inspect table schemas and retrieve sample values for prompt construction.

    Works with both Lakehouse (Spark) and Warehouse (SQL) source types via
    the shared :class:`~fabriceval.lakehouse.connector.FabricConnector`.
    """

    def __init__(self, connector: FabricConnector, config: FabricEvalConfig) -> None:
        self._connector = connector
        self._config = config

    def list_tables(self) -> list[str]:
        """List all available tables in the connected data source.

        Returns:
            Sorted list of table names.
        """
        try:
            if self._config.source_type == "lakehouse":
                df = self._connector.execute_query("SHOW TABLES")
                col = "tableName" if "tableName" in df.columns else df.columns[1]
                return sorted(df[col].tolist())
            else:
                df = self._connector.execute_query(
                    "SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
                    "WHERE TABLE_TYPE = 'BASE TABLE' ORDER BY TABLE_NAME"
                )
                return df.iloc[:, 0].tolist()
        except Exception as exc:
            logger.warning("list_tables failed: %s", exc)
            return []

    def describe_table(self, table_name: str) -> list[dict[str, Any]]:
        """Return column metadata for a table.

        Args:
            table_name: Name of the table to describe.

        Returns:
            List of dicts with keys: column_name, data_type, nullable, comment.
        """
        try:
            if self._config.source_type == "lakehouse":
                df = self._connector.execute_query(f"DESCRIBE TABLE {table_name}")
                columns = []
                for _, row in df.iterrows():
                    col_name = row.get("col_name", row.iloc[0] if len(row) > 0 else "")
                    if not col_name or col_name.startswith("#"):
                        continue
                    columns.append(
                        {
                            "column_name": str(col_name).strip(),
                            "data_type": str(row.get("data_type", row.iloc[1] if len(row) > 1 else "")).strip(),
                            "nullable": True,
                            "comment": str(row.get("comment", row.iloc[2] if len(row) > 2 else "")).strip(),
                        }
                    )
                return columns
            else:
                df = self._connector.execute_query(
                    f"""
                    SELECT
                        COLUMN_NAME,
                        DATA_TYPE,
                        IS_NULLABLE,
                        COLUMN_DEFAULT
                    FROM INFORMATION_SCHEMA.COLUMNS
                    WHERE TABLE_NAME = '{table_name}'
                    ORDER BY ORDINAL_POSITION
                    """
                )
                return [
                    {
                        "column_name": row["COLUMN_NAME"],
                        "data_type": row["DATA_TYPE"],
                        "nullable": row["IS_NULLABLE"] == "YES",
                        "comment": "",
                    }
                    for _, row in df.iterrows()
                ]
        except Exception as exc:
            logger.warning("describe_table('%s') failed: %s", table_name, exc)
            return []

    def get_sample_values(
        self,
        table_name: str,
        column_name: str,
        n: int | None = None,
    ) -> list[Any]:
        """Retrieve distinct non-null sample values from a column.

        Args:
            table_name: Source table.
            column_name: Column to sample.
            n: Number of samples (defaults to config.max_sample_values).

        Returns:
            List of up to *n* representative values.
        """
        limit = n if n is not None else self._config.max_sample_values
        try:
            df = self._connector.execute_query(
                f"SELECT DISTINCT `{column_name}` "
                f"FROM {table_name} "
                f"WHERE `{column_name}` IS NOT NULL "
                f"LIMIT {limit}"
            )
            return df.iloc[:, 0].tolist()
        except Exception as exc:
            logger.debug(
                "get_sample_values('%s', '%s') failed: %s", table_name, column_name, exc
            )
            return []

    def get_table_stats(self, table_name: str) -> dict[str, Any]:
        """Return basic statistics for a table.

        Args:
            table_name: Target table.

        Returns:
            Dict with keys: row_count, column_count.
        """
        try:
            count_df = self._connector.execute_query(
                f"SELECT COUNT(*) AS cnt FROM {table_name}"
            )
            row_count = int(count_df.iloc[0, 0])
        except Exception:
            row_count = -1

        columns = self.describe_table(table_name)
        return {"row_count": row_count, "column_count": len(columns)}

    def format_schema_for_prompt(self, table_name: str) -> str:
        """Format a table's schema as a GPT-4o-friendly context string.

        Args:
            table_name: Table to format.

        Returns:
            Multi-line string describing columns, types, and sample values.
        """
        columns = self.describe_table(table_name)
        if not columns:
            return f"Table: {table_name}\n  (schema unavailable)\n"

        lines: list[str] = [f"Table: {table_name}"]
        lines.append(f"  Columns ({len(columns)} total):")

        for col in columns:
            samples = self.get_sample_values(table_name, col["column_name"])
            sample_str = ", ".join(str(s) for s in samples[:5]) if samples else "N/A"
            nullable_marker = "NULL" if col["nullable"] else "NOT NULL"
            comment = f" -- {col['comment']}" if col["comment"] and col["comment"] != "None" else ""
            lines.append(
                f"    - {col['column_name']} ({col['data_type']}, {nullable_marker})"
                f"{comment}  [samples: {sample_str}]"
            )

        stats = self.get_table_stats(table_name)
        lines.append(f"  Row count: ~{stats['row_count']:,}")
        lines.append("")
        return "\n".join(lines)
