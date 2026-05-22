"""
Integration tests for FabricConnector.

These tests require a live Microsoft Fabric workspace with:
  - A Lakehouse named as configured in FABRIC_LAKEHOUSE_NAME
  - A Warehouse with a valid FABRIC_WAREHOUSE_CONNECTION_STRING
  - The fabriceval Delta tables created via scripts/delta_ddl.sql
  - Valid Azure credentials (az login or a service principal in .env)

Run with:
    pytest tests/integration/ --run-integration

All tests in this module are skipped by default unless --run-integration is supplied.
"""

from __future__ import annotations

import pandas as pd
import pytest

# Guard expensive imports — skip whole module if neither Spark nor ODBC is present
pyspark = pytest.importorskip("pyspark", reason="pyspark is not installed")
pyodbc = pytest.importorskip("pyodbc", reason="pyodbc is not installed")

from fabriceval.config import FabricEvalConfig
from fabriceval.connectors.fabric_connector import FabricConnector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def config() -> FabricEvalConfig:
    """Load configuration from the environment / .env file."""
    return FabricEvalConfig.from_env()


@pytest.fixture(scope="module")
def lakehouse_connector(config: FabricEvalConfig) -> FabricConnector:
    """Return a FabricConnector configured for Lakehouse (Delta/Spark) access."""
    connector = FabricConnector(config=config, source_type="lakehouse")
    connector.connect()
    yield connector
    connector.disconnect()


@pytest.fixture(scope="module")
def warehouse_connector(config: FabricEvalConfig) -> FabricConnector:
    """Return a FabricConnector configured for Warehouse (SQL/ODBC) access."""
    connector = FabricConnector(config=config, source_type="warehouse")
    connector.connect()
    yield connector
    connector.disconnect()


# ---------------------------------------------------------------------------
# Lakehouse tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestLakehouseConnection:
    """Verify Lakehouse (Delta/Spark) connectivity."""

    def test_lakehouse_connection(self, lakehouse_connector: FabricConnector) -> None:
        """
        Requires: A running Spark session and a Fabric Lakehouse reachable
        from the environment (via FABRIC_WORKSPACE_ID and FABRIC_LAKEHOUSE_NAME).

        Assert that after calling connect(), is_connected returns True.
        """
        assert lakehouse_connector.is_connected, (
            "FabricConnector reports not connected after connect() was called. "
            "Check FABRIC_WORKSPACE_ID and FABRIC_LAKEHOUSE_NAME in .env."
        )

    def test_execute_query_returns_dataframe(self, lakehouse_connector: FabricConnector) -> None:
        """
        Requires: A connected Lakehouse Spark session.

        Execute a trivial SELECT statement and confirm the result is a DataFrame
        with at least one row and a column named 'test_col'.
        """
        df = lakehouse_connector.execute_query("SELECT 1 AS test_col")
        assert isinstance(df, (pd.DataFrame,)), (
            f"Expected a pandas DataFrame, got {type(df)}"
        )
        assert "test_col" in df.columns, "Column 'test_col' not found in result"
        assert len(df) >= 1, "Expected at least one row in result"

    def test_read_delta_table(self, lakehouse_connector: FabricConnector) -> None:
        """
        Requires: The fabriceval_benchmark_questions Delta table to exist
        (created via scripts/delta_ddl.sql).

        Read the table and assert the result is a non-empty DataFrame with the
        expected schema columns.
        """
        df = lakehouse_connector.read_delta_table("fabriceval_benchmark_questions")
        assert isinstance(df, (pd.DataFrame,)), (
            f"Expected a pandas DataFrame, got {type(df)}"
        )
        expected_columns = {"question_id", "question_text", "category", "difficulty"}
        missing = expected_columns - set(df.columns)
        assert not missing, f"Missing expected columns: {missing}"

    def test_write_delta_table(self, lakehouse_connector: FabricConnector) -> None:
        """
        Requires: Write permissions on the Lakehouse and a Delta table named
        fabriceval_integration_test_scratch (will be created if absent).

        Write a tiny 2-row DataFrame and immediately read it back to confirm
        the round-trip is successful.
        """
        test_df = pd.DataFrame(
            {
                "id": ["test-001", "test-002"],
                "value": ["alpha", "beta"],
            }
        )
        table_name = "fabriceval_integration_test_scratch"
        lakehouse_connector.write_delta_table(df=test_df, table_name=table_name, mode="overwrite")

        result = lakehouse_connector.read_delta_table(table_name)
        assert len(result) == 2, f"Expected 2 rows after write, got {len(result)}"
        assert set(result["id"].tolist()) == {"test-001", "test-002"}


# ---------------------------------------------------------------------------
# Warehouse tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestWarehouseConnection:
    """Verify Warehouse (SQL/ODBC) connectivity."""

    def test_warehouse_connection(self, warehouse_connector: FabricConnector) -> None:
        """
        Requires: A valid FABRIC_WAREHOUSE_CONNECTION_STRING in .env and
        the ODBC Driver 17 for SQL Server installed on the host.

        Assert that is_connected returns True after connect().
        """
        assert warehouse_connector.is_connected, (
            "FabricConnector reports not connected after connect() was called. "
            "Check FABRIC_WAREHOUSE_CONNECTION_STRING in .env and that "
            "ODBC Driver 17 for SQL Server is installed."
        )

    def test_warehouse_execute_query_returns_dataframe(
        self, warehouse_connector: FabricConnector
    ) -> None:
        """
        Requires: A connected Warehouse session.

        Execute a trivial SELECT and confirm the result is a DataFrame with
        at least one row and the expected column.
        """
        df = warehouse_connector.execute_query("SELECT 1 AS test_col")
        assert isinstance(df, pd.DataFrame), (
            f"Expected pandas DataFrame, got {type(df)}"
        )
        assert "test_col" in df.columns
        assert len(df) >= 1
