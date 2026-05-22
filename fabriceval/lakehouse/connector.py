"""FabricConnector — unified gateway to Lakehouse (Spark/Delta) and Warehouse (ODBC)."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

import pandas as pd

from fabriceval.config import FabricEvalConfig

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class FabricConnector:
    """Connect to Microsoft Fabric Lakehouse or Warehouse and execute queries.

    Supports two source types controlled by :attr:`~fabriceval.config.FabricEvalConfig.source_type`:

    * ``"lakehouse"`` — uses PySpark with Delta Lake support.  Auto-detects the
      Fabric runtime (``FABRIC_RUNTIME`` env-var) and reuses the existing Spark
      session; falls back to a local session for development.
    * ``"warehouse"`` — uses ``pyodbc`` / ``SQLAlchemy`` over the Fabric SQL
      endpoint.
    """

    def __init__(self, config: FabricEvalConfig) -> None:
        self._config = config
        self._spark: Any = None
        self._engine: Any = None
        self._connected: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Establish the connection appropriate for the configured source type.

        Raises:
            RuntimeError: If the required packages are not installed.
            ValueError: If warehouse connection string is missing.
        """
        if self._config.source_type == "lakehouse":
            self._connect_lakehouse()
        else:
            self._connect_warehouse()
        self._connected = True
        logger.info("FabricConnector connected (source_type=%s)", self._config.source_type)

    def execute_query(self, sql: str) -> pd.DataFrame:
        """Execute a SQL query and return results as a pandas DataFrame.

        Args:
            sql: SQL statement to execute.

        Returns:
            Query results as a pandas DataFrame.

        Raises:
            RuntimeError: If not connected.
        """
        self._require_connected()
        logger.debug("Executing query: %.200s", sql)
        try:
            if self._config.source_type == "lakehouse":
                return self._spark.sql(sql).toPandas()
            else:
                return pd.read_sql(sql, self._engine)
        except Exception as exc:
            raise RuntimeError(
                f"Query execution failed: {exc}\nSQL: {sql[:500]}"
            ) from exc

    def read_delta_table(self, table_name: str) -> pd.DataFrame:
        """Read a Delta table and return its contents as a pandas DataFrame.

        Args:
            table_name: Fully qualified or short table name.

        Returns:
            Table contents as a pandas DataFrame.
        """
        self._require_connected()
        try:
            if self._config.source_type == "lakehouse":
                df = self._spark.read.format("delta").table(table_name)
                return df.toPandas()
            else:
                return pd.read_sql_table(table_name, self._engine)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read Delta table '{table_name}': {exc}"
            ) from exc

    def write_delta_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        mode: str = "append",
    ) -> None:
        """Write a pandas DataFrame to a Delta table.

        Args:
            df: Data to write.
            table_name: Target table name.
            mode: Write mode — ``"append"`` (default) or ``"overwrite"``.
        """
        self._require_connected()
        if df.empty:
            logger.debug("Skipping write to '%s': empty DataFrame", table_name)
            return
        try:
            if self._config.source_type == "lakehouse":
                spark_df = self._spark.createDataFrame(df)
                (
                    spark_df.write.format("delta")
                    .mode(mode)
                    .saveAsTable(table_name)
                )
            else:
                df.to_sql(table_name, self._engine, if_exists="append", index=False)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to write to Delta table '{table_name}': {exc}"
            ) from exc

    def close(self) -> None:
        """Release the connection and any held resources."""
        if self._config.source_type == "warehouse" and self._engine is not None:
            try:
                self._engine.dispose()
            except Exception:
                pass
        # Spark sessions are shared; we intentionally do not stop them
        self._connected = False
        logger.info("FabricConnector closed")

    @property
    def is_connected(self) -> bool:
        """``True`` if the connector has an active connection."""
        return self._connected

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect_lakehouse(self) -> None:
        """Set up a Spark session for Lakehouse / Delta access."""
        try:
            from pyspark.sql import SparkSession
        except ImportError as exc:
            raise RuntimeError(
                "pyspark is required for source_type='lakehouse'. "
                "Install it with: pip install pyspark"
            ) from exc

        if "FABRIC_RUNTIME" in os.environ:
            # Inside a Microsoft Fabric notebook — reuse the active session
            try:
                self._spark = SparkSession.getActiveSession()
                if self._spark is None:
                    raise RuntimeError("No active Spark session found in Fabric runtime.")
                logger.info("Reusing existing Fabric Spark session")
            except Exception as exc:
                raise RuntimeError(
                    "Could not obtain the active Fabric Spark session. "
                    f"Ensure you are running inside a Fabric notebook. Details: {exc}"
                ) from exc
        else:
            # Local development — create a lightweight local session
            try:
                from delta import configure_spark_with_delta_pip

                builder = (
                    SparkSession.builder.master("local[*]")
                    .appName("fabriceval-dev")
                    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
                    .config(
                        "spark.sql.catalog.spark_catalog",
                        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
                    )
                )
                self._spark = configure_spark_with_delta_pip(builder).getOrCreate()
            except ImportError:
                # delta-spark not available; use plain SparkSession (no Delta)
                logger.warning(
                    "delta-spark not installed; Delta Lake features unavailable. "
                    "Install with: pip install delta-spark"
                )
                self._spark = (
                    SparkSession.builder.master("local[*]")
                    .appName("fabriceval-dev")
                    .getOrCreate()
                )
            self._spark.sparkContext.setLogLevel("ERROR")
            logger.info("Created local Spark session for development")

    def describe_table(self, table_name: str) -> dict:
        """Return column metadata and sample values for a table.

        Args:
            table_name: Table to inspect.

        Returns:
            ``{columns: [{name, type, nullable}], row_count: int, sample_values: {col: [vals]}}``
        """
        self._require_connected()
        columns: list[dict] = []
        row_count = -1
        sample_values: dict[str, list] = {}

        try:
            if self._config.source_type == "lakehouse":
                desc_df = self._spark.sql(f"DESCRIBE TABLE {table_name}").toPandas()
                for _, row in desc_df.iterrows():
                    col_name = str(row.iloc[0]).strip()
                    if not col_name or col_name.startswith("#"):
                        continue
                    columns.append(
                        {
                            "name": col_name,
                            "type": str(row.iloc[1]).strip() if len(row) > 1 else "string",
                            "nullable": True,
                        }
                    )
                try:
                    cnt = self._spark.sql(f"SELECT COUNT(*) AS cnt FROM {table_name}").collect()[0][0]
                    row_count = int(cnt)
                except Exception:
                    pass
            else:
                df = pd.read_sql(
                    f"SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE "
                    f"FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='{table_name}' "
                    f"ORDER BY ORDINAL_POSITION",
                    self._engine,
                )
                for _, row in df.iterrows():
                    columns.append(
                        {
                            "name": str(row["COLUMN_NAME"]),
                            "type": str(row["DATA_TYPE"]),
                            "nullable": str(row["IS_NULLABLE"]).upper() == "YES",
                        }
                    )
                try:
                    cnt_df = pd.read_sql(f"SELECT COUNT(*) AS cnt FROM {table_name}", self._engine)
                    row_count = int(cnt_df.iloc[0, 0])
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("describe_table('%s') failed: %s", table_name, exc)
            return {"columns": [], "row_count": -1, "sample_values": {}}

        # Sample distinct values for each column
        n = self._config.max_sample_values
        for col in columns[:20]:  # cap at 20 columns to avoid long schema scans
            try:
                sql = f"SELECT DISTINCT `{col['name']}` FROM {table_name} WHERE `{col['name']}` IS NOT NULL LIMIT {n}"
                if self._config.source_type == "lakehouse":
                    vals = [row[0] for row in self._spark.sql(sql).collect()]
                else:
                    vals = pd.read_sql(sql, self._engine).iloc[:, 0].tolist()
                sample_values[col["name"]] = vals
            except Exception:
                sample_values[col["name"]] = []

        return {"columns": columns, "row_count": row_count, "sample_values": sample_values}

    def list_tables(self) -> list[str]:
        """List all available tables in the connected data source.

        Returns:
            Sorted list of table names.
        """
        self._require_connected()
        try:
            if self._config.source_type == "lakehouse":
                tables = self._spark.catalog.listTables()
                return sorted(t.name for t in tables)
            else:
                df = pd.read_sql(
                    "SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
                    "WHERE TABLE_TYPE='BASE TABLE' ORDER BY TABLE_NAME",
                    self._engine,
                )
                return df.iloc[:, 0].tolist()
        except Exception as exc:
            logger.warning("list_tables failed: %s", exc)
            return []

    def _connect_warehouse(self) -> None:
        """Set up a SQLAlchemy engine for Warehouse / ODBC access."""
        conn_str = self._config.warehouse_connection_string
        if not conn_str:
            raise ValueError(
                "warehouse_connection_string must be set in FabricEvalConfig "
                "when source_type='warehouse'."
            )

        try:
            from sqlalchemy import create_engine, event, text
            from sqlalchemy.pool import NullPool
        except ImportError as exc:
            raise RuntimeError(
                "sqlalchemy is required for source_type='warehouse'. "
                "Install it with: pip install sqlalchemy"
            ) from exc

        try:
            import pyodbc  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "pyodbc is required for source_type='warehouse'. "
                "Install it with: pip install pyodbc"
            ) from exc

        connection_url = f"mssql+pyodbc:///?odbc_connect={conn_str}"
        try:
            self._engine = create_engine(
                connection_url,
                poolclass=NullPool,
                fast_executemany=True,
            )
            # Verify connection is reachable
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Connected to Fabric Warehouse via ODBC")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to connect to Fabric Warehouse. "
                f"Check fabric_warehouse_connection_string. Details: {exc}"
            ) from exc

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError(
                "FabricConnector is not connected. Call connect() first."
            )
