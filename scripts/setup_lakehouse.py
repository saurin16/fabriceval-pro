"""
setup_lakehouse.py
==================
One-shot bootstrap script for the FabricEval Pro Lakehouse.

Steps performed:
  1. check_sdk_compatibility() — validates Python / dependency versions
  2. Load configuration from .env
  3. Connect to Fabric via FabricConnector
  4. Read scripts/delta_ddl.sql and execute each CREATE TABLE statement
  5. Validate each table is readable (SELECT COUNT(*))
  6. Print a colour-coded success / failure summary

Usage
-----
    python scripts/setup_lakehouse.py [--dry-run] [--env-file PATH]

Options
-------
    --dry-run       Print the DDL statements without executing them.
    --env-file      Path to a .env file (default: .env in repo root).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the repo root is on sys.path so we can import fabriceval
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from fabriceval.compat import check_sdk_compatibility
from fabriceval.config import FabricEvalConfig
from fabriceval.connectors.fabric_connector import FabricConnector

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("setup_lakehouse")

# ---------------------------------------------------------------------------
# ANSI colours (graceful fallback on Windows without ANSI support)
# ---------------------------------------------------------------------------
_USE_COLOUR = sys.stdout.isatty() and os.name != "nt"
GREEN = "\033[92m" if _USE_COLOUR else ""
RED = "\033[91m" if _USE_COLOUR else ""
YELLOW = "\033[93m" if _USE_COLOUR else ""
RESET = "\033[0m" if _USE_COLOUR else ""

DDL_PATH = REPO_ROOT / "scripts" / "delta_ddl.sql"

# Tables we expect to exist after running the DDL
EXPECTED_TABLES = [
    "fabriceval_benchmark_questions",
    "fabriceval_ground_truth",
    "fabriceval_evaluation_runs",
    "fabriceval_evaluation_results",
    "fabriceval_agent_traces",
    "fabriceval_quality_metrics",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap the FabricEval Pro Lakehouse Delta tables.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Examples
            --------
            # Normal run (executes DDL):
                python scripts/setup_lakehouse.py

            # Dry run (prints DDL only):
                python scripts/setup_lakehouse.py --dry-run

            # Use a custom .env file:
                python scripts/setup_lakehouse.py --env-file /path/to/prod.env
            """
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print DDL statements without executing them.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / ".env",
        help="Path to the .env file (default: <repo-root>/.env).",
    )
    return parser.parse_args()


def _load_ddl_statements(path: Path) -> list[str]:
    """Read the SQL file and split on semicolons, discarding empty/comment-only chunks."""
    raw = path.read_text(encoding="utf-8")
    statements: list[str] = []
    for chunk in raw.split(";"):
        cleaned = chunk.strip()
        # Skip purely blank or comment-only blocks
        lines = [ln for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("--")]
        if lines:
            statements.append(cleaned)
    return statements


def _validate_tables(connector: FabricConnector) -> dict[str, bool]:
    """Run SELECT COUNT(*) on each expected table and return name → success mapping."""
    results: dict[str, bool] = {}
    for table in EXPECTED_TABLES:
        try:
            df = connector.execute_query(f"SELECT COUNT(*) AS cnt FROM {table}")
            count = int(df["cnt"].iloc[0]) if not df.empty else 0
            log.info("  %s%-45s%s  row_count=%d", GREEN, table, RESET, count)
            results[table] = True
        except Exception as exc:  # noqa: BLE001
            log.error("  %s%-45s%s  FAILED: %s", RED, table, RESET, exc)
            results[table] = False
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:  # noqa: C901
    args = _parse_args()

    print(f"\n{'=' * 60}")
    print("  FabricEval Pro — Lakehouse Setup")
    print(f"{'=' * 60}\n")

    # ------------------------------------------------------------------
    # Step 1: SDK compatibility check
    # ------------------------------------------------------------------
    log.info("Step 1/5  Checking SDK compatibility ...")
    try:
        check_sdk_compatibility()
        log.info("  %sDependencies look good.%s", GREEN, RESET)
    except Exception as exc:
        log.error("  %sCompatibility check failed: %s%s", RED, exc, RESET)
        return 1

    # ------------------------------------------------------------------
    # Step 2: Load .env and build config
    # ------------------------------------------------------------------
    log.info("Step 2/5  Loading configuration from %s ...", args.env_file)
    if not args.env_file.exists():
        log.warning(
            "  %s.env file not found at %s — relying on shell environment.%s",
            YELLOW,
            args.env_file,
            RESET,
        )
    else:
        load_dotenv(args.env_file, override=True)

    try:
        config = FabricEvalConfig.from_env()
        log.info("  Workspace ID : %s", config.workspace_id or "(not set)")
        log.info("  Lakehouse    : %s", config.lakehouse_name or "(not set)")
        log.info("  Source type  : %s", config.source_type)
    except Exception as exc:
        log.error("  %sFailed to build FabricEvalConfig: %s%s", RED, exc, RESET)
        return 1

    # ------------------------------------------------------------------
    # Step 3: Connect
    # ------------------------------------------------------------------
    log.info("Step 3/5  Connecting to Fabric (%s) ...", config.source_type)
    connector = FabricConnector(config=config, source_type=config.source_type)
    try:
        connector.connect()
        log.info("  %sConnected.%s", GREEN, RESET)
    except Exception as exc:
        log.error("  %sConnection failed: %s%s", RED, exc, RESET)
        return 1

    # ------------------------------------------------------------------
    # Step 4: Read DDL and execute
    # ------------------------------------------------------------------
    log.info("Step 4/5  Reading DDL from %s ...", DDL_PATH)
    if not DDL_PATH.exists():
        log.error("  %sDDL file not found: %s%s", RED, DDL_PATH, RESET)
        connector.disconnect()
        return 1

    statements = _load_ddl_statements(DDL_PATH)
    log.info("  Found %d CREATE TABLE statement(s).", len(statements))

    if args.dry_run:
        log.info("  %s[DRY RUN] Printing statements only — nothing will be executed.%s", YELLOW, RESET)
        for i, stmt in enumerate(statements, start=1):
            print(f"\n-- Statement {i} --\n{stmt};\n")
        connector.disconnect()
        return 0

    failed_ddl: list[str] = []
    for i, stmt in enumerate(statements, start=1):
        # Extract table name for logging (best-effort)
        table_hint = ""
        for line in stmt.splitlines():
            if "CREATE TABLE" in line.upper():
                parts = line.split()
                if len(parts) >= 4:
                    table_hint = parts[3]
                break

        log.info("  Executing statement %d/%d  %s...", i, len(statements), table_hint)
        try:
            connector.execute_ddl(stmt)
        except Exception as exc:  # noqa: BLE001
            log.error("    %sFailed: %s%s", RED, exc, RESET)
            failed_ddl.append(table_hint or f"statement_{i}")

    if failed_ddl:
        log.error(
            "  %s%d DDL statement(s) failed: %s%s",
            RED,
            len(failed_ddl),
            ", ".join(failed_ddl),
            RESET,
        )

    # ------------------------------------------------------------------
    # Step 5: Validate
    # ------------------------------------------------------------------
    log.info("Step 5/5  Validating tables ...")
    t0 = time.perf_counter()
    validation = _validate_tables(connector)
    elapsed = time.perf_counter() - t0

    connector.disconnect()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    ok = [t for t, v in validation.items() if v]
    bad = [t for t, v in validation.items() if not v]

    print(f"\n{'=' * 60}")
    print(f"  Setup Summary  ({elapsed:.1f}s)")
    print(f"{'=' * 60}")
    print(f"  DDL failures   : {len(failed_ddl)}")
    print(f"  Tables OK      : {len(ok)}/{len(EXPECTED_TABLES)}")
    if bad:
        for t in bad:
            print(f"    {RED}FAIL{RESET}  {t}")
    print(f"{'=' * 60}\n")

    return 0 if (not failed_ddl and not bad) else 1


if __name__ == "__main__":
    sys.exit(main())
