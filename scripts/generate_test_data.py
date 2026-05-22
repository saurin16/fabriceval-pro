"""
generate_test_data.py
=====================
Inserts 10 sample benchmark questions and paired ground-truth records
into the FabricEval Pro Lakehouse for development and smoke-testing.

The sample data covers a fictional "sales" schema with three tables:
  - orders   (order_id, customer_id, product_id, quantity, unit_price,
               order_date, status, region)
  - products (product_id, name, category, cost_price, list_price, sku)
  - customers(customer_id, name, segment, country, signup_date)

Usage
-----
    python scripts/generate_test_data.py [--env-file PATH] [--dry-run]
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from fabriceval.config import FabricEvalConfig
from fabriceval.connectors.delta_writer import DeltaWriter
from fabriceval.connectors.fabric_connector import FabricConnector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("generate_test_data")

NOW = datetime.now(tz=timezone.utc)

# ---------------------------------------------------------------------------
# Sample data definition
# ---------------------------------------------------------------------------

# Each entry: question fields + answer fields (merged for readability here,
# split into two tables on write).
SAMPLE_RECORDS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------ #
    # 1. Simple aggregation — total revenue
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "What is the total revenue from all completed orders?",
        "category": "aggregation",
        "difficulty": "easy",
        "expected_answer": "4823150.00",
        "answer_type": "scalar",
        "numeric_value": 4_823_150.00,
        "unit": "USD",
        "source_table": "orders",
        "expected_sql": (
            "SELECT ROUND(SUM(quantity * unit_price), 2) AS total_revenue "
            "FROM orders WHERE status = 'completed'"
        ),
    },
    # ------------------------------------------------------------------ #
    # 2. Filter — high-value orders
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "How many orders have a total value greater than $10,000?",
        "category": "filter",
        "difficulty": "easy",
        "expected_answer": "237",
        "answer_type": "scalar",
        "numeric_value": 237.0,
        "unit": "orders",
        "source_table": "orders",
        "expected_sql": (
            "SELECT COUNT(*) AS order_count "
            "FROM orders WHERE quantity * unit_price > 10000"
        ),
    },
    # ------------------------------------------------------------------ #
    # 3. Join — top product name
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "Which product generated the highest total sales revenue?",
        "category": "join",
        "difficulty": "medium",
        "expected_answer": "Enterprise SSD 2TB",
        "answer_type": "scalar",
        "numeric_value": None,
        "unit": None,
        "source_table": "orders, products",
        "expected_sql": (
            "SELECT p.name, SUM(o.quantity * o.unit_price) AS revenue "
            "FROM orders o JOIN products p ON o.product_id = p.product_id "
            "GROUP BY p.name ORDER BY revenue DESC LIMIT 1"
        ),
    },
    # ------------------------------------------------------------------ #
    # 4. Trend — monthly growth
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "What was the month-over-month revenue growth rate in Q3 2024?",
        "category": "trend",
        "difficulty": "hard",
        "expected_answer": "8.3%",
        "answer_type": "scalar",
        "numeric_value": 8.3,
        "unit": "percent",
        "source_table": "orders",
        "expected_sql": (
            "WITH monthly AS ("
            "  SELECT DATE_TRUNC('month', order_date) AS month, "
            "         SUM(quantity * unit_price) AS revenue "
            "  FROM orders "
            "  WHERE order_date BETWEEN '2024-07-01' AND '2024-09-30' "
            "  GROUP BY 1"
            ") "
            "SELECT AVG((revenue - LAG(revenue) OVER (ORDER BY month)) "
            "           / LAG(revenue) OVER (ORDER BY month) * 100) AS avg_mom_growth "
            "FROM monthly"
        ),
    },
    # ------------------------------------------------------------------ #
    # 5. Ranking — top 3 customers
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "Who are the top 3 customers by total order value?",
        "category": "ranking",
        "difficulty": "medium",
        "expected_answer": "Acme Corp, GlobalTech Inc, Meridian Partners",
        "answer_type": "list",
        "numeric_value": None,
        "unit": None,
        "source_table": "orders, customers",
        "expected_sql": (
            "SELECT c.name, SUM(o.quantity * o.unit_price) AS total_spend "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "GROUP BY c.name ORDER BY total_spend DESC LIMIT 3"
        ),
    },
    # ------------------------------------------------------------------ #
    # 6. Aggregation — average order size by region
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "What is the average order value for the EMEA region?",
        "category": "aggregation",
        "difficulty": "easy",
        "expected_answer": "3412.75",
        "answer_type": "scalar",
        "numeric_value": 3_412.75,
        "unit": "USD",
        "source_table": "orders",
        "expected_sql": (
            "SELECT ROUND(AVG(quantity * unit_price), 2) AS avg_order_value "
            "FROM orders WHERE region = 'EMEA'"
        ),
    },
    # ------------------------------------------------------------------ #
    # 7. Filter + aggregation — cancelled orders loss
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "What is the total revenue lost due to cancelled orders in 2024?",
        "category": "filter",
        "difficulty": "medium",
        "expected_answer": "512890.00",
        "answer_type": "scalar",
        "numeric_value": 512_890.00,
        "unit": "USD",
        "source_table": "orders",
        "expected_sql": (
            "SELECT ROUND(SUM(quantity * unit_price), 2) AS lost_revenue "
            "FROM orders "
            "WHERE status = 'cancelled' AND YEAR(order_date) = 2024"
        ),
    },
    # ------------------------------------------------------------------ #
    # 8. Join — cross-sell opportunity
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": (
            "How many customers bought from both the 'Storage' and 'Networking' "
            "product categories?"
        ),
        "category": "join",
        "difficulty": "hard",
        "expected_answer": "84",
        "answer_type": "scalar",
        "numeric_value": 84.0,
        "unit": "customers",
        "source_table": "orders, products, customers",
        "expected_sql": (
            "SELECT COUNT(DISTINCT o1.customer_id) "
            "FROM orders o1 "
            "JOIN products p1 ON o1.product_id = p1.product_id AND p1.category = 'Storage' "
            "JOIN orders o2 ON o1.customer_id = o2.customer_id "
            "JOIN products p2 ON o2.product_id = p2.product_id AND p2.category = 'Networking'"
        ),
    },
    # ------------------------------------------------------------------ #
    # 9. Trend — year-over-year
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "How did total order volume change from 2023 to 2024?",
        "category": "trend",
        "difficulty": "medium",
        "expected_answer": "Increased by 18.7% (from 12,450 to 14,778 orders)",
        "answer_type": "narrative",
        "numeric_value": 18.7,
        "unit": "percent",
        "source_table": "orders",
        "expected_sql": (
            "SELECT "
            "  SUM(CASE WHEN YEAR(order_date)=2023 THEN 1 ELSE 0 END) AS orders_2023, "
            "  SUM(CASE WHEN YEAR(order_date)=2024 THEN 1 ELSE 0 END) AS orders_2024 "
            "FROM orders"
        ),
    },
    # ------------------------------------------------------------------ #
    # 10. Ranking — worst performing product
    # ------------------------------------------------------------------ #
    {
        "question_id": str(uuid.uuid4()),
        "question_text": "Which product category has the lowest profit margin?",
        "category": "ranking",
        "difficulty": "hard",
        "expected_answer": "Accessories",
        "answer_type": "scalar",
        "numeric_value": None,
        "unit": None,
        "source_table": "orders, products",
        "expected_sql": (
            "SELECT p.category, "
            "       ROUND(AVG((o.unit_price - p.cost_price) / o.unit_price * 100), 2) AS margin_pct "
            "FROM orders o JOIN products p ON o.product_id = p.product_id "
            "GROUP BY p.category ORDER BY margin_pct ASC LIMIT 1"
        ),
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_questions_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract question-table columns from the unified sample record dicts."""
    rows = []
    for r in records:
        rows.append(
            {
                "question_id": r["question_id"],
                "space_id": "dev-test",
                "question_text": r["question_text"],
                "category": r["category"],
                "difficulty": r["difficulty"],
                "tags": [r["category"], r["difficulty"]],
                "created_by": "generate_test_data.py",
                "created_at": NOW,
                "updated_at": NOW,
                "version": 1,
                "is_active": True,
            }
        )
    return rows


def _build_ground_truth_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract ground_truth-table columns from the unified sample record dicts."""
    rows = []
    for r in records:
        rows.append(
            {
                "ground_truth_id": str(uuid.uuid4()),
                "question_id": r["question_id"],
                "expected_answer": r["expected_answer"],
                "expected_sql": r.get("expected_sql"),
                "answer_type": r.get("answer_type", "scalar"),
                "numeric_value": r.get("numeric_value"),
                "unit": r.get("unit"),
                "source_table": r.get("source_table"),
                "notes": "Auto-generated sample record for dev/test.",
                "created_by": "generate_test_data.py",
                "created_at": NOW,
                "updated_at": NOW,
                "version": 1,
                "is_active": True,
            }
        )
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Insert sample benchmark data into the FabricEval Pro Lakehouse.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / ".env",
        help="Path to .env file (default: <repo-root>/.env).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the records that would be inserted without writing anything.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    args = _parse_args()

    print(f"\n{'=' * 60}")
    print("  FabricEval Pro — Generate Test Data")
    print(f"{'=' * 60}\n")

    # ------------------------------------------------------------------
    # Load config
    # ------------------------------------------------------------------
    log.info("Loading configuration from %s ...", args.env_file)
    if args.env_file.exists():
        load_dotenv(args.env_file, override=True)
    else:
        log.warning(".env not found at %s — relying on environment variables.", args.env_file)

    config = FabricEvalConfig.from_env()

    # ------------------------------------------------------------------
    # Build rows
    # ------------------------------------------------------------------
    question_rows = _build_questions_rows(SAMPLE_RECORDS)
    gt_rows = _build_ground_truth_rows(SAMPLE_RECORDS)

    if args.dry_run:
        log.info("[DRY RUN] Would insert %d questions and %d ground-truth records.", len(question_rows), len(gt_rows))
        for i, (q, gt) in enumerate(zip(question_rows, gt_rows), start=1):
            print(f"\n--- Record {i} ---")
            print(f"  Question  : {q['question_text'][:80]}")
            print(f"  Category  : {q['category']}  |  Difficulty: {q['difficulty']}")
            print(f"  Answer    : {gt['expected_answer']}")
            print(f"  SQL       : {(gt['expected_sql'] or '')[:80]}")
        return 0

    # ------------------------------------------------------------------
    # Connect and write
    # ------------------------------------------------------------------
    log.info("Connecting to Fabric (%s) ...", config.source_type)
    connector = FabricConnector(config=config, source_type=config.source_type)
    connector.connect()

    writer = DeltaWriter(connector=connector)

    errors: list[str] = []

    log.info("Writing %d benchmark_questions records ...", len(question_rows))
    try:
        writer.write_rows(
            table_name="fabriceval_benchmark_questions",
            rows=question_rows,
            mode="append",
        )
        log.info("  benchmark_questions — OK")
    except Exception as exc:  # noqa: BLE001
        log.error("  benchmark_questions — FAILED: %s", exc)
        errors.append("benchmark_questions")

    log.info("Writing %d ground_truth records ...", len(gt_rows))
    try:
        writer.write_rows(
            table_name="fabriceval_ground_truth",
            rows=gt_rows,
            mode="append",
        )
        log.info("  ground_truth — OK")
    except Exception as exc:  # noqa: BLE001
        log.error("  ground_truth — FAILED: %s", exc)
        errors.append("ground_truth")

    connector.disconnect()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"  Test Data Summary")
    print(f"{'=' * 60}")
    print(f"  Questions inserted : {len(question_rows) if 'benchmark_questions' not in errors else 0}")
    print(f"  Ground truths      : {len(gt_rows) if 'ground_truth' not in errors else 0}")
    if errors:
        print(f"  Failures           : {', '.join(errors)}")
    else:
        print("  Status             : ALL OK")
    print(f"{'=' * 60}\n")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
