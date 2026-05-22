"""ReviewQueue — SME human-in-the-loop review of generated ground truth."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from fabriceval.lakehouse.delta_writer import DeltaWriter

if TYPE_CHECKING:
    from fabriceval.ground_truth.generator import GeneratedQuestion

logger = logging.getLogger(__name__)

_SEP = "─" * 72


class ReviewQueue:
    """Surface pending ground truth candidates for SME review.

    Reviewers can **approve** (providing expected SQL + answer), **reject**
    (removing the question), or **promote** an existing agent answer as the
    new ground truth (analogous to Genie's "Update ground truth" button).
    """

    def get_pending(self, writer: DeltaWriter) -> list[dict[str, Any]]:
        """Fetch unreviewed questions from the benchmark_questions Delta table.

        Args:
            writer: :class:`~fabriceval.lakehouse.delta_writer.DeltaWriter`
                whose connector is used for the query.

        Returns:
            List of question dicts where ``is_active`` is ``False`` or ``NULL``.
        """
        table = writer._get_table_name("benchmark_questions")
        try:
            df = writer._connector.execute_query(
                f"SELECT * FROM {table} WHERE is_active = FALSE OR is_active IS NULL LIMIT 100"
            )
            return df.to_dict(orient="records")
        except Exception as exc:
            logger.warning("get_pending failed: %s", exc)
            return []

    def approve(
        self,
        question_id: str,
        expected_sql: str,
        expected_answer_text: str,
        writer: DeltaWriter,
    ) -> None:
        """Approve a candidate and write it to the ground_truth table.

        Marks ``benchmark_questions.is_active = True`` and inserts a
        ``ground_truth`` record with the SME-provided SQL and answer.

        Args:
            question_id: ID of the question to approve.
            expected_sql: Verified SQL that produces the correct answer.
            expected_answer_text: Human-readable expected answer.
            writer: DeltaWriter for all Delta operations.
        """
        import pandas as pd

        # Mark question active
        table_bq = writer._get_table_name("benchmark_questions")
        try:
            existing_df = writer._connector.execute_query(
                f"SELECT * FROM {table_bq} WHERE question_id = '{question_id}' LIMIT 1"
            )
            if existing_df.empty:
                logger.warning("Question '%s' not found; skipping approval", question_id)
                return
            row = existing_df.iloc[0].to_dict()
            row["is_active"] = True
            writer._connector.write_delta_table(pd.DataFrame([row]), table_bq, mode="append")
        except Exception as exc:
            logger.warning("Could not update benchmark_questions for %s: %s", question_id, exc)

        # Write ground truth record
        writer.write_ground_truth(
            {
                "truth_id": str(uuid.uuid4()),
                "question_id": question_id,
                "expected_answer_text": expected_answer_text,
                "expected_sql": expected_sql,
                "expected_result_hash": "",
                "tolerance_pct": 0.05,
                "scoring_strategy": "ensemble",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "created_by": "sme-review",
                "version": 1,
            }
        )
        logger.info("Approved question_id=%s", question_id)

    def reject(self, question_id: str, writer: DeltaWriter) -> None:
        """Remove a question from the benchmark by deleting it from Delta.

        Because Delta Lake append-only mode doesn't support physical deletes
        without VACUUM, this marks ``is_active = False`` and sets
        ``created_by = 'rejected'`` so downstream queries exclude it.

        Args:
            question_id: ID of the question to reject.
            writer: DeltaWriter for Delta operations.
        """
        import pandas as pd

        table_bq = writer._get_table_name("benchmark_questions")
        rejected_row = {
            "question_id": question_id,
            "is_active": False,
            "created_by": "rejected",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "question_text": "",
            "category": "",
            "difficulty": "",
            "version": 0,
        }
        try:
            writer._connector.write_delta_table(
                pd.DataFrame([rejected_row]), table_bq, mode="append"
            )
            logger.info("Rejected question_id=%s", question_id)
        except Exception as exc:
            logger.warning("Failed to persist rejection for %s: %s", question_id, exc)

    def promote_agent_answer(self, result_id: str, writer: DeltaWriter) -> None:
        """Promote a past agent answer as new ground truth.

        Reads the ``evaluation_results`` record for *result_id* and writes its
        ``generated_sql`` and ``agent_response_text`` as a new ground truth
        entry.  This mirrors Genie's "Update ground truth" workflow.

        Args:
            result_id: ID from ``evaluation_results`` to promote.
            writer: DeltaWriter for Delta operations.
        """
        table_er = writer._get_table_name("evaluation_results")
        try:
            df = writer._connector.execute_query(
                f"SELECT * FROM {table_er} WHERE result_id = '{result_id}' LIMIT 1"
            )
            if df.empty:
                raise ValueError(
                    f"No evaluation_result found for result_id='{result_id}'"
                )
        except Exception as exc:
            raise RuntimeError(
                f"promote_agent_answer: failed to load result '{result_id}': {exc}"
            ) from exc

        row = df.iloc[0].to_dict()
        question_id = str(row.get("question_id", ""))
        expected_sql = str(row.get("generated_sql", ""))
        expected_answer = str(row.get("agent_response_text", ""))

        writer.write_ground_truth(
            {
                "truth_id": str(uuid.uuid4()),
                "question_id": question_id,
                "expected_answer_text": expected_answer,
                "expected_sql": expected_sql,
                "expected_result_hash": "",
                "tolerance_pct": 0.05,
                "scoring_strategy": "ensemble",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "created_by": f"promoted:result_id={result_id}",
                "version": 1,
            }
        )
        logger.info(
            "Promoted agent answer from result_id=%s as ground truth for question_id=%s",
            result_id,
            question_id,
        )

    def display_item(self, item: dict[str, Any]) -> None:
        """Pretty-print a question candidate for terminal review."""
        print(_SEP)
        print(f"Question ID : {item.get('question_id', 'N/A')}")
        print(f"Category    : {item.get('category', 'N/A')}")
        print(f"Difficulty  : {item.get('difficulty', 'N/A')}")
        print(f"Confidence  : {item.get('confidence', 'N/A')}")
        print()
        print("QUESTION:")
        print(f"  {item.get('question_text', '(none)')}")
        print()
        print("DRAFT SQL:")
        for line in str(item.get("draft_sql", "(none)")).strip().split("\n"):
            print(f"  {line}")
        print(_SEP)

    def run_interactive_loop(self, writer: DeltaWriter, limit: int = 50) -> dict[str, int]:
        """Run an interactive terminal review session.

        Args:
            writer: DeltaWriter providing both connector and write methods.
            limit: Maximum questions to review in one session.

        Returns:
            Dict with counts: ``{approved, rejected, skipped, total}``.
        """
        pending = self.get_pending(writer)[:limit]
        if not pending:
            print("No pending questions to review.")
            return {"approved": 0, "rejected": 0, "skipped": 0, "total": 0}

        stats = {"approved": 0, "rejected": 0, "skipped": 0, "total": len(pending)}
        print(f"\nReview session: {len(pending)} item(s). Commands: [a]pprove [r]eject [s]kip [q]uit\n")

        for idx, item in enumerate(pending, start=1):
            print(f"\nItem {idx}/{len(pending)}")
            self.display_item(item)
            while True:
                try:
                    choice = input("Action [a/r/s/q]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\nSession interrupted.")
                    return stats
                if choice == "a":
                    expected_sql = input("  Expected SQL: ").strip()
                    expected_answer = input("  Expected answer text: ").strip()
                    self.approve(item["question_id"], expected_sql, expected_answer, writer)
                    stats["approved"] += 1
                    print(f"  ✓ Approved {item['question_id']}")
                    break
                elif choice == "r":
                    self.reject(item["question_id"], writer)
                    stats["rejected"] += 1
                    print(f"  ✗ Rejected {item['question_id']}")
                    break
                elif choice in ("s", ""):
                    stats["skipped"] += 1
                    break
                elif choice == "q":
                    stats["skipped"] += len(pending) - idx
                    self._print_summary(stats)
                    return stats
                else:
                    print("  Invalid. Use a, r, s, or q.")

        self._print_summary(stats)
        return stats

    @staticmethod
    def _print_summary(stats: dict[str, int]) -> None:
        print(f"\n{_SEP}\nApproved: {stats['approved']}  Rejected: {stats['rejected']}  "
              f"Skipped: {stats['skipped']}  Total: {stats['total']}\n{_SEP}")
