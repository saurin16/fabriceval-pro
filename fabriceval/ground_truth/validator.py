"""SQLValidator — execute candidate SQL and confirm rows are returned."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fabriceval.lakehouse.connector import FabricConnector

if TYPE_CHECKING:
    from fabriceval.ground_truth.generator import GeneratedQuestion

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Outcome of executing a candidate SQL statement."""

    is_valid: bool
    row_count: int
    error_msg: str
    execution_ms: float

    def __str__(self) -> str:
        status = "PASS" if self.is_valid else "FAIL"
        if self.is_valid:
            return f"[{status}] rows={self.row_count}  time={self.execution_ms:.1f}ms"
        return f"[{status}] {self.error_msg[:120]}"


class SQLValidator:
    """Execute candidate SQL statements and verify they return non-empty results.

    Accepts a :class:`~fabriceval.ground_truth.generator.GeneratedQuestion` so
    the caller does not need to unwrap the SQL manually.
    """

    def validate(
        self,
        question: "GeneratedQuestion",
        connector: FabricConnector,
    ) -> ValidationResult:
        """Execute *question.draft_sql* and return a :class:`ValidationResult`.

        Args:
            question: Generated question whose ``draft_sql`` will be executed.
            connector: Active :class:`~fabriceval.lakehouse.connector.FabricConnector`.

        Returns:
            :class:`ValidationResult` with ``is_valid``, ``row_count``, ``error_msg``,
            ``execution_ms``.
        """
        sql = question.draft_sql
        t0 = time.perf_counter()
        try:
            df = connector.execute_query(sql)
            elapsed = (time.perf_counter() - t0) * 1000
            row_count = len(df)
            if row_count == 0:
                return ValidationResult(
                    is_valid=False,
                    row_count=0,
                    error_msg="Query returned no rows.",
                    execution_ms=elapsed,
                )
            return ValidationResult(
                is_valid=True,
                row_count=row_count,
                error_msg="",
                execution_ms=elapsed,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            error_msg = str(exc)[:500]
            logger.warning(
                "SQL validation failed for question_id=%s: %s",
                question.question_id,
                error_msg,
            )
            return ValidationResult(
                is_valid=False,
                row_count=0,
                error_msg=error_msg,
                execution_ms=elapsed,
            )

    def validate_batch(
        self,
        questions: list["GeneratedQuestion"],
        connector: FabricConnector,
    ) -> list[ValidationResult]:
        """Validate a list of generated questions in sequence.

        Args:
            questions: Questions to validate.
            connector: Active connector.

        Returns:
            Corresponding list of :class:`ValidationResult` objects.
        """
        results: list[ValidationResult] = []
        for i, q in enumerate(questions, start=1):
            logger.debug("Validating %d/%d: %s", i, len(questions), q.question_id)
            results.append(self.validate(q, connector))
        passed = sum(1 for r in results if r.is_valid)
        logger.info("Batch validation: %d/%d passed", passed, len(questions))
        return results
