"""DeltaWriter — persist evaluation artefacts to Fabric Delta tables."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd

from fabriceval.config import FabricEvalConfig
from fabriceval.lakehouse.connector import FabricConnector

if TYPE_CHECKING:
    from fabriceval.ground_truth.generator import GeneratedQuestion
    from fabriceval.scoring.ensemble import ScoringResult

logger = logging.getLogger(__name__)


class DeltaWriter:
    """Write fabriceval artefacts to the corresponding Delta tables.

    All table names are prefixed with
    :attr:`~fabriceval.config.FabricEvalConfig.delta_table_prefix`.
    """

    def __init__(self, config: FabricEvalConfig, connector: FabricConnector) -> None:
        self._config = config
        self._connector = connector

    # ------------------------------------------------------------------
    # Public write methods
    # ------------------------------------------------------------------

    def write_question(self, question: "GeneratedQuestion") -> None:
        """Persist a :class:`~fabriceval.ground_truth.generator.GeneratedQuestion`
        to ``benchmark_questions``.

        Args:
            question: Generated question to store.  ``is_active`` defaults to
                ``False`` until an SME approves it via :class:`~fabriceval.ground_truth.reviewer.ReviewQueue`.
        """
        import json

        row = {
            "question_id": question.question_id,
            "space_id": self._config.fabric_workspace_id,
            "question_text": question.question_text,
            "category": question.category,
            "difficulty": question.difficulty,
            "created_by": "gpt4o-auto",
            "created_at": question.generated_at.isoformat(),
            "version": 1,
            "is_active": False,
            "table_names": json.dumps(question.table_names),
            "confidence": question.confidence,
        }
        self._write_row("benchmark_questions", row)

    def write_ground_truth(self, truth: dict[str, Any]) -> None:
        """Write ground truth record to ``ground_truth`` table.

        Args:
            truth: Dict matching the ground_truth schema.
        """
        row = {
            "truth_id": truth.get("truth_id", _new_id()),
            "question_id": truth["question_id"],
            "expected_answer_text": truth.get("expected_answer_text", ""),
            "expected_sql": truth.get("expected_sql", ""),
            "expected_result_hash": truth.get("expected_result_hash", ""),
            "tolerance_pct": truth.get("tolerance_pct", self._config.default_numeric_tolerance_pct),
            "scoring_strategy": truth.get("scoring_strategy", "ensemble"),
            "created_at": truth.get("created_at", _now_iso()),
            "created_by": truth.get("created_by", "fabriceval"),
            "version": truth.get("version", 1),
        }
        self._write_row("ground_truth", row)

    def write_eval_run(self, run: dict[str, Any]) -> None:
        """Write an evaluation run record to ``evaluation_runs``.

        Args:
            run: Dict matching the evaluation_runs schema.
        """
        row = {
            "run_id": run.get("run_id", _new_id()),
            "space_id": run.get("space_id", self._config.fabric_workspace_id),
            "agent_version": run.get("agent_version", "unknown"),
            "triggered_by": run.get("triggered_by", ""),
            "trigger_type": run.get("trigger_type", "manual"),
            "started_at": run.get("started_at", _now_iso()),
            "completed_at": run.get("completed_at", None),
            "status": run.get("status", "running"),
        }
        self._write_row("evaluation_runs", row)

    def write_result(self, result: "ScoringResult") -> None:
        """Persist a :class:`~fabriceval.scoring.ensemble.ScoringResult` to ``evaluation_results``.

        Args:
            result: Completed scoring result.
        """
        row = {
            "result_id": result.result_id,
            "run_id": result.run_id,
            "question_id": result.question_id,
            "verdict": result.verdict,
            "score_llm": result.score_llm,
            "score_exact": result.score_exact,
            "score_numeric": result.score_numeric,
            "score_sql": result.score_sql,
            "score_semantic": result.score_semantic,
            "ensemble_score": result.ensemble_score,
            "primary_scorer": result.primary_scorer,
            "generated_sql": result.generated_sql,
            "agent_response_text": result.agent_response_text,
            "latency_ms": result.latency_ms,
            "token_count": result.token_count,
        }
        self._write_row("evaluation_results", row)

    def write_trace(self, trace: dict[str, Any]) -> None:
        """Write a single agent trace step to ``agent_traces``.

        Args:
            trace: Dict with keys: ``trace_id``, ``result_id``, ``step_sequence``,
                ``step_type``, ``step_detail_json``, ``duration_ms``.
        """
        self._write_row("agent_traces", trace)

    def write_quality_metrics(self, metrics: dict[str, Any]) -> None:
        """Write aggregated quality metrics to ``quality_metrics``.

        Args:
            metrics: Dict matching the quality_metrics schema.
        """
        row = {
            "metric_id": metrics.get("metric_id", _new_id()),
            "run_id": metrics["run_id"],
            "space_id": metrics.get("space_id", self._config.fabric_workspace_id),
            "accuracy_pct": metrics.get("accuracy_pct", 0.0),
            "pass_count": metrics.get("pass_count", 0),
            "fail_count": metrics.get("fail_count", 0),
            "unclear_count": metrics.get("unclear_count", 0),
            "regression_vs_prev_run": metrics.get("regression_vs_prev_run", None),
            "evaluated_at": metrics.get("evaluated_at", _now_iso()),
        }
        self._write_row("quality_metrics", row)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_table_name(self, base_name: str) -> str:
        """Return the prefixed table name."""
        prefix = self._config.delta_table_prefix
        return f"{prefix}_{base_name}" if prefix else base_name

    def _write_row(self, base_name: str, row: dict[str, Any]) -> None:
        table = self._get_table_name(base_name)
        df = pd.DataFrame([row])
        try:
            self._connector.write_delta_table(df, table, mode="append")
            logger.debug("Wrote 1 row to %s", table)
        except Exception as exc:
            logger.error("Failed to write to %s: %s", table, exc)
            raise

    def _write_rows(self, base_name: str, rows: list[dict[str, Any]]) -> None:
        table = self._get_table_name(base_name)
        df = pd.DataFrame(rows)
        try:
            self._connector.write_delta_table(df, table, mode="append")
            logger.debug("Wrote %d rows to %s", len(rows), table)
        except Exception as exc:
            logger.error("Failed to write %d rows to %s: %s", len(rows), table, exc)
            raise


def _new_id() -> str:
    import uuid
    return str(uuid.uuid4())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
