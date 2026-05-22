"""EvalRunner — orchestrates full evaluation loops against a Fabric Data Agent."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from tqdm import tqdm

from fabriceval.config import FabricEvalConfig
from fabriceval.lakehouse.connector import FabricConnector
from fabriceval.lakehouse.delta_writer import DeltaWriter
from fabriceval.scoring.ensemble import EnsembleScorer, ScoringResult

logger = logging.getLogger(__name__)


class EvalRunner:
    """Orchestrate a complete evaluation run against a Microsoft Fabric Data Agent.

    Loads benchmark questions from Delta, calls the provided agent function for
    each question, scores the response via :class:`~fabriceval.scoring.ensemble.EnsembleScorer`,
    writes all results to Delta, and computes quality metrics.

    Example::

        runner = EvalRunner(config, connector, writer, scorer)

        def my_agent(question: str) -> tuple[str, str]:
            # returns (answer_text, generated_sql)
            ...

        summary = runner.run(agent_fn=my_agent)
        print(summary)
    """

    def __init__(
        self,
        config: FabricEvalConfig,
        connector: FabricConnector,
        writer: DeltaWriter,
        scorer: EnsembleScorer,
    ) -> None:
        self._config = config
        self._connector = connector
        self._writer = writer
        self._scorer = scorer

    def run(
        self,
        agent_fn: Callable[[str], tuple[str, str]],
        run_id: str | None = None,
        agent_version: str = "unknown",
        triggered_by: str = "manual",
        question_limit: int | None = None,
    ) -> dict[str, Any]:
        """Execute a full evaluation run.

        Args:
            agent_fn: Callable that accepts a question string and returns
                ``(answer_text, generated_sql)``.  Pass ``("", "")`` if the agent
                does not expose SQL.
            run_id: Optional run identifier.  Auto-generated if omitted.
            agent_version: Tag for this agent build (e.g. ``"1.2.0"``).
            triggered_by: Who/what triggered this run.
            question_limit: Cap the number of questions evaluated (useful for quick smoke tests).

        Returns:
            Summary dict with ``run_id``, ``accuracy_pct``, ``pass_count``,
            ``fail_count``, ``unclear_count``, ``total``, ``duration_s``.
        """
        run_id = run_id or str(uuid.uuid4())
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        # --- Register the run ---
        self._writer.write_eval_run(
            {
                "run_id": run_id,
                "space_id": self._config.fabric_workspace_id,
                "agent_version": agent_version,
                "triggered_by": triggered_by,
                "trigger_type": "manual",
                "started_at": started_at,
                "completed_at": None,
                "status": "running",
            }
        )

        # --- Load questions ---
        questions = self._load_questions()
        if question_limit:
            questions = questions[:question_limit]
        if not questions:
            logger.warning("No active benchmark questions found; run is empty.")
            return self._empty_summary(run_id)

        results: list[ScoringResult] = []
        pass_count = fail_count = unclear_count = 0

        for q in tqdm(questions, desc=f"Evaluating ({run_id[:8]})"):
            qid = q.get("question_id", "")
            question_text = q.get("question_text", "")
            ground_truth = self._load_ground_truth(qid)

            if not ground_truth:
                logger.warning("No ground truth for question_id=%s; skipping", qid)
                continue

            # Call the agent
            agent_latency_t0 = time.perf_counter()
            try:
                answer_text, generated_sql = agent_fn(question_text)
                token_count = 0
            except Exception as exc:
                logger.error("Agent call failed for %s: %s", qid, exc)
                answer_text, generated_sql = "", ""
                token_count = 0
            latency_ms = int((time.perf_counter() - agent_latency_t0) * 1000)

            # Score
            result = self._scorer.score(
                question_id=qid,
                question_text=question_text,
                agent_response=answer_text,
                ground_truth=ground_truth,
                generated_sql=generated_sql,
                run_id=run_id,
                latency_ms=latency_ms,
                token_count=token_count,
            )
            results.append(result)
            self._writer.write_result(result)

            if result.verdict == "CORRECT":
                pass_count += 1
            elif result.verdict == "INCORRECT":
                fail_count += 1
            else:
                unclear_count += 1

        # --- Quality metrics ---
        total = pass_count + fail_count + unclear_count
        accuracy_pct = (pass_count / total * 100.0) if total > 0 else 0.0

        self._writer.write_quality_metrics(
            {
                "metric_id": str(uuid.uuid4()),
                "run_id": run_id,
                "space_id": self._config.fabric_workspace_id,
                "accuracy_pct": accuracy_pct,
                "pass_count": pass_count,
                "fail_count": fail_count,
                "unclear_count": unclear_count,
                "regression_vs_prev_run": None,
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        duration_s = time.perf_counter() - t0
        summary = {
            "run_id": run_id,
            "accuracy_pct": round(accuracy_pct, 2),
            "pass_count": pass_count,
            "fail_count": fail_count,
            "unclear_count": unclear_count,
            "total": total,
            "duration_s": round(duration_s, 1),
        }
        logger.info(
            "Run %s complete: accuracy=%.1f%% | pass=%d fail=%d review=%d | %.1fs",
            run_id[:8],
            accuracy_pct,
            pass_count,
            fail_count,
            unclear_count,
            duration_s,
        )
        return summary

    def run_single(
        self,
        question_text: str,
        agent_fn: Callable[[str], tuple[str, str]],
        ground_truth: dict[str, Any],
        run_id: str = "adhoc",
    ) -> ScoringResult:
        """Score a single question interactively without loading from Delta.

        Args:
            question_text: The question to evaluate.
            agent_fn: Callable returning ``(answer_text, generated_sql)``.
            ground_truth: Dict with at minimum ``expected_answer_text`` key.
            run_id: Tag for this adhoc run.

        Returns:
            :class:`~fabriceval.scoring.ensemble.ScoringResult`.
        """
        t0 = time.perf_counter()
        answer_text, generated_sql = agent_fn(question_text)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return self._scorer.score(
            question_id=str(uuid.uuid4()),
            question_text=question_text,
            agent_response=answer_text,
            ground_truth=ground_truth,
            generated_sql=generated_sql,
            run_id=run_id,
            latency_ms=latency_ms,
            token_count=0,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_questions(self) -> list[dict[str, Any]]:
        table = f"{self._config.delta_table_prefix}_benchmark_questions"
        try:
            df = self._connector.execute_query(
                f"SELECT * FROM {table} WHERE is_active = TRUE"
            )
            return df.to_dict(orient="records")
        except Exception as exc:
            logger.error("Failed to load benchmark questions: %s", exc)
            return []

    def _load_ground_truth(self, question_id: str) -> dict[str, Any] | None:
        table = f"{self._config.delta_table_prefix}_ground_truth"
        try:
            df = self._connector.execute_query(
                f"SELECT * FROM {table} WHERE question_id = '{question_id}' LIMIT 1"
            )
            if df.empty:
                return None
            return df.iloc[0].to_dict()
        except Exception as exc:
            logger.debug("Ground truth lookup failed for %s: %s", question_id, exc)
            return None

    @staticmethod
    def _empty_summary(run_id: str) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "accuracy_pct": 0.0,
            "pass_count": 0,
            "fail_count": 0,
            "unclear_count": 0,
            "total": 0,
            "duration_s": 0.0,
        }
