"""Unit tests for EnsembleScorer decision tree.

All five individual scorers are replaced with MagicMock instances so that
each branch of the decision tree is exercised in isolation.
NumericToleranceScorer now returns Optional[float] — None means "not numeric".
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fabriceval.config import FabricEvalConfig
from fabriceval.scoring.ensemble import EnsembleScorer, ScoringResult


def _default_config() -> FabricEvalConfig:
    return FabricEvalConfig(
        azure_openai_endpoint="http://fake",
        azure_openai_key="fake-key",
    )


def _make_ensemble(
    sql_score: float = 0.0,
    sql_match: bool | None = None,
    exact: float = 0.0,
    numeric=0.0,   # can be float or None
    llm: float = 0.0,
    semantic: float = 0.0,
) -> tuple[EnsembleScorer, dict[str, MagicMock]]:
    config = _default_config()
    mocks = {
        "sql": MagicMock(),
        "exact": MagicMock(),
        "numeric": MagicMock(),
        "llm": MagicMock(),
        "semantic": MagicMock(),
    }
    mocks["sql"].score.return_value = (sql_score, sql_match, "mock sql diff")
    mocks["exact"].score.return_value = exact
    mocks["numeric"].score.return_value = numeric
    mocks["llm"].score.return_value = (llm, "mock llm reasoning")
    mocks["semantic"].score.return_value = semantic
    scorer = EnsembleScorer(
        config=config,
        sql_scorer=mocks["sql"],
        exact_scorer=mocks["exact"],
        numeric_scorer=mocks["numeric"],
        llm_scorer=mocks["llm"],
        semantic_scorer=mocks["semantic"],
    )
    return scorer, mocks


def _run(scorer, sql="SELECT 1", expected_sql="SELECT 1") -> ScoringResult:
    return scorer.score(
        question_id="Q001",
        question_text="What is the answer?",
        agent_response="agent answer",
        ground_truth={"expected_answer_text": "expected", "expected_sql": expected_sql},
        generated_sql=sql,
        run_id="test-run",
    )


class TestEnsembleScorerDecisionTree:
    def test_sql_match_returns_correct(self) -> None:
        scorer, _ = _make_ensemble(sql_score=1.0, sql_match=True)
        result = _run(scorer)
        assert result.verdict == "CORRECT"
        assert result.primary_scorer == "sql"

    def test_sql_mismatch_returns_incorrect(self) -> None:
        scorer, _ = _make_ensemble(sql_score=0.0, sql_match=False, llm=0.9, semantic=0.9)
        result = _run(scorer)
        assert result.verdict == "INCORRECT"
        assert result.primary_scorer == "sql"

    def test_exact_match_returns_correct(self) -> None:
        scorer, mocks = _make_ensemble(exact=1.0)
        mocks["sql"].score.return_value = (0.0, None, "no sql")
        result = scorer.score(
            question_id="Q001", question_text="q", agent_response="a",
            ground_truth={"expected_answer_text": "a", "expected_sql": ""},
            generated_sql="", run_id="test",
        )
        assert result.verdict == "CORRECT"
        assert result.primary_scorer == "exact"

    def test_numeric_in_tolerance_correct(self) -> None:
        scorer, mocks = _make_ensemble(numeric=1.0)
        mocks["sql"].score.return_value = (0.0, None, "no sql")
        result = scorer.score(
            question_id="Q001", question_text="q", agent_response="104",
            ground_truth={"expected_answer_text": "100", "expected_sql": ""},
            generated_sql="", run_id="test",
        )
        assert result.verdict == "CORRECT"
        assert result.primary_scorer == "numeric"

    def test_numeric_none_falls_through(self) -> None:
        """When numeric returns None (non-numeric strings), step 3 is skipped."""
        scorer, mocks = _make_ensemble(numeric=None, exact=0.0, llm=0.2, semantic=0.2)
        mocks["sql"].score.return_value = (0.0, None, "no sql")
        result = scorer.score(
            question_id="Q001", question_text="q", agent_response="hello",
            ground_truth={"expected_answer_text": "world", "expected_sql": ""},
            generated_sql="", run_id="test",
        )
        # None numeric → ensemble computed without numeric weight
        # Should not raise, verdict should be INCORRECT or REVIEW
        assert result.verdict in ("INCORRECT", "REVIEW")

    def test_high_ensemble_correct(self) -> None:
        # All scores 0.9, sql_match=None — ensemble = 0.9 >= 0.75 → CORRECT
        scorer, mocks = _make_ensemble(sql_score=0.9, sql_match=None, exact=0.9, numeric=0.9, llm=0.9, semantic=0.9)
        mocks["sql"].score.return_value = (0.9, None, "no result set")
        result = scorer.score(
            question_id="Q001", question_text="q", agent_response="a",
            ground_truth={"expected_answer_text": "a", "expected_sql": "SELECT 1"},
            generated_sql="SELECT 1", run_id="test",
        )
        assert result.verdict == "CORRECT"
        assert result.ensemble_score >= 0.75

    def test_mid_ensemble_review(self) -> None:
        # All scores 0.6, sql_match=None — ensemble = 0.6 → REVIEW
        scorer, mocks = _make_ensemble(sql_score=0.6, sql_match=None, exact=0.6, numeric=0.6, llm=0.6, semantic=0.6)
        mocks["sql"].score.return_value = (0.6, None, "no result set")
        result = scorer.score(
            question_id="Q001", question_text="q", agent_response="a",
            ground_truth={"expected_answer_text": "b", "expected_sql": "SELECT 2"},
            generated_sql="SELECT 2", run_id="test",
        )
        assert result.verdict == "REVIEW"
        assert 0.50 <= result.ensemble_score < 0.75

    def test_low_ensemble_incorrect(self) -> None:
        scorer, mocks = _make_ensemble(sql_score=0.1, sql_match=None, exact=0.1, numeric=0.1, llm=0.1, semantic=0.1)
        mocks["sql"].score.return_value = (0.1, None, "no result set")
        result = scorer.score(
            question_id="Q001", question_text="q", agent_response="wrong",
            ground_truth={"expected_answer_text": "correct", "expected_sql": ""},
            generated_sql="", run_id="test",
        )
        assert result.verdict == "INCORRECT"
        assert result.ensemble_score < 0.50

    def test_ensemble_weights_sum_to_one(self) -> None:
        assert abs(sum(EnsembleScorer.WEIGHTS.values()) - 1.0) < 1e-9

    def test_result_has_required_fields(self) -> None:
        scorer, _ = _make_ensemble(sql_score=1.0, sql_match=True)
        result = _run(scorer)
        assert isinstance(result, ScoringResult)
        assert result.result_id
        assert result.run_id == "test-run"
        assert result.primary_scorer in ("sql", "exact", "numeric", "ensemble")
        # Optional score fields may be None
        for field in ("score_sql", "score_exact", "score_numeric", "score_llm", "score_semantic"):
            val = getattr(result, field)
            assert val is None or isinstance(val, float)
