"""LLMJudgeScorer — GPT-4o critic scoring accuracy, completeness, and relevance."""

from __future__ import annotations

import json
import logging
from typing import Optional

from fabriceval.config import FabricEvalConfig

logger = logging.getLogger(__name__)

DEFAULT_CRITIC_SYSTEM_PROMPT = """\
You are an expert evaluator assessing the quality of answers produced by a \
Microsoft Fabric Data Agent.

Compare the AGENT ANSWER to the EXPECTED ANSWER for the given QUESTION and \
score each of the following three dimensions independently on a scale of 0.0–1.0:

  accuracy    — Are all facts, numbers, and entities correct?
  completeness — Does the answer address every part of the question?
  relevance   — Is the answer directly on-topic and free of irrelevant content?

Scoring guide per dimension:
  1.0 — Perfect
  0.8 — Minor issue (small omission, slight wording difference)
  0.6 — Partially correct / partially complete
  0.4 — Significant errors or large gaps
  0.2 — Mostly wrong or off-topic
  0.0 — Completely wrong, empty, or irrelevant

The final score is the mean of the three dimension scores.

Respond with valid JSON only — no markdown fences, no extra text:
{
  "accuracy": <float 0.0-1.0>,
  "completeness": <float 0.0-1.0>,
  "relevance": <float 0.0-1.0>,
  "explanation": "<one or two sentences summarising your judgement>"
}
"""


class LLMJudgeScorer:
    """Grade agent responses using GPT-4o as an LLM-as-Judge critic.

    The score returned is the **mean** of three independently assessed dimensions:
    accuracy, completeness, and relevance.

    A ``custom_prompt`` can override the default critic instructions, which is
    useful when evaluating domain-specific responses or experimenting with
    different judge personalities (see notebook ``10_custom_judge.ipynb``).
    """

    def __init__(self, config: FabricEvalConfig) -> None:
        self._config = config
        self._client = self._build_client()

    def score(
        self,
        question: str,
        generated_answer: str,
        expected_answer: str,
        custom_prompt: Optional[str] = None,
    ) -> tuple[float, str]:
        """Score an agent response on accuracy, completeness, and relevance.

        Args:
            question: The original evaluation question.
            generated_answer: Text produced by the agent under test.
            expected_answer: Ground truth answer.
            custom_prompt: Optional override for the critic system prompt.
                When provided, the default three-dimension prompt is replaced
                entirely.

        Returns:
            Tuple of (score 0.0–1.0, explanation string).
            Score = mean(accuracy, completeness, relevance).
        """
        system_prompt = custom_prompt if custom_prompt else DEFAULT_CRITIC_SYSTEM_PROMPT
        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"AGENT ANSWER:\n{generated_answer}\n\n"
            f"EXPECTED ANSWER:\n{expected_answer}"
        )

        try:
            raw = self._call_gpt4o(system_prompt, user_prompt)
            return self._parse_response(raw, using_custom=custom_prompt is not None)
        except Exception as exc:
            logger.error("LLMJudgeScorer call failed: %s", exc)
            return 0.0, f"Scoring failed: {exc}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_gpt4o(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._config.azure_openai_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        return response.choices[0].message.content or ""

    def _parse_response(self, text: str, using_custom: bool = False) -> tuple[float, str]:
        """Parse GPT-4o response; handle both 3-dimension and custom formats."""
        text = text.strip()
        if text.startswith("```"):
            text = "\n".join(
                line for line in text.split("\n") if not line.startswith("```")
            ).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.warning("LLM judge JSON parse failed: %s | raw: %.200s", exc, text)
            return 0.0, f"Parse error: {exc}"

        # Custom prompts may return a single "score" field
        if using_custom and "score" in data and "accuracy" not in data:
            score = max(0.0, min(1.0, float(data.get("score", 0.0))))
            explanation = str(data.get("reasoning", data.get("explanation", "")))
            return score, explanation

        # Default: mean of three dimensions
        try:
            accuracy = float(data.get("accuracy", 0.0))
            completeness = float(data.get("completeness", 0.0))
            relevance = float(data.get("relevance", 0.0))
            score = (accuracy + completeness + relevance) / 3.0
            score = max(0.0, min(1.0, score))
            explanation = str(data.get("explanation", ""))
            return score, explanation
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("LLM judge dimension parse failed: %s", exc)
            return 0.0, f"Dimension parse error: {exc}"

    def _build_client(self):
        try:
            from openai import AzureOpenAI
            return AzureOpenAI(
                api_key=self._config.azure_openai_key,
                api_version=self._config.azure_openai_api_version,
                azure_endpoint=self._config.azure_openai_endpoint,
            )
        except ImportError as exc:
            raise RuntimeError(
                "openai>=1.30.0 is required for LLMJudgeScorer."
            ) from exc
