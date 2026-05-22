"""ExactMatchScorer — normalized string equality check."""

from __future__ import annotations

from fabriceval.utils.normalizer import TextNormalizer


class ExactMatchScorer:
    """Score an agent response against the expected answer using normalized exact match.

    Normalization removes case, punctuation, and extra whitespace before
    comparison so superficial formatting differences do not affect the score.
    """

    def __init__(self, normalizer: TextNormalizer | None = None) -> None:
        self._normalizer = normalizer or TextNormalizer()

    def score(self, agent_response: str, expected_answer: str) -> float:
        """Return 1.0 if normalized strings are identical, 0.0 otherwise.

        Args:
            agent_response: Raw text produced by the agent.
            expected_answer: Ground truth answer text.

        Returns:
            1.0 for an exact match after normalization, 0.0 otherwise.
        """
        norm_response = self._normalizer.normalize(agent_response)
        norm_expected = self._normalizer.normalize(expected_answer)
        return 1.0 if norm_response == norm_expected else 0.0
