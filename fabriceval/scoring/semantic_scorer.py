"""SemanticScorer — cosine similarity via Azure OpenAI text-embedding-3-large."""

from __future__ import annotations

import logging
import math

from fabriceval.config import FabricEvalConfig

logger = logging.getLogger(__name__)


class SemanticScorer:
    """Measure semantic similarity between two texts using embedding cosine similarity.

    Embeddings are obtained from Azure OpenAI's ``text-embedding-3-large`` model.
    Returns a score in [0, 1] where 1.0 is identical meaning.
    """

    def __init__(self, config: FabricEvalConfig) -> None:
        self._config = config
        self._client = self._build_client()

    def score(self, text1: str, text2: str) -> float:
        """Compute the cosine similarity between two texts.

        Args:
            text1: First text (e.g. agent response).
            text2: Second text (e.g. expected answer).

        Returns:
            Cosine similarity in [0.0, 1.0].
        """
        if not text1.strip() or not text2.strip():
            return 0.0
        try:
            emb1 = self._get_embedding(text1)
            emb2 = self._get_embedding(text2)
            raw = self._cosine_similarity(emb1, emb2)
            # Clamp to [0, 1] — cosine can be slightly < 0 for opposing meanings
            return max(0.0, min(1.0, raw))
        except Exception as exc:
            logger.error("SemanticScorer embedding call failed: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_embedding(self, text: str) -> list[float]:
        """Fetch the embedding vector for *text* from Azure OpenAI.

        Args:
            text: Input string to embed (truncated to 8192 tokens internally by API).

        Returns:
            List of floats representing the embedding.
        """
        response = self._client.embeddings.create(
            input=text,
            model=self._config.azure_openai_embedding_deployment,
        )
        return response.data[0].embedding

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two equal-length vectors.

        Args:
            a: First vector.
            b: Second vector.

        Returns:
            Cosine similarity in [-1.0, 1.0].
        """
        if len(a) != len(b):
            raise ValueError(
                f"Vector length mismatch: {len(a)} vs {len(b)}"
            )
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(y * y for y in b))
        if mag_a == 0.0 or mag_b == 0.0:
            return 0.0
        return dot / (mag_a * mag_b)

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
                "openai package is required for SemanticScorer. "
                "Install with: pip install openai>=1.30.0"
            ) from exc
