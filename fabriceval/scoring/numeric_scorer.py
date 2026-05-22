"""NumericToleranceScorer — compare numeric answers within a configurable tolerance."""

from __future__ import annotations

import re
from typing import Optional

from fabriceval.utils.normalizer import TextNormalizer


class NumericToleranceScorer:
    """Score numeric answers by checking whether they fall within a ±N% tolerance band.

    Returns ``None`` (not ``0.0``) when either string cannot be parsed as a number,
    so the ensemble scorer can distinguish "no numeric signal" from "wrong number".
    Handles currency symbols (``$``, ``€``, ``£``), commas, and percentage signs.
    """

    def __init__(
        self,
        tolerance_pct: float = 0.05,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        self._default_tolerance = tolerance_pct
        self._normalizer = normalizer or TextNormalizer()

    def score(
        self,
        agent_response: str,
        expected_answer: str,
        tolerance_pct: float | None = None,
    ) -> Optional[float]:
        """Score a numeric answer against the expected value.

        Args:
            agent_response: Agent-produced answer string.
            expected_answer: Ground truth answer string.
            tolerance_pct: Override tolerance for this call (as a fraction, e.g. ``0.05``
                for 5%).  Falls back to the instance-level default when omitted.

        Returns:
            ``1.0`` if extracted numbers are within tolerance.
            ``0.0`` if extracted numbers exist but are outside tolerance.
            ``None`` if either string contains no parseable number.
        """
        tol = tolerance_pct if tolerance_pct is not None else self._default_tolerance

        agent_num = self._extract_number(agent_response)
        expected_num = self._extract_number(expected_answer)

        if agent_num is None or expected_num is None:
            return None  # No numeric signal — let ensemble use other scorers

        if expected_num == 0.0 and agent_num == 0.0:
            return 1.0

        if expected_num == 0.0:
            return 1.0 if abs(agent_num) < 1e-9 else 0.0

        relative_error = abs(agent_num - expected_num) / abs(expected_num)
        return 1.0 if relative_error <= tol else 0.0

    def _extract_number(self, text: str) -> Optional[float]:
        """Extract the first numeric value, stripping currency and formatting.

        Args:
            text: Input string.

        Returns:
            First parseable float, or ``None``.
        """
        if not isinstance(text, str):
            try:
                return float(text)
            except (TypeError, ValueError):
                return None

        # Strip currency symbols, percentage signs, and commas
        cleaned = re.sub(r"[$€£¥%,]", "", text)
        match = re.search(r"-?\d+\.?\d*|-?\.\d+", cleaned)
        if match:
            try:
                return float(match.group())
            except ValueError:
                pass
        return None
