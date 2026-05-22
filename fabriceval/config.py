"""FabricEvalConfig — central configuration dataclass for fabriceval."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal


def _default_ensemble_weights() -> dict[str, float]:
    return {
        "sql": 0.40,
        "exact": 0.25,
        "numeric": 0.20,
        "llm": 0.10,
        "semantic": 0.05,
    }


@dataclass
class FabricEvalConfig:
    """All configuration required to run fabriceval.

    Credentials are never hard-coded; use :meth:`from_env` to load from
    environment variables or a ``.env`` file.
    """

    # --- Azure OpenAI ---
    azure_openai_endpoint: str = ""
    azure_openai_key: str = ""
    azure_openai_deployment: str = "gpt-4o"
    azure_openai_embedding_deployment: str = "text-embedding-3-large"
    azure_openai_api_version: str = "2024-02-01"

    # --- Microsoft Fabric ---
    fabric_workspace_id: str = ""
    agent_name: str = ""
    lakehouse_name: str = ""
    warehouse_connection_string: str = ""

    # --- Data source ---
    source_type: Literal["lakehouse", "warehouse"] = "lakehouse"

    # --- Scoring thresholds (all as fractions 0.0–1.0) ---
    default_numeric_tolerance_pct: float = 0.05  # 5% expressed as fraction
    llm_judge_threshold: float = 0.75
    correct_threshold: float = 0.75
    review_threshold: float = 0.50

    # --- Ensemble ---
    ensemble_weights: dict[str, float] = field(default_factory=_default_ensemble_weights)

    # --- Generation / storage ---
    delta_table_prefix: str = "fabriceval"
    max_sample_values: int = 5
    batch_size: int = 10
    default_domain: str = "Education"

    def __post_init__(self) -> None:
        valid_sources = {"lakehouse", "warehouse"}
        if self.source_type not in valid_sources:
            raise ValueError(
                f"source_type must be one of {valid_sources}, got: {self.source_type!r}"
            )
        weights = self.ensemble_weights
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"ensemble_weights must sum to 1.0, got {total:.4f}: {weights}"
            )

    @classmethod
    def from_env(cls, dotenv_path: str | None = None) -> "FabricEvalConfig":
        """Load configuration from environment variables.

        Loads a ``.env`` file (or *dotenv_path*) before reading ``os.environ``.

        Args:
            dotenv_path: Optional explicit path to a ``.env`` file.

        Returns:
            Fully populated :class:`FabricEvalConfig` instance.
        """
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path, override=False) if dotenv_path else load_dotenv(override=False)
        except ImportError:
            pass

        def _float(key: str, default: float) -> float:
            try:
                return float(os.environ.get(key, default))
            except (ValueError, TypeError):
                return default

        return cls(
            azure_openai_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
            azure_openai_key=os.environ.get("AZURE_OPENAI_KEY", ""),
            azure_openai_deployment=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
            azure_openai_embedding_deployment=os.environ.get(
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"
            ),
            azure_openai_api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            fabric_workspace_id=os.environ.get("FABRIC_WORKSPACE_ID", ""),
            agent_name=os.environ.get("FABRIC_AGENT_NAME", ""),
            lakehouse_name=os.environ.get("FABRIC_LAKEHOUSE_NAME", ""),
            warehouse_connection_string=os.environ.get("FABRIC_WAREHOUSE_CONNECTION_STRING", ""),
            source_type=os.environ.get("FABRICEVAL_SOURCE_TYPE", "lakehouse"),  # type: ignore[arg-type]
            default_numeric_tolerance_pct=_float("DEFAULT_NUMERIC_TOLERANCE_PCT", 0.05),
            llm_judge_threshold=_float("FABRICEVAL_LLM_JUDGE_THRESHOLD", 0.75),
            correct_threshold=_float("FABRICEVAL_CORRECT_THRESHOLD", 0.75),
            review_threshold=_float("FABRICEVAL_REVIEW_THRESHOLD", 0.50),
            delta_table_prefix=os.environ.get("FABRICEVAL_DELTA_TABLE_PREFIX", "fabriceval"),
            max_sample_values=int(os.environ.get("FABRICEVAL_MAX_SAMPLE_VALUES", "5")),
            batch_size=int(os.environ.get("FABRICEVAL_BATCH_SIZE", "10")),
            default_domain=os.environ.get("DEFAULT_DOMAIN", "Education"),
        )

    def validate(self) -> list[str]:
        """Return list of missing required field names (empty = valid)."""
        issues: list[str] = []
        if not self.azure_openai_endpoint:
            issues.append("azure_openai_endpoint")
        if not self.azure_openai_key:
            issues.append("azure_openai_key")
        if self.source_type == "warehouse" and not self.warehouse_connection_string:
            issues.append("warehouse_connection_string")
        return issues

    def as_safe_dict(self) -> dict[str, Any]:
        """Return config as a dict with secrets redacted."""
        return {
            "azure_openai_endpoint": self.azure_openai_endpoint,
            "azure_openai_key": "***" if self.azure_openai_key else "",
            "azure_openai_deployment": self.azure_openai_deployment,
            "fabric_workspace_id": self.fabric_workspace_id,
            "agent_name": self.agent_name,
            "lakehouse_name": self.lakehouse_name,
            "source_type": self.source_type,
            "default_numeric_tolerance_pct": self.default_numeric_tolerance_pct,
            "llm_judge_threshold": self.llm_judge_threshold,
            "correct_threshold": self.correct_threshold,
            "review_threshold": self.review_threshold,
            "default_domain": self.default_domain,
        }
