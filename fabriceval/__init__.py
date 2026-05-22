"""
fabriceval — Microsoft Fabric Data Agent Evaluation Package
===========================================================

Quickstart::

    from fabriceval import FabricEvalConfig, FabricConnector, EnsembleScorer, EvalRunner

    config = FabricEvalConfig.from_env()
    connector = FabricConnector(config)
    connector.connect()

    scorer = EnsembleScorer(
        config=config,
        sql_scorer=SQLResultSetScorer(config, connector),
        exact_scorer=ExactMatchScorer(),
        numeric_scorer=NumericToleranceScorer(),
        llm_scorer=LLMJudgeScorer(config),
        semantic_scorer=SemanticScorer(config),
    )

    runner = EvalRunner(config, connector, DeltaWriter(config, connector), scorer)
    summary = runner.run(agent_fn=lambda q: my_agent(q))
    print(summary)

Docs: https://github.com/royal-cyber/fabriceval-pro
"""

__version__ = "1.0.0"

# --- Banner ---
print(
    f"\n╔══════════════════════════════════════════════════════════╗\n"
    f"║  FabricEval Pro v{__version__}  — Fabric Data Agent Evaluation   ║\n"
    f"║  Docs: https://github.com/royal-cyber/fabriceval-pro      ║\n"
    f"╚══════════════════════════════════════════════════════════╝\n"
)

from fabriceval.config import FabricEvalConfig
from fabriceval.eval_runner import EvalRunner
from fabriceval.ground_truth.generator import GeneratedQuestion, GroundTruthGenerator
from fabriceval.ground_truth.reviewer import ReviewQueue
from fabriceval.ground_truth.validator import SQLValidator, ValidationResult
from fabriceval.lakehouse.connector import FabricConnector
from fabriceval.lakehouse.delta_writer import DeltaWriter
from fabriceval.lakehouse.schema import SchemaInspector
from fabriceval.scoring.ensemble import EnsembleScorer, ScoringResult
from fabriceval.scoring.exact_scorer import ExactMatchScorer
from fabriceval.scoring.llm_scorer import LLMJudgeScorer
from fabriceval.scoring.numeric_scorer import NumericToleranceScorer
from fabriceval.scoring.semantic_scorer import SemanticScorer
from fabriceval.scoring.sql_scorer import SQLResultSetScorer
from fabriceval.trace.logger import TraceLogger
from fabriceval.utils.normalizer import TextNormalizer
from fabriceval.utils.version import check_sdk_compatibility

__all__ = [
    "__version__",
    # Config
    "FabricEvalConfig",
    # Runner
    "EvalRunner",
    # Ground truth
    "GroundTruthGenerator",
    "GeneratedQuestion",
    "ReviewQueue",
    "SQLValidator",
    "ValidationResult",
    # Lakehouse
    "FabricConnector",
    "DeltaWriter",
    "SchemaInspector",
    # Scoring
    "EnsembleScorer",
    "ScoringResult",
    "ExactMatchScorer",
    "LLMJudgeScorer",
    "NumericToleranceScorer",
    "SemanticScorer",
    "SQLResultSetScorer",
    # Trace
    "TraceLogger",
    # Utils
    "TextNormalizer",
    "check_sdk_compatibility",
]
