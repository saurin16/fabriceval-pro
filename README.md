# FabricEval Pro — Microsoft Fabric Data Agent Evaluation Suite

[![PyPI version](https://img.shields.io/pypi/v/fabriceval.svg)](https://pypi.org/project/fabriceval/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Systematic evaluation and benchmarking for Microsoft Fabric Data Agents — built by [Royal Cyber](https://www.royalcyber.com).**

---

## Why FabricEval Pro?

The native Fabric SDK gives you a Data Agent — but no way to measure whether it's *right*. FabricEval Pro closes 8 critical gaps:

1. **No ground truth management** — Fabric UI has no benchmark store. FabricEval Pro adds a Delta-backed question bank with SME approval workflow.
2. **No multi-signal scoring** — Binary pass/fail misses nuance. FabricEval uses 5 complementary scorers weighted into a single verdict.
3. **No SQL result-set comparison** — Agents rewrite SQL each time; you need to compare *output* not *syntax*. `SQLResultSetScorer` executes both and diffs row-by-row.
4. **No numeric tolerance** — "100" ≠ "100.0" ≠ "$100" unless you normalize. `NumericToleranceScorer` handles currency, commas, and ±N% tolerance.
5. **No LLM-as-Judge** — Exact match misses paraphrases. `LLMJudgeScorer` uses GPT-4o to score accuracy, completeness, and relevance independently.
6. **No regression detection** — Can't compare agent v1 vs v2 without tooling. Notebook `08_regression_check` diffs two runs question-by-question.
7. **No trace capture** — When an agent fails, you can't see *why*. `TraceLogger` records every reasoning step (table selection → SQL generation → self-correction) to Delta.
8. **No batch orchestration** — Running 100 questions manually is impractical. `EvalRunner` orchestrates full benchmark loops with progress bars, Delta writes, and quality metrics.

---

## Quickstart

```bash
# 1. Install
pip install fabriceval

# 2. Configure
cp .env.example .env
# Edit .env — set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, FABRIC_WORKSPACE_ID, etc.

# 3. Set up Delta tables
python scripts/setup_lakehouse.py

# 4. Build your benchmark (Education domain, 3 tables)
python -c "
from fabriceval import FabricEvalConfig, FabricConnector, GroundTruthGenerator, DeltaWriter
config = FabricEvalConfig.from_env()
connector = FabricConnector(config)
connector.connect()
gen = GroundTruthGenerator(config, connector)
schema = gen.scan_schema(['students', 'courses', 'enrollment'])
questions = gen.generate_questions(schema, domain='Education', n_per_table=5)
writer = DeltaWriter(config, connector)
for q in questions:
    writer.write_question(q)
print(f'Generated {len(questions)} questions')
"

# 5. Run eval
python -c "
from fabriceval import FabricEvalConfig, FabricConnector, DeltaWriter, EvalRunner
from fabriceval.scoring import EnsembleScorer, SQLResultSetScorer, ExactMatchScorer
from fabriceval.scoring import NumericToleranceScorer, LLMJudgeScorer, SemanticScorer
config = FabricEvalConfig.from_env()
connector = FabricConnector(config)
connector.connect()
writer = DeltaWriter(config, connector)
scorer = EnsembleScorer(config,
    sql_scorer=SQLResultSetScorer(config, connector),
    exact_scorer=ExactMatchScorer(),
    numeric_scorer=NumericToleranceScorer(),
    llm_scorer=LLMJudgeScorer(config),
    semantic_scorer=SemanticScorer(config),
)
runner = EvalRunner(config, connector, writer, scorer)
summary = runner.run(agent_fn=lambda q: ('agent answer', ''))
print(summary)
"
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          fabriceval                                  │
│                                                                      │
│  ┌──────────────┐   ┌──────────────────────┐   ┌─────────────────┐  │
│  │ GroundTruth  │   │    EnsembleScorer     │   │   EvalRunner    │  │
│  │  Generator   │──▶│  ┌──────────────────┐│   │  (orchestrate   │  │
│  │  (GPT-4o)    │   │  │ SQLResultSet 40% ││──▶│  full benchmark │  │
│  └──────────────┘   │  │ ExactMatch   25% ││   │  loop + Delta   │  │
│         │           │  │ Numeric      20% ││   │  writes)        │  │
│         ▼           │  │ LLMJudge     10% ││   └─────────────────┘  │
│  ┌──────────────┐   │  │ Semantic      5% ││                         │
│  │ ReviewQueue  │   │  └──────────────────┘│   ┌─────────────────┐  │
│  │ (SME approval│   │   Decision Tree      │   │  TraceLogger    │  │
│  │  + Delta     │   └──────────────────────┘   │  (step-by-step  │  │
│  │  commit)     │                               │  to Delta)      │  │
│  └──────────────┘                               └─────────────────┘  │
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐    │
│  │           FabricConnector (Lakehouse Spark / Warehouse ODBC)  │   │
│  │           DeltaWriter (6 Delta tables)                        │   │
│  └──────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
                              │
                    Microsoft Fabric
                 ┌────────────┴───────────────┐
                 │  Lakehouse (Delta/Spark)    │
                 │  Warehouse (SQL endpoint)  │
                 │  Data Agent (semantic-link)│
                 └────────────────────────────┘
```

---

## Notebooks

| Notebook | Purpose |
|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | Install → connect → score one question end-to-end |
| [02_ground_truth_builder](notebooks/02_ground_truth_builder.ipynb) | Schema scan → GPT-4o generation → SME review → Delta commit |
| [03_single_question_eval](notebooks/03_single_question_eval.ipynb) | Interactive: all 5 scorers + debug output + verdict |
| [04_batch_eval](notebooks/04_batch_eval.ipynb) | Full benchmark loop with tqdm, Delta writes, quality metrics |
| [05_sql_comparison](notebooks/05_sql_comparison.ipynb) | Side-by-side SQL diff + result set comparison |
| [06_trace_inspector](notebooks/06_trace_inspector.ipynb) | Step-by-step agent reasoning trace for failed questions |
| [07_accuracy_dashboard](notebooks/07_accuracy_dashboard.ipynb) | matplotlib charts: accuracy trend, category breakdown, distributions |
| [08_regression_check](notebooks/08_regression_check.ipynb) | Compare two runs, highlight CORRECT→INCORRECT flips |
| [09_scheduled_eval](notebooks/09_scheduled_eval.ipynb) | Fabric Data Pipeline setup + Teams webhook alerting |
| [10_custom_judge](notebooks/10_custom_judge.ipynb) | Override GPT-4o critic prompt, compare with default |

---

## Delta Table Schema

| Table | Purpose |
|---|---|
| `fabriceval_benchmark_questions` | Question bank — pending and approved questions |
| `fabriceval_ground_truth` | SME-approved expected answers and SQL |
| `fabriceval_evaluation_runs` | One record per batch evaluation run |
| `fabriceval_evaluation_results` | Per-question scores and verdicts |
| `fabriceval_agent_traces` | Step-level agent reasoning traces |
| `fabriceval_quality_metrics` | Aggregated accuracy metrics per run |

---

## Ensemble Scoring Decision Tree

```
Is generated_sql + expected_sql both available?
├── YES → Execute both → Compare result sets
│         ├── Match    → CORRECT  (primary_scorer=sql)
│         └── No match → INCORRECT (primary_scorer=sql)
└── NO
    ├── Exact match (normalized) = 1.0? → CORRECT  (primary_scorer=exact)
    ├── Numeric within tolerance?       → CORRECT  (primary_scorer=numeric)
    ├── Weighted ensemble ≥ 0.75?       → CORRECT  (primary_scorer=ensemble)
    ├── Weighted ensemble ≥ 0.50?       → REVIEW   (primary_scorer=ensemble)
    └── Otherwise                       → INCORRECT (primary_scorer=ensemble)

Weights: sql=40%  exact=25%  numeric=20%  llm=10%  semantic=5%
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for dev setup, branch strategy, how to add a new scorer, and PR checklist.

---

## License

MIT © 2024 [Royal Cyber Inc.](https://www.royalcyber.com)

Built and maintained by the **Royal Cyber Data & AI Practice**.
Questions: [data.ai@royalcyber.com](mailto:data.ai@royalcyber.com)
