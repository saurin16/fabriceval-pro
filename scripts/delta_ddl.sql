-- ============================================================
-- FabricEval Pro — Delta Table DDL
-- Run once via setup_lakehouse.py or a Fabric Spark notebook.
-- All tables use Delta Lake format with Change Data Feed enabled.
-- ============================================================

CREATE TABLE IF NOT EXISTS fabriceval_benchmark_questions (
    question_id     STRING       NOT NULL,
    space_id        STRING,
    question_text   STRING       NOT NULL,
    category        STRING,
    difficulty      STRING,
    created_by      STRING,
    created_at      TIMESTAMP,
    version         INT          DEFAULT 1,
    is_active       BOOLEAN      DEFAULT false,
    table_names     ARRAY<STRING>,
    confidence      FLOAT
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'description' = 'Benchmark questions pending or approved for evaluation'
);

-- ----------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fabriceval_ground_truth (
    truth_id                STRING      NOT NULL,
    question_id             STRING      NOT NULL,
    expected_answer_text    STRING,
    expected_sql            STRING,
    expected_result_hash    STRING,
    tolerance_pct           FLOAT       DEFAULT 0.05,
    scoring_strategy        STRING      DEFAULT 'ensemble',
    created_at              TIMESTAMP,
    created_by              STRING,
    version                 INT         DEFAULT 1
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'description' = 'SME-approved ground truth answers and SQL'
);

-- ----------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fabriceval_evaluation_runs (
    run_id          STRING      NOT NULL,
    space_id        STRING,
    agent_version   STRING,
    triggered_by    STRING,
    trigger_type    STRING,
    started_at      TIMESTAMP,
    completed_at    TIMESTAMP,
    status          STRING
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'description' = 'One record per batch evaluation run'
);

-- ----------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fabriceval_evaluation_results (
    result_id           STRING      NOT NULL,
    run_id              STRING      NOT NULL,
    question_id         STRING      NOT NULL,
    verdict             STRING,
    score_llm           FLOAT,
    score_exact         FLOAT,
    score_numeric       FLOAT,
    score_sql           FLOAT,
    score_semantic      FLOAT,
    ensemble_score      FLOAT,
    primary_scorer      STRING,
    generated_sql       STRING,
    agent_response_text STRING,
    latency_ms          FLOAT,
    token_count         INT
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'description' = 'Per-question scoring results for each evaluation run'
);

-- ----------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fabriceval_agent_traces (
    trace_id            STRING      NOT NULL,
    result_id           STRING      NOT NULL,
    step_sequence       INT,
    step_type           STRING,
    step_detail_json    STRING,
    duration_ms         FLOAT
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'description' = 'Step-level agent reasoning trace for failed/reviewed results'
);

-- ----------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fabriceval_quality_metrics (
    metric_id               STRING      NOT NULL,
    run_id                  STRING      NOT NULL,
    space_id                STRING,
    accuracy_pct            FLOAT,
    pass_count              INT,
    fail_count              INT,
    unclear_count           INT,
    regression_vs_prev_run  FLOAT,
    evaluated_at            TIMESTAMP
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'description' = 'Aggregated accuracy metrics per evaluation run'
);
