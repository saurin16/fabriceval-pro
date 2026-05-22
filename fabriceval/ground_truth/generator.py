"""GroundTruthGenerator — scan schemas and generate benchmark questions via GPT-4o."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from fabriceval.config import FabricEvalConfig
from fabriceval.lakehouse.connector import FabricConnector

logger = logging.getLogger(__name__)

# Question category mix by domain — Education is the default
_EDUCATION_CATEGORIES = [
    "Enrollment", "Performance", "Attendance", "Finance", "Faculty", "Operations"
]

_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert data analyst specializing in {domain} analytics using Microsoft Fabric.

Given one or more table schemas with sample values, generate evaluation questions that test
a Data Agent's ability to query and interpret {domain} data accurately.

Return ONLY valid JSON — a JSON array of question objects. Each object must have exactly:
  question_text : string  — a natural-language business question
  category      : string  — one of: {categories}
  difficulty    : string  — one of: easy, medium, hard
  draft_sql     : string  — syntactically correct Spark SQL / T-SQL answering the question
  confidence    : number  — your confidence in the SQL correctness (0.0–1.0)

Distribution requirements:
  Difficulty : 30% easy, 50% medium, 20% hard
  Question types : 30% aggregations, 25% filters, 20% joins, 15% trends, 10% rankings

Per difficulty:
  easy   — single table, simple COUNT/SUM/filter
  medium — GROUP BY, HAVING, or simple two-table JOIN
  hard   — multi-table JOIN, subquery, window function, or time-series trend

Do NOT include markdown fences, code blocks, comments, or text outside the JSON array.
"""

_USER_PROMPT_TEMPLATE = """\
Generate {n} diverse evaluation questions for a {domain} analytics system.

Schema context:
{schema_context}

Return a JSON array of exactly {n} question objects.
"""


@dataclass
class GeneratedQuestion:
    """A single benchmark question candidate produced by GPT-4o."""

    question_id: str
    question_text: str
    category: str
    difficulty: str
    draft_sql: str
    confidence: float
    table_names: list[str]
    generated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict (for Delta writes and display)."""
        return {
            "question_id": self.question_id,
            "question_text": self.question_text,
            "category": self.category,
            "difficulty": self.difficulty,
            "draft_sql": self.draft_sql,
            "confidence": self.confidence,
            "table_names": self.table_names,
            "generated_at": self.generated_at.isoformat(),
            "is_active": False,
            "created_by": "gpt4o-auto",
            "version": 1,
        }


class GroundTruthGenerator:
    """Generate benchmark question candidates using GPT-4o from table schema context.

    Workflow::

        connector.connect()
        gen = GroundTruthGenerator(config, connector)
        schema = gen.scan_schema(["students", "courses", "enrollment"])
        questions = gen.generate_questions(schema, domain="Education", n_per_table=5)
    """

    def __init__(self, config: FabricEvalConfig, connector: FabricConnector) -> None:
        self._config = config
        self._connector = connector
        self._client = self._build_client()

    def scan_schema(self, table_names: list[str]) -> dict[str, Any]:
        """Inspect each table and return a structured schema dict.

        Args:
            table_names: Tables to describe.

        Returns:
            ``{table_name: {columns: [{name, type, nullable}], sample_values: {col: [vals]}}}``
        """
        schema: dict[str, Any] = {}
        for table in table_names:
            try:
                table_info = self._connector.describe_table(table)
                schema[table] = table_info
                logger.debug("Scanned schema for %s: %d columns", table, len(table_info["columns"]))
            except Exception as exc:
                logger.warning("Could not describe table '%s': %s", table, exc)
                schema[table] = {"columns": [], "row_count": -1, "sample_values": {}}
        return schema

    def generate_questions(
        self,
        schema: dict[str, Any],
        domain: str = "Education",
        n_per_table: int = 10,
    ) -> list[GeneratedQuestion]:
        """Generate benchmark question candidates from the provided schema.

        Args:
            schema: Output of :meth:`scan_schema` — ``{table: {columns, sample_values}}``.
            domain: Business domain label (e.g. ``"Education"``, ``"Finance"``,
                ``"Healthcare"``).  Used to tailor categories and question wording.
            n_per_table: Approximate questions to generate per table.  The actual
                request sends all tables at once; the total is ``n_per_table * len(schema)``.

        Returns:
            List of :class:`GeneratedQuestion` instances ready for validation and review.
        """
        if not schema:
            raise ValueError("schema must contain at least one table.")

        table_names = list(schema.keys())
        n_total = n_per_table * len(table_names)
        categories = _EDUCATION_CATEGORIES if domain == "Education" else [
            "Analysis", "Reporting", "Aggregation", "Filtering", "Trend", "Ranking"
        ]

        schema_context = self._format_schema_context(schema)
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            domain=domain,
            categories=", ".join(categories),
        )
        user_prompt = _USER_PROMPT_TEMPLATE.format(
            n=n_total,
            domain=domain,
            schema_context=schema_context,
        )

        logger.info(
            "Generating %d questions for domain=%s from %d table(s)",
            n_total, domain, len(table_names),
        )
        raw_json = self._call_gpt4o(system_prompt, user_prompt)
        questions = self._parse_questions(raw_json, table_names, n_total)
        logger.info("Parsed %d valid question candidates", len(questions))
        return questions

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_schema_context(self, schema: dict[str, Any]) -> str:
        """Format the schema dict as a human-readable prompt context."""
        parts: list[str] = []
        for table, info in schema.items():
            columns = info.get("columns", [])
            row_count = info.get("row_count", "?")
            sample_values = info.get("sample_values", {})

            lines = [f"Table: {table}  (~{row_count:,} rows)" if isinstance(row_count, int) and row_count >= 0
                     else f"Table: {table}"]
            lines.append("  Columns:")
            for col in columns:
                name = col.get("name", col.get("column_name", "?"))
                dtype = col.get("type", col.get("data_type", "?"))
                samples = sample_values.get(name, [])
                sample_str = ", ".join(str(s) for s in samples[:5]) if samples else "N/A"
                nullable = "NULL" if col.get("nullable", True) else "NOT NULL"
                lines.append(f"    - {name} ({dtype}, {nullable})  [samples: {sample_str}]")
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    def _call_gpt4o(self, system_prompt: str, user_prompt: str) -> str:
        """Call Azure OpenAI and return raw text response."""
        try:
            response = self._client.chat.completions.create(
                model=self._config.azure_openai_deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=4096,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content or "[]"
        except Exception as exc:
            raise RuntimeError(f"GPT-4o question generation failed: {exc}") from exc

    def _parse_questions(
        self,
        raw_json: str,
        table_names: list[str],
        expected: int,
    ) -> list[GeneratedQuestion]:
        """Parse GPT-4o JSON into a list of :class:`GeneratedQuestion`."""
        raw_json = raw_json.strip()
        if raw_json.startswith("```"):
            raw_json = "\n".join(
                line for line in raw_json.split("\n") if not line.startswith("```")
            ).strip()

        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            logger.error("JSON parse failed: %s | raw: %.300s", exc, raw_json)
            return []

        # Unwrap envelope {"questions": [...]} if present
        if isinstance(parsed, dict):
            for key in ("questions", "items", "results", "data"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
            else:
                parsed = list(parsed.values())[0] if parsed else []

        if not isinstance(parsed, list):
            logger.warning("Unexpected response structure: %s", type(parsed))
            return []

        now = datetime.now(timezone.utc)
        required = {"question_text", "category", "difficulty", "draft_sql"}
        results: list[GeneratedQuestion] = []
        for item in parsed:
            if not isinstance(item, dict) or not required.issubset(item.keys()):
                continue
            results.append(
                GeneratedQuestion(
                    question_id=str(uuid.uuid4()),
                    question_text=str(item["question_text"]).strip(),
                    category=str(item["category"]).strip(),
                    difficulty=str(item["difficulty"]).lower().strip(),
                    draft_sql=str(item["draft_sql"]).strip(),
                    confidence=float(item.get("confidence", 0.8)),
                    table_names=table_names,
                    generated_at=now,
                )
            )
        if len(results) < expected:
            logger.warning("Got %d questions, expected %d", len(results), expected)
        return results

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
                "openai>=1.30.0 is required for GroundTruthGenerator."
            ) from exc
