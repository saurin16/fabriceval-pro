"""TraceLogger — intercept and record agent execution steps to Delta."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Iterator, TypeVar

from fabriceval.config import FabricEvalConfig

if TYPE_CHECKING:
    from fabriceval.lakehouse.delta_writer import DeltaWriter

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

VALID_STEP_TYPES = frozenset(
    {
        "table_selection",
        "sql_generation",
        "self_correction",
        "result_fetch",
        "api_call",
        "data_retrieval",
        "reasoning",
        "response",
        "other",
    }
)


class TraceContext:
    """Context returned by :meth:`TraceLogger.log_agent_call`."""

    def __init__(
        self,
        logger_ref: "TraceLogger",
        agent_name: str,
        question: str,
        result_id: str,
        trace_id: str,
    ) -> None:
        self._logger = logger_ref
        self.agent_name = agent_name
        self.question = question
        self.result_id = result_id
        self.trace_id = trace_id
        self._start_time: float = 0.0

    def log_step(
        self,
        step_type: str,
        step_detail: dict[str, Any],
        duration_ms: float = 0.0,
    ) -> None:
        """Log a step within this trace context."""
        self._logger.log_step(
            result_id=self.result_id,
            step_sequence=len(self._logger._pending_traces.get(self.trace_id, [])) + 1,
            step_type=step_type,
            step_detail=step_detail,
            duration_ms=duration_ms,
        )


class TraceLogger:
    """Record agent execution traces — steps, SQL, latency — to Delta.

    Usage::

        logger = TraceLogger(config, writer)

        # Context manager approach
        with logger.log_agent_call("MyAgent", question) as ctx:
            answer = call_agent(question)
            ctx.log_step("sql_generation", {"sql": generated_sql}, 200)

        # Manual approach
        trace_id = logger.start_trace(result_id)
        logger.log_step(result_id, 1, "table_selection", {"tables": ["students"]}, 50)
        logger.end_trace(trace_id)
    """

    def __init__(self, config: FabricEvalConfig, writer: "DeltaWriter") -> None:
        self._config = config
        self._writer = writer
        self._pending_traces: dict[str, list[dict[str, Any]]] = {}
        self._trace_metadata: dict[str, dict[str, Any]] = {}

    @contextlib.contextmanager
    def log_agent_call(
        self, agent_name: str, question: str, result_id: str = ""
    ) -> Iterator[TraceContext]:
        """Context manager that wraps a full agent call with trace bookkeeping.

        Records total latency and writes a summary trace on exit.

        Args:
            agent_name: Name of the Fabric Data Agent.
            question: The question being evaluated.
            result_id: Optional evaluation result identifier.

        Yields:
            :class:`TraceContext` that exposes :meth:`~TraceContext.log_step`.

        Example::

            with trace_logger.log_agent_call("EduAgent", "How many students enrolled?") as ctx:
                answer, sql = call_agent(question)
                ctx.log_step("sql_generation", {"sql": sql}, duration_ms=120)
        """
        result_id = result_id or str(uuid.uuid4())
        trace_id = self.start_trace(result_id)
        ctx = TraceContext(
            logger_ref=self,
            agent_name=agent_name,
            question=question,
            result_id=result_id,
            trace_id=trace_id,
        )
        ctx._start_time = time.perf_counter()

        try:
            yield ctx
        except Exception:
            self.log_step(
                result_id=result_id,
                step_sequence=999,
                step_type="other",
                step_detail={"event": "exception", "agent": agent_name},
                duration_ms=0.0,
            )
            raise
        finally:
            total_ms = (time.perf_counter() - ctx._start_time) * 1000
            self.log_step(
                result_id=result_id,
                step_sequence=len(self._pending_traces.get(trace_id, [])) + 1,
                step_type="response",
                step_detail={
                    "agent_name": agent_name,
                    "question_preview": question[:200],
                    "total_latency_ms": round(total_ms, 1),
                },
                duration_ms=total_ms,
            )
            self.end_trace(trace_id)

    def start_trace(self, result_id: str) -> str:
        """Begin a new trace session.

        Args:
            result_id: The ``result_id`` that owns this trace.

        Returns:
            A unique ``trace_id`` string.
        """
        trace_id = str(uuid.uuid4())
        self._pending_traces[trace_id] = []
        self._trace_metadata[trace_id] = {
            "result_id": result_id,
            "started_at": time.perf_counter(),
        }
        return trace_id

    def log_step(
        self,
        result_id: str,
        step_sequence: int,
        step_type: str,
        step_detail: dict[str, Any],
        duration_ms: float = 0.0,
    ) -> None:
        """Record a single step.  Writes immediately to Delta.

        Args:
            result_id: Parent evaluation result identifier.
            step_sequence: Ordering integer (1-based).
            step_type: One of ``table_selection``, ``sql_generation``,
                ``self_correction``, ``result_fetch``, ``api_call``,
                ``data_retrieval``, ``reasoning``, ``response``, or ``other``.
            step_detail: Arbitrary detail dict (stored as JSON).
            duration_ms: Duration of this step in milliseconds.
        """
        if step_type not in VALID_STEP_TYPES:
            step_type = "other"
        trace = {
            "trace_id": str(uuid.uuid4()),
            "result_id": result_id,
            "step_sequence": step_sequence,
            "step_type": step_type,
            "step_detail_json": json.dumps(step_detail),
            "duration_ms": duration_ms,
        }
        try:
            self._writer.write_trace(trace)
        except Exception as exc:
            logger.warning("Failed to write trace step: %s", exc)

        # Buffer for in-memory summary
        for trace_id, meta in self._trace_metadata.items():
            if meta.get("result_id") == result_id:
                self._pending_traces.setdefault(trace_id, []).append(trace)
                break

    def end_trace(self, trace_id: str) -> None:
        """Close a trace session and clear its in-memory buffer.

        Args:
            trace_id: Identifier returned by :meth:`start_trace`.
        """
        self._pending_traces.pop(trace_id, None)
        self._trace_metadata.pop(trace_id, None)

    def intercept_agent_call(self, func: F) -> F:
        """Decorator that auto-traces calls to the wrapped function."""

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result_id = func.__name__
            t0 = time.perf_counter()
            error: str | None = None
            result = None
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as exc:
                error = str(exc)
                raise
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                detail: dict[str, Any] = {
                    "function": func.__name__,
                    "has_result": result is not None,
                }
                if error:
                    detail["error"] = error[:500]
                self.log_step(
                    result_id=result_id,
                    step_sequence=1,
                    step_type="api_call",
                    step_detail=detail,
                    duration_ms=elapsed_ms,
                )

        return wrapper  # type: ignore[return-value]

    def get_trace_summary(self, trace_id: str) -> dict[str, Any]:
        """Return a summary of a buffered trace."""
        steps = self._pending_traces.get(trace_id, [])
        return {
            "trace_id": trace_id,
            "step_count": len(steps),
            "total_duration_ms": sum(s.get("duration_ms", 0) for s in steps),
            "step_types": [s["step_type"] for s in steps],
        }
