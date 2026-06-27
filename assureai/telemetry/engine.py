"""
AssureAI Telemetry & Observability Layer
-----------------------------------------
Pluggable telemetry backends + built-in sinks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.types import AssuranceResult, TelemetryBackend
from ..core.registry import Registry

logger = logging.getLogger("assureai.telemetry")


# ---------------------------------------------------------------------------
# Built-in Telemetry Sinks
# ---------------------------------------------------------------------------

class LoggingTelemetry:
    """Writes structured JSON logs via Python's logging module."""

    def __init__(self, level: int = logging.INFO):
        self._level = level

    async def record(self, result: AssuranceResult, context: Dict[str, Any]) -> None:
        payload = {
            "request_id": result.request_id,
            "approved": result.approved,
            "trust_score": result.trust_score.overall if result.trust_score else None,
            "total_latency_ms": result.total_latency_ms,
            "prompt_tokens": result.total_prompt_tokens,
            "completion_tokens": result.total_completion_tokens,
            "estimated_cost_usd": result.estimated_cost_usd,
            "repair_attempts": len(result.repair_attempts),
            "violations": len(result.violations),
            "timestamp": result.timestamp.isoformat(),
        }
        logger.log(self._level, "assureai.result %s", json.dumps(payload))


class ConsoleTelemetry:
    """Prints a human-readable summary to stdout."""

    async def record(self, result: AssuranceResult, context: Dict[str, Any]) -> None:
        status = "✅ APPROVED" if result.approved else "❌ REJECTED"
        trust = f"{result.trust_score.overall:.2f}" if result.trust_score else "N/A"
        print(
            f"\n{'='*60}\n"
            f"AssureAI | {status}\n"
            f"Request ID  : {result.request_id}\n"
            f"Trust Score : {trust}\n"
            f"Latency     : {result.total_latency_ms:.1f}ms\n"
            f"Tokens      : {result.total_prompt_tokens}p + {result.total_completion_tokens}c\n"
            f"Cost (est.) : ${result.estimated_cost_usd:.6f}\n"
            f"Repairs     : {len(result.repair_attempts)}\n"
            f"Violations  : {len(result.violations)}\n"
        )
        if result.trust_score and result.trust_score.breakdown:
            print("  Scores by dimension:")
            for dim, score in result.trust_score.breakdown.items():
                bar = "█" * int(score * 20)
                print(f"    {dim:<20} {score:.2f}  {bar}")
        print("=" * 60)


class JSONFileTelemetry:
    """Appends NDJSON records to a file."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    async def record(self, result: AssuranceResult, context: Dict[str, Any]) -> None:
        record = {
            "request_id": result.request_id,
            "approved": result.approved,
            "final_response_length": len(result.final_response),
            "trust_score": result.trust_score.overall if result.trust_score else None,
            "trust_breakdown": result.trust_score.breakdown if result.trust_score else {},
            "judge_scores": [
                {"judge": j.judge_id, "score": j.score, "passed": j.passed}
                for j in result.judge_scores
            ],
            "violations": [
                {"code": v.code, "severity": v.severity, "message": v.message}
                for v in result.violations
            ],
            "repair_attempts": len(result.repair_attempts),
            "total_latency_ms": result.total_latency_ms,
            "prompt_tokens": result.total_prompt_tokens,
            "completion_tokens": result.total_completion_tokens,
            "estimated_cost_usd": result.estimated_cost_usd,
            "timestamp": result.timestamp.isoformat(),
            "context_keys": list(context.keys()),
        }
        with open(self._path, "a") as f:
            f.write(json.dumps(record) + "\n")


class InMemoryTelemetry:
    """Stores results in-memory. Useful for testing and dashboards."""

    def __init__(self, max_records: int = 1000):
        self._records: List[Dict[str, Any]] = []
        self._max = max_records

    async def record(self, result: AssuranceResult, context: Dict[str, Any]) -> None:
        self._records.append({
            "result": result,
            "context": context,
            "recorded_at": datetime.utcnow().isoformat(),
        })
        if len(self._records) > self._max:
            self._records.pop(0)

    @property
    def records(self) -> List[Dict[str, Any]]:
        return list(self._records)

    def clear(self) -> None:
        self._records.clear()

    def summary(self) -> Dict[str, Any]:
        if not self._records:
            return {"total": 0}
        results = [r["result"] for r in self._records]
        approved = sum(1 for r in results if r.approved)
        avg_trust = sum(
            r.trust_score.overall for r in results if r.trust_score
        ) / max(len(results), 1)
        avg_latency = sum(r.total_latency_ms for r in results) / max(len(results), 1)
        return {
            "total": len(results),
            "approved": approved,
            "rejected": len(results) - approved,
            "approval_rate": approved / len(results),
            "avg_trust_score": round(avg_trust, 4),
            "avg_latency_ms": round(avg_latency, 2),
            "total_cost_usd": round(sum(r.estimated_cost_usd for r in results), 6),
        }


# ---------------------------------------------------------------------------
# Telemetry Manager (multi-sink fan-out)
# ---------------------------------------------------------------------------

class TelemetryManager:
    """
    Fan-out telemetry to multiple registered sinks in parallel.
    A sink failure never propagates to the main pipeline.
    """

    def __init__(self):
        self._sinks: Registry[TelemetryBackend] = Registry("telemetry_sinks")

    def add_sink(self, name: str, sink: TelemetryBackend) -> "TelemetryManager":
        self._sinks.register(name, sink)
        return self

    def remove_sink(self, name: str) -> None:
        self._sinks.unregister(name)

    async def record(self, result: AssuranceResult, context: Dict[str, Any]) -> None:
        sinks = self._sinks.get_all()
        if not sinks:
            return

        async def _safe_record(sink: TelemetryBackend) -> None:
            try:
                await sink.record(result, context)
            except Exception as e:
                logger.warning("Telemetry sink failed: %s", e)

        await asyncio.gather(*[_safe_record(s) for s in sinks])
