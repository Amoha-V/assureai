"""
AssureAI Core Types
Defines all shared data structures, enums, and protocols across the framework.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Union, runtime_checkable


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RepairStrategy(str, Enum):
    RETRY = "retry"
    REPHRASE = "rephrase"
    CONSTRAIN = "constrain"
    FALLBACK = "fallback"
    ESCALATE = "escalate"


class PolicyAction(str, Enum):
    APPROVE = "approve"
    REPAIR = "repair"
    REJECT = "reject"
    ESCALATE = "escalate"
    FLAG = "flag"


class GuardrailType(str, Enum):
    INPUT = "input"
    OUTPUT = "output"


# ---------------------------------------------------------------------------
# Core Data Classes
# ---------------------------------------------------------------------------

@dataclass
class Message:
    """A single LLM message."""
    role: str  # "user" | "assistant" | "system"
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMRequest:
    """Standardised request envelope."""
    messages: List[Message]
    model: str = "unknown"
    temperature: float = 0.7
    max_tokens: int = 2048
    extra_params: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LLMResponse:
    """Standardised response envelope."""
    content: str
    model: str = "unknown"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Violation:
    """A single guardrail or policy violation."""
    code: str
    message: str
    severity: Severity
    field: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


@dataclass
class GuardrailResult:
    """Result from a guardrail check."""
    passed: bool
    violations: List[Violation] = field(default_factory=list)
    modified_content: Optional[str] = None  # For masking / sanitisation
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeScore:
    """Score from a single judge."""
    judge_id: str
    dimension: str
    score: float          # 0.0 – 1.0
    confidence: float     # 0.0 – 1.0
    reasoning: str = ""
    passed: bool = True
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrustScore:
    """Aggregated trust / confidence score."""
    overall: float          # 0.0 – 1.0
    breakdown: Dict[str, float] = field(default_factory=dict)
    weighted: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyEvaluation:
    """Result of evaluating a policy against judge scores."""
    action: PolicyAction
    passed: bool
    failed_rules: List[str] = field(default_factory=list)
    repair_strategy: Optional[RepairStrategy] = None
    message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RepairAttempt:
    """One self-repair iteration."""
    attempt_number: int
    strategy: RepairStrategy
    original_response: str
    repaired_response: str
    trust_score_before: float
    trust_score_after: float
    success: bool
    latency_ms: float = 0.0


@dataclass
class AssuranceResult:
    """
    The complete output from one full AssureAI pipeline run.
    This is what callers receive back.
    """
    request_id: str
    final_response: str
    approved: bool

    # Per-stage results
    input_guardrail: Optional[GuardrailResult] = None
    output_guardrail: Optional[GuardrailResult] = None
    judge_scores: List[JudgeScore] = field(default_factory=list)
    trust_score: Optional[TrustScore] = None
    policy_evaluation: Optional[PolicyEvaluation] = None
    repair_attempts: List[RepairAttempt] = field(default_factory=list)

    # Observability
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    violations: List[Violation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Protocols (Interfaces)
# ---------------------------------------------------------------------------

@runtime_checkable
class LLMBackend(Protocol):
    """Protocol that any LLM adapter must satisfy."""
    async def generate(self, request: LLMRequest) -> LLMResponse: ...
    def model_name(self) -> str: ...


@runtime_checkable
class Guardrail(Protocol):
    """Protocol for a single guardrail check."""
    @property
    def guardrail_id(self) -> str: ...
    @property
    def guardrail_type(self) -> GuardrailType: ...
    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult: ...


@runtime_checkable
class Judge(Protocol):
    """Protocol for a single LLM judge."""
    @property
    def judge_id(self) -> str: ...
    @property
    def dimension(self) -> str: ...
    async def evaluate(
        self,
        request: LLMRequest,
        response: LLMResponse,
        context: Dict[str, Any],
    ) -> JudgeScore: ...


@runtime_checkable
class TrustScorer(Protocol):
    """Protocol for trust score aggregation."""
    def compute(
        self,
        scores: List[JudgeScore],
        weights: Dict[str, float],
    ) -> TrustScore: ...


@runtime_checkable
class PolicyEngine(Protocol):
    """Protocol for policy evaluation."""
    def evaluate(
        self,
        trust_score: TrustScore,
        judge_scores: List[JudgeScore],
        violations: List[Violation],
    ) -> PolicyEvaluation: ...


@runtime_checkable
class RepairEngine(Protocol):
    """Protocol for adaptive self-repair."""
    async def repair(
        self,
        request: LLMRequest,
        response: LLMResponse,
        evaluation: PolicyEvaluation,
        judge_scores: List[JudgeScore],
        context: Dict[str, Any],
    ) -> tuple[LLMResponse, List[RepairAttempt]]: ...


@runtime_checkable
class TelemetryBackend(Protocol):
    """Protocol for observability sinks."""
    async def record(self, result: AssuranceResult, context: Dict[str, Any]) -> None: ...


# Callable type for custom validator functions
ValidatorFn = Callable[[str, Dict[str, Any]], GuardrailResult]
JudgeFn = Callable[[LLMRequest, LLMResponse, Dict[str, Any]], JudgeScore]
