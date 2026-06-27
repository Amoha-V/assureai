"""
AssureAI — Runtime AI Assurance Framework
==========================================

A pluggable, model-agnostic AI quality assurance layer that wraps any LLM
or agent framework with guardrails, judges, trust scoring, policy evaluation,
adaptive self-repair, and observability.

Quick start:
    from assureai import AssureAI, assure
    from assureai.adapters import OllamaAdapter
    from assureai.judges import CorrectnessJudge, SafetyJudge

    llm = OllamaAdapter("llama3.2")
    ai = AssureAI(llm, console_telemetry=True)
    ai.add_judge(CorrectnessJudge())
    ai.add_judge(SafetyJudge())

    result = await ai.invoke("Explain quantum entanglement simply.")
    print(result.final_response)
    print(f"Trust: {result.trust_score.overall:.2f}")
"""

from .pipeline import AssureAI, AssuredLLM, assure
from .core import (
    Message, LLMRequest, LLMResponse, AssuranceResult, JudgeScore, TrustScore,
    PolicyEvaluation, RepairAttempt, Violation, GuardrailResult,
    Severity, PolicyAction, RepairStrategy, GuardrailType,
    AssureAIError, GuardrailBlockedError, PolicyRejectedError, RepairExhaustedError,
)
from .adapters import (
    MockAdapter, CallableAdapter, AnthropicAdapter, OpenAIAdapter,
    OllamaAdapter, LiteLLMAdapter, GeminiAdapter, LangChainAdapter,
)
from .guardrails import (
    GuardrailEngine, PromptInjectionGuardrail, JailbreakGuardrail,
    PIIMaskingGuardrail, ToxicityGuardrail, SchemaValidationGuardrail,
    LengthGuardrail, CustomValidatorGuardrail,
    default_input_guardrail_engine, default_output_guardrail_engine,
)
from .judges import (
    JudgeRegistry, CorrectnessJudge, ReasoningJudge, HallucinationJudge,
    RAGFaithfulnessJudge, CodeQualityJudge, SafetyJudge, ComplianceJudge, CustomJudge,
)
from .policy import (
    Policy, PolicyEvaluator, load_policy_from_yaml, load_policy_from_dict, default_policy,
)
from .trust import (
    WeightedAverageTrustScorer, MinimumTrustScorer, GeometricMeanTrustScorer,
)
from .repair import AdaptiveRepairEngine
from .telemetry import (
    TelemetryManager, LoggingTelemetry, ConsoleTelemetry,
    JSONFileTelemetry, InMemoryTelemetry,
)

__version__ = "0.1.0"
__author__ = "AssureAI"

__all__ = [
    # Pipeline
    "AssureAI", "AssuredLLM", "assure",
    # Core types
    "Message", "LLMRequest", "LLMResponse", "AssuranceResult",
    "JudgeScore", "TrustScore", "PolicyEvaluation", "RepairAttempt",
    "Violation", "GuardrailResult",
    "Severity", "PolicyAction", "RepairStrategy", "GuardrailType",
    # Exceptions
    "AssureAIError", "GuardrailBlockedError", "PolicyRejectedError", "RepairExhaustedError",
    # Adapters
    "MockAdapter", "CallableAdapter", "AnthropicAdapter", "OpenAIAdapter",
    "OllamaAdapter", "LiteLLMAdapter", "GeminiAdapter", "LangChainAdapter",
    # Guardrails
    "GuardrailEngine", "PromptInjectionGuardrail", "JailbreakGuardrail",
    "PIIMaskingGuardrail", "ToxicityGuardrail", "SchemaValidationGuardrail",
    "LengthGuardrail", "CustomValidatorGuardrail",
    "default_input_guardrail_engine", "default_output_guardrail_engine",
    # Judges
    "JudgeRegistry", "CorrectnessJudge", "ReasoningJudge", "HallucinationJudge",
    "RAGFaithfulnessJudge", "CodeQualityJudge", "SafetyJudge", "ComplianceJudge", "CustomJudge",
    # Policy
    "Policy", "PolicyEvaluator", "load_policy_from_yaml", "load_policy_from_dict", "default_policy",
    # Trust
    "WeightedAverageTrustScorer", "MinimumTrustScorer", "GeometricMeanTrustScorer",
    # Repair
    "AdaptiveRepairEngine",
    # Telemetry
    "TelemetryManager", "LoggingTelemetry", "ConsoleTelemetry",
    "JSONFileTelemetry", "InMemoryTelemetry",
]
