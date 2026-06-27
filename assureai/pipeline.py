"""
AssureAI Pipeline
-----------------
Orchestrates the full assurance pipeline:

  Input Guardrails
    → LLM Generate
      → Output Guardrails
        → Judge Registry
          → Trust Scoring
            → Policy Evaluation
              → Adaptive Repair (if needed)
                → Telemetry
                  → AssuranceResult

Entry points:
  - AssureAI.invoke(prompt, **context) -> AssuranceResult
  - assure(llm) -> AssuredLLM          (wraps any LLMBackend)
"""
from __future__ import annotations

import time
import uuid
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Union

from .core.types import (
    AssuranceResult, GuardrailResult, JudgeScore, LLMBackend,
    LLMRequest, LLMResponse, Message, PolicyAction, TrustScore, Violation,
)
from .core.exceptions import GuardrailBlockedError, PolicyRejectedError
from .guardrails.engine import (
    GuardrailEngine, default_input_guardrail_engine, default_output_guardrail_engine,
)
from .judges.engine import JudgeRegistry
from .policy.engine import Policy, PolicyEvaluator, default_policy
from .trust.engine import DefaultTrustScorer, WeightedAverageTrustScorer
from .repair.engine import AdaptiveRepairEngine
from .telemetry.engine import TelemetryManager, ConsoleTelemetry


# ---------------------------------------------------------------------------
# Cost estimation (per 1M tokens — very approximate defaults)
# ---------------------------------------------------------------------------

_COST_PER_1M: Dict[str, Dict[str, float]] = {
    "claude": {"input": 3.0, "output": 15.0},
    "gpt-4o": {"input": 2.5, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-3.5": {"input": 0.5, "output": 1.5},
    "gemini": {"input": 0.35, "output": 1.05},
    "ollama": {"input": 0.0, "output": 0.0},
    "mock": {"input": 0.0, "output": 0.0},
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    model_lower = model.lower()
    rates = _COST_PER_1M.get("gpt-4o-mini")  # default
    for key, r in _COST_PER_1M.items():
        if key in model_lower:
            rates = r
            break
    if rates is None:
        return 0.0
    return (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1_000_000


# ---------------------------------------------------------------------------
# AssureAI — the main pipeline class
# ---------------------------------------------------------------------------

class AssureAI:
    """
    The central AssureAI pipeline.

    Usage:
        ai = AssureAI(llm=OllamaAdapter("llama3.2"))
        result = await ai.invoke("What is the capital of France?")
        print(result.final_response)
    """

    def __init__(
        self,
        llm: LLMBackend,
        *,
        judge_llm: Optional[LLMBackend] = None,
        input_guardrails: Optional[GuardrailEngine] = None,
        output_guardrails: Optional[GuardrailEngine] = None,
        judge_registry: Optional[JudgeRegistry] = None,
        policy: Optional[Policy] = None,
        policy_evaluator: Optional[PolicyEvaluator] = None,
        trust_scorer: Optional[Any] = None,
        telemetry: Optional[TelemetryManager] = None,
        enable_repair: bool = True,
        raise_on_rejected: bool = False,
        raise_on_repair_exhausted: bool = False,
        console_telemetry: bool = False,
    ):
        self._llm = llm
        self._judge_llm = judge_llm or llm  # Use same LLM as judge unless overridden

        # Guardrails
        self._input_guardrails = input_guardrails or default_input_guardrail_engine()
        self._output_guardrails = output_guardrails or default_output_guardrail_engine()

        # Judges
        self._judge_registry = judge_registry or JudgeRegistry()
        self._judge_registry.inject_llm(self._judge_llm)

        # Policy
        _policy = policy or default_policy()
        self._policy_evaluator = policy_evaluator or PolicyEvaluator(_policy)
        self._trust_scorer = trust_scorer or DefaultTrustScorer()

        # Repair
        self._enable_repair = enable_repair
        self._repair_engine = AdaptiveRepairEngine(
            judge_registry=self._judge_registry,
            policy_evaluator=self._policy_evaluator,
            trust_scorer=self._trust_scorer,
            raise_on_exhausted=raise_on_repair_exhausted,
        )

        # Telemetry
        self._telemetry = telemetry or TelemetryManager()
        if console_telemetry:
            self._telemetry.add_sink("console", ConsoleTelemetry())

        self._raise_on_rejected = raise_on_rejected

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def invoke(
        self,
        prompt: Union[str, List[Message], LLMRequest],
        *,
        system: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AssuranceResult:
        """
        Run the full assurance pipeline.

        Args:
            prompt: Plain string, list of Messages, or a pre-built LLMRequest.
            system:  Optional system prompt (prepended as a system message).
            context: Arbitrary context dict passed to guardrails & judges.
                     Keys of interest:
                       - "schema"      : JSON schema for SchemaValidationGuardrail
                       - "rag_context" : RAG documents for RAGFaithfulnessJudge
            model:   Override the model for this request.
            temperature: Override temperature.
            max_tokens:  Override max tokens.

        Returns:
            AssuranceResult — always returned (never raises unless configured to).
        """
        t_start = time.monotonic()
        ctx = context or {}
        request_id = str(uuid.uuid4())

        # --- Build LLMRequest ---
        request = self._build_request(prompt, system, model, temperature, max_tokens)
        request = LLMRequest(
            messages=request.messages,
            model=model or self._llm.model_name(),
            temperature=temperature if temperature is not None else request.temperature,
            max_tokens=max_tokens or request.max_tokens,
            extra_params=request.extra_params,
            request_id=request_id,
        )

        all_violations: List[Violation] = []

        # ---- 1. Input Guardrails ----
        user_content = request.messages[-1].content if request.messages else ""
        input_gr = await self._input_guardrails.run_input(user_content, ctx)
        all_violations.extend(input_gr.violations)

        if not input_gr.passed:
            result = self._build_blocked_result(
                request_id, input_gr, all_violations, t_start,
                reason="Input guardrail blocked the request.",
            )
            await self._telemetry.record(result, ctx)
            if self._raise_on_rejected:
                raise GuardrailBlockedError("Input guardrail blocked the request.", all_violations)
            return result

        # Apply any content modifications (e.g., sanitised input)
        if input_gr.modified_content:
            request.messages[-1] = Message(
                role=request.messages[-1].role,
                content=input_gr.modified_content,
            )

        # ---- 2. LLM Generate ----
        llm_response = await self._llm.generate(request)

        # ---- 3. Output Guardrails ----
        output_gr = await self._output_guardrails.run_output(llm_response.content, ctx)
        all_violations.extend(output_gr.violations)

        if output_gr.modified_content:
            llm_response = LLMResponse(
                content=output_gr.modified_content,
                model=llm_response.model,
                prompt_tokens=llm_response.prompt_tokens,
                completion_tokens=llm_response.completion_tokens,
                latency_ms=llm_response.latency_ms,
                raw=llm_response.raw,
                metadata=llm_response.metadata,
            )

        # ---- 4. Judge Registry ----
        judge_scores: List[JudgeScore] = await self._judge_registry.evaluate_all(
            request, llm_response, ctx
        )

        # ---- 5. Trust Scoring ----
        weights = self._policy_evaluator.policy.judge_weights
        trust_score: TrustScore = self._trust_scorer.compute(judge_scores, weights)

        # ---- 6. Policy Evaluation ----
        policy_eval = self._policy_evaluator.evaluate(trust_score, judge_scores, all_violations)

        repair_attempts = []

        # ---- 7. Adaptive Repair ----
        if not policy_eval.passed and self._enable_repair and policy_eval.action == PolicyAction.REPAIR:
            llm_response, repair_attempts = await self._repair_engine.repair(
                llm=self._llm,
                request=request,
                response=llm_response,
                evaluation=policy_eval,
                judge_scores=judge_scores,
                context=ctx,
            )
            # Recompute trust after repair
            judge_scores = await self._judge_registry.evaluate_all(request, llm_response, ctx)
            trust_score = self._trust_scorer.compute(judge_scores, weights)
            policy_eval = self._policy_evaluator.evaluate(trust_score, judge_scores, all_violations)

        approved = policy_eval.passed and output_gr.passed

        # ---- 8. Build result ----
        total_latency = (time.monotonic() - t_start) * 1000
        total_prompt = llm_response.prompt_tokens + sum(
            r.attempt_number * 50 for r in repair_attempts  # rough estimate for repair calls
        )
        total_completion = llm_response.completion_tokens

        result = AssuranceResult(
            request_id=request_id,
            final_response=llm_response.content,
            approved=approved,
            input_guardrail=input_gr,
            output_guardrail=output_gr,
            judge_scores=judge_scores,
            trust_score=trust_score,
            policy_evaluation=policy_eval,
            repair_attempts=repair_attempts,
            total_latency_ms=total_latency,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            estimated_cost_usd=_estimate_cost(request.model, total_prompt, total_completion),
            violations=all_violations,
        )

        # ---- 9. Telemetry ----
        await self._telemetry.record(result, ctx)

        if self._raise_on_rejected and not approved:
            raise PolicyRejectedError(policy_eval.message, policy_eval)

        return result

    # ------------------------------------------------------------------
    # Fluent builder helpers
    # ------------------------------------------------------------------

    def add_guardrail(self, guardrail: Any) -> "AssureAI":
        self._input_guardrails.add_guardrail(guardrail)
        return self

    def add_output_guardrail(self, guardrail: Any) -> "AssureAI":
        self._output_guardrails.add_guardrail(guardrail)
        return self

    def add_judge(self, judge: Any) -> "AssureAI":
        self._judge_registry.register(judge)
        self._judge_registry.inject_llm(self._judge_llm)
        return self

    def add_telemetry_sink(self, name: str, sink: Any) -> "AssureAI":
        self._telemetry.add_sink(name, sink)
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_request(
        self,
        prompt: Union[str, List[Message], LLMRequest],
        system: Optional[str],
        model: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
    ) -> LLMRequest:
        if isinstance(prompt, LLMRequest):
            return prompt

        messages: List[Message] = []
        if system:
            messages.append(Message(role="system", content=system))

        if isinstance(prompt, str):
            messages.append(Message(role="user", content=prompt))
        elif isinstance(prompt, list):
            messages.extend(prompt)
        else:
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")

        return LLMRequest(messages=messages)

    def _build_blocked_result(
        self,
        request_id: str,
        gr: GuardrailResult,
        violations: List[Violation],
        t_start: float,
        reason: str,
    ) -> AssuranceResult:
        from .core.types import PolicyEvaluation, PolicyAction
        return AssuranceResult(
            request_id=request_id,
            final_response=f"[BLOCKED] {reason}",
            approved=False,
            input_guardrail=gr,
            violations=violations,
            total_latency_ms=(time.monotonic() - t_start) * 1000,
            policy_evaluation=PolicyEvaluation(
                action=PolicyAction.REJECT,
                passed=False,
                message=reason,
            ),
        )


# ---------------------------------------------------------------------------
# AssuredLLM — thin wrapper (decorator pattern)
# ---------------------------------------------------------------------------

class AssuredLLM:
    """
    Wraps any LLMBackend so every call goes through the AssureAI pipeline.
    Usage:
        raw_llm = OllamaAdapter("llama3.2")
        safe_llm = assure(raw_llm)
        result = await safe_llm.generate(request)   # returns AssuranceResult
    """

    def __init__(self, pipeline: AssureAI):
        self._pipeline = pipeline

    async def generate(self, request: LLMRequest) -> AssuranceResult:
        return await self._pipeline.invoke(request)

    def model_name(self) -> str:
        return f"assured/{self._pipeline._llm.model_name()}"

    # Expose pipeline for advanced customisation
    @property
    def pipeline(self) -> AssureAI:
        return self._pipeline


# ---------------------------------------------------------------------------
# Public factory functions
# ---------------------------------------------------------------------------

def assure(
    llm: LLMBackend,
    *,
    policy: Optional[Policy] = None,
    judges: Optional[List[Any]] = None,
    console_telemetry: bool = False,
    **kwargs,
) -> AssuredLLM:
    """
    One-liner to wrap any LLM with the full assurance layer.

        llm = assure(OllamaAdapter("llama3.2"))
        result = await llm.generate(request)
    """
    judge_registry = JudgeRegistry()
    for j in (judges or []):
        judge_registry.register(j)

    pipeline = AssureAI(
        llm=llm,
        policy=policy,
        judge_registry=judge_registry,
        console_telemetry=console_telemetry,
        **kwargs,
    )
    return AssuredLLM(pipeline)
