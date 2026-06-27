"""
AssureAI Adaptive Self-Repair Engine
--------------------------------------
Analyses judge feedback and autonomously regenerates/improves responses.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from ..core.types import (
    LLMBackend, LLMRequest, LLMResponse, Message,
    JudgeScore, PolicyEvaluation, RepairAttempt, RepairStrategy,
)
from ..core.exceptions import RepairExhaustedError
from ..judges.engine import JudgeRegistry
from ..trust.engine import DefaultTrustScorer
from ..policy.engine import PolicyEvaluator


# ---------------------------------------------------------------------------
# Repair Prompt Templates
# ---------------------------------------------------------------------------

_REPAIR_PROMPTS: Dict[RepairStrategy, str] = {
    RepairStrategy.RETRY: (
        "The previous response did not meet quality standards. "
        "Please regenerate it carefully.\n\n"
        "Original response:\n{original}\n\n"
        "Quality issues:\n{feedback}\n\n"
        "Provide an improved response:"
    ),
    RepairStrategy.REPHRASE: (
        "The previous response had quality issues. Please rewrite it to address the following:\n\n"
        "Issues:\n{feedback}\n\n"
        "Original response to improve:\n{original}\n\n"
        "Rewritten response (keep content but fix the issues):"
    ),
    RepairStrategy.CONSTRAIN: (
        "IMPORTANT CONSTRAINTS for your response:\n{feedback}\n\n"
        "User question: {question}\n\n"
        "Provide a new response that strictly adheres to these constraints. "
        "Be concise and accurate. Do not include harmful, incorrect, or non-compliant content."
    ),
    RepairStrategy.FALLBACK: (
        "I need a safe, conservative, and accurate response to the following question. "
        "Previous attempts did not meet quality standards.\n\n"
        "Question: {question}\n\n"
        "Provide a clear, factual, and helpful response. "
        "If you are uncertain about something, say so explicitly."
    ),
    RepairStrategy.ESCALATE: (
        "This question requires a high-quality, carefully considered response.\n\n"
        "Question: {question}\n\n"
        "Previous issues: {feedback}\n\n"
        "Please provide the most accurate and thoughtful response you can."
    ),
}


def _build_feedback_string(judge_scores: List[JudgeScore]) -> str:
    failed = [js for js in judge_scores if not js.passed]
    if not failed:
        return "General quality improvement needed."
    lines = []
    for js in failed:
        lines.append(f"- [{js.dimension.upper()}] Score {js.score:.2f}: {js.reasoning}")
    return "\n".join(lines)


def _build_repair_prompt(
    strategy: RepairStrategy,
    original_response: str,
    question: str,
    judge_scores: List[JudgeScore],
) -> str:
    template = _REPAIR_PROMPTS.get(strategy, _REPAIR_PROMPTS[RepairStrategy.REPHRASE])
    feedback = _build_feedback_string(judge_scores)
    return template.format(
        original=original_response,
        feedback=feedback,
        question=question,
    )


# ---------------------------------------------------------------------------
# Repair Engine
# ---------------------------------------------------------------------------

class AdaptiveRepairEngine:
    """
    Automatically repairs LLM responses that fail quality checks.

    Flow per attempt:
      1. Build repair prompt based on strategy + judge feedback
      2. Re-invoke the LLM
      3. Re-evaluate with the judge registry
      4. Recompute trust score
      5. If threshold met → return repaired response
      6. If max attempts hit → raise or return best attempt
    """

    def __init__(
        self,
        judge_registry: JudgeRegistry,
        policy_evaluator: PolicyEvaluator,
        trust_scorer: Optional[Any] = None,
        raise_on_exhausted: bool = False,
    ):
        self._judges = judge_registry
        self._policy = policy_evaluator
        self._trust_scorer = trust_scorer or DefaultTrustScorer()
        self._raise = raise_on_exhausted

    async def repair(
        self,
        llm: LLMBackend,
        request: LLMRequest,
        response: LLMResponse,
        evaluation: PolicyEvaluation,
        judge_scores: List[JudgeScore],
        context: Dict[str, Any],
    ) -> Tuple[LLMResponse, List[RepairAttempt]]:
        policy = self._policy.policy
        max_attempts = policy.retry.max_attempts
        strategy = evaluation.repair_strategy or policy.retry.strategy
        question = request.messages[-1].content if request.messages else ""

        attempts: List[RepairAttempt] = []
        current_response = response
        current_scores = judge_scores
        current_trust = self._trust_scorer.compute(judge_scores, policy.judge_weights)

        for attempt_num in range(1, max_attempts + 1):
            t0 = time.monotonic()

            # Build repair prompt
            repair_prompt = _build_repair_prompt(
                strategy, current_response.content, question, current_scores
            )

            # Create repair request (inject repair instruction into messages)
            repair_messages = list(request.messages) + [
                Message(role="assistant", content=current_response.content),
                Message(role="user", content=repair_prompt),
            ]
            repair_request = LLMRequest(
                messages=repair_messages,
                model=request.model,
                temperature=max(0.0, request.temperature - 0.1 * attempt_num),  # Lower temp each retry
                max_tokens=request.max_tokens,
                extra_params=request.extra_params,
            )

            repaired_resp = await llm.generate(repair_request)
            latency = (time.monotonic() - t0) * 1000

            # Re-evaluate
            new_scores = await self._judges.evaluate_all(request, repaired_resp, context)
            new_trust = self._trust_scorer.compute(new_scores, policy.judge_weights)
            new_eval = self._policy.evaluate(new_trust, new_scores, [])

            attempt = RepairAttempt(
                attempt_number=attempt_num,
                strategy=strategy,
                original_response=current_response.content,
                repaired_response=repaired_resp.content,
                trust_score_before=current_trust.overall,
                trust_score_after=new_trust.overall,
                success=new_eval.passed,
                latency_ms=latency,
            )
            attempts.append(attempt)

            if new_eval.passed:
                return repaired_resp, attempts

            # If trust is catastrophically low, switch to fallback strategy
            if new_trust.overall < 0.3 and strategy != RepairStrategy.FALLBACK:
                strategy = RepairStrategy.FALLBACK

            current_response = repaired_resp
            current_scores = new_scores
            current_trust = new_trust

        # All attempts exhausted
        if self._raise:
            raise RepairExhaustedError(
                f"All {max_attempts} repair attempts failed. "
                f"Best trust score: {current_trust.overall:.2f}"
            )

        # Return the best response we managed (last repaired)
        return current_response, attempts
