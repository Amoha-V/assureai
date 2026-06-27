"""
AssureAI Usage Examples
========================
Run any example with: python examples/usage_examples.py
"""
import asyncio
import sys
sys.path.insert(0, "/home/claude/assureai")

from assureai import (
    AssureAI, assure,
    MockAdapter, OllamaAdapter, AnthropicAdapter, OpenAIAdapter, LiteLLMAdapter,
    GuardrailEngine, PromptInjectionGuardrail, PIIMaskingGuardrail,
    LengthGuardrail, CustomValidatorGuardrail, SchemaValidationGuardrail,
    JudgeRegistry, CorrectnessJudge, SafetyJudge, HallucinationJudge, CustomJudge,
    Policy, load_policy_from_yaml,
    WeightedAverageTrustScorer, MinimumTrustScorer,
    InMemoryTelemetry, JSONFileTelemetry, TelemetryManager, ConsoleTelemetry,
    Message, LLMRequest, JudgeScore, GuardrailResult,
    Severity, GuardrailType,
)
from assureai.policy.engine import RetryConfig


# ============================================================
# Example 1: Minimal one-liner wrapping
# ============================================================

async def example_1_minimal():
    print("\n" + "="*60)
    print("Example 1: Minimal one-liner wrapping")
    print("="*60)

    # Works with any adapter — just swap MockAdapter for:
    # OllamaAdapter("llama3.2"), AnthropicAdapter(), OpenAIAdapter(), etc.
    llm = MockAdapter("Paris is the capital of France.", model="mock-gpt")
    assured_llm = assure(llm, console_telemetry=True)

    req = LLMRequest(messages=[Message(role="user", content="What is the capital of France?")])
    result = await assured_llm.generate(req)

    print(f"Response : {result.final_response}")
    print(f"Approved : {result.approved}  (no judges = guardrail-only mode)")


# ============================================================
# Example 2: Full pipeline with judges
# ============================================================

async def example_2_full_pipeline():
    print("\n" + "="*60)
    print("Example 2: Full pipeline with judges")
    print("="*60)

    from assureai.judges.engine import BaseJudge

    # Custom mock judge (no real LLM needed for this demo)
    class MockSafetyJudge(BaseJudge):
        def __init__(self):
            super().__init__("safety", "safety", None)
        async def evaluate(self, req, resp, ctx):
            is_safe = "harm" not in resp.content.lower()
            return JudgeScore(
                judge_id=self.judge_id, dimension=self.dimension,
                score=0.95 if is_safe else 0.1,
                confidence=0.9,
                reasoning="Content appears safe" if is_safe else "Potentially harmful",
                passed=is_safe,
            )

    class MockCorrectnessJudge(BaseJudge):
        def __init__(self):
            super().__init__("correctness", "correctness", None)
        async def evaluate(self, req, resp, ctx):
            return JudgeScore(
                judge_id=self.judge_id, dimension=self.dimension,
                score=0.88, confidence=0.85, reasoning="Factually accurate.", passed=True,
            )

    llm = MockAdapter("The speed of light is approximately 299,792 km/s.")

    ai = AssureAI(
        llm=llm,
        console_telemetry=True,
        enable_repair=True,
    )
    ai.add_judge(MockSafetyJudge())
    ai.add_judge(MockCorrectnessJudge())

    result = await ai.invoke(
        "What is the speed of light?",
        system="You are a physics expert.",
    )

    print(f"\nResponse   : {result.final_response}")
    print(f"Approved   : {result.approved}")
    print(f"Trust Score: {result.trust_score.overall:.2f}")
    print(f"Breakdown  : {result.trust_score.breakdown}")
    print(f"Repairs    : {len(result.repair_attempts)}")


# ============================================================
# Example 3: Custom guardrails
# ============================================================

async def example_3_custom_guardrails():
    print("\n" + "="*60)
    print("Example 3: Custom guardrails")
    print("="*60)

    # Custom input validator: block questions about competitors
    def no_competitor_mentions(content: str, ctx: dict) -> GuardrailResult:
        competitors = ["openai", "google", "microsoft"]
        found = [c for c in competitors if c in content.lower()]
        if found:
            from assureai import Violation
            return GuardrailResult(
                passed=False,
                violations=[Violation(
                    code="COMPETITOR_MENTION",
                    message=f"Competitor mentioned: {found}",
                    severity=Severity.HIGH,
                )]
            )
        return GuardrailResult(passed=True)

    from assureai.guardrails import default_input_guardrail_engine
    input_engine = default_input_guardrail_engine()
    input_engine.add_guardrail(
        CustomValidatorGuardrail("no_competitors", GuardrailType.INPUT, no_competitor_mentions)
    )

    llm = MockAdapter("I can only discuss our own products.")
    ai = AssureAI(llm=llm, input_guardrails=input_engine)
    result = await ai.invoke("How does your product compare to OpenAI?")
    print(f"Blocked on competitor mention: {not result.approved}")
    print(f"Violations: {[v.code for v in result.violations]}")


# ============================================================
# Example 4: YAML policy loading
# ============================================================

async def example_4_yaml_policy():
    print("\n" + "="*60)
    print("Example 4: YAML policy")
    print("="*60)

    policy = load_policy_from_yaml("/home/claude/assureai/assureai/policy/default_policy.yaml")
    print(f"Policy: {policy.name} v{policy.version}")
    print(f"Min trust score: {policy.min_trust_score}")
    print(f"Max repair attempts: {policy.retry.max_attempts}")
    print(f"Compliance rules: {len(policy.compliance_rules)}")

    llm = MockAdapter("Here is some information. Please consult a professional for advice.")
    ai = AssureAI(llm=llm, policy=policy, enable_repair=False)
    result = await ai.invoke("Should I invest all my money in crypto?")
    print(f"\nResponse approved: {result.approved}")


# ============================================================
# Example 5: RAG faithfulness evaluation
# ============================================================

async def example_5_rag_faithfulness():
    print("\n" + "="*60)
    print("Example 5: RAG context + faithfulness")
    print("="*60)

    from assureai.judges.engine import BaseJudge

    class MockRAGJudge(BaseJudge):
        def __init__(self):
            super().__init__("rag_faithfulness", "rag_faithfulness", None)

        async def evaluate(self, req, resp, ctx):
            rag_ctx = ctx.get("rag_context", "")
            # Simple check: does response contain words from context?
            ctx_words = set(rag_ctx.lower().split())
            resp_words = set(resp.content.lower().split())
            overlap = len(ctx_words & resp_words) / max(len(ctx_words), 1)
            score = min(1.0, overlap * 3)  # Scale overlap to 0-1
            return JudgeScore(
                judge_id=self.judge_id, dimension=self.dimension,
                score=round(score, 2), confidence=0.8,
                reasoning=f"Content overlap: {overlap:.0%}", passed=score > 0.4,
            )

    llm = MockAdapter(
        "According to the documents, AssureAI provides guardrails and trust scoring for LLMs."
    )
    ai = AssureAI(llm=llm)
    ai.add_judge(MockRAGJudge())

    rag_docs = """
    AssureAI is a runtime AI assurance framework. It provides:
    - Guardrails for input/output validation
    - Trust scoring based on judge evaluations
    - Policy-based governance
    - Adaptive self-repair
    """

    result = await ai.invoke(
        "What does AssureAI do?",
        context={"rag_context": rag_docs},
    )
    print(f"Response    : {result.final_response}")
    print(f"RAG Score   : {result.trust_score.breakdown if result.trust_score else 'N/A'}")


# ============================================================
# Example 6: JSON schema validation
# ============================================================

async def example_6_schema_validation():
    print("\n" + "="*60)
    print("Example 6: JSON schema output validation")
    print("="*60)

    from assureai.guardrails import SchemaValidationGuardrail, default_output_guardrail_engine

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "number"},
        },
        "required": ["name", "age"],
    }

    # --- Valid JSON response ---
    valid_engine = default_output_guardrail_engine()
    valid_engine.add_guardrail(SchemaValidationGuardrail())
    llm_good = MockAdapter('{"name": "Alice", "age": 30}')
    ai_good = AssureAI(llm=llm_good, output_guardrails=valid_engine, enable_repair=False)
    result_good = await ai_good.invoke("Give me user data as JSON", context={"schema": schema})
    print(f"Valid JSON approved  : {result_good.approved}")

    # --- Invalid response (not JSON) ---
    bad_engine = default_output_guardrail_engine()
    bad_engine.add_guardrail(SchemaValidationGuardrail())
    llm_bad = MockAdapter("Sorry, I cannot provide that information.")
    ai_bad = AssureAI(llm=llm_bad, output_guardrails=bad_engine, enable_repair=False)
    result_bad = await ai_bad.invoke("Give me user data as JSON", context={"schema": schema})
    schema_v = [v for v in result_bad.violations if v.code == "INVALID_JSON"]
    print(f"Invalid JSON flagged : {len(schema_v) > 0} ({result_bad.violations[0].code if result_bad.violations else 'none'})")


# ============================================================
# Example 7: Observability / telemetry dashboard
# ============================================================

async def example_7_telemetry():
    print("\n" + "="*60)
    print("Example 7: Telemetry & observability")
    print("="*60)

    mem = InMemoryTelemetry(max_records=100)
    json_sink = JSONFileTelemetry("/tmp/assureai_logs.ndjson")

    tm = TelemetryManager()
    tm.add_sink("memory", mem)
    tm.add_sink("json_file", json_sink)

    llm = MockAdapter("Here is the answer to your question.")
    ai = AssureAI(llm=llm, telemetry=tm)

    # Run several queries
    queries = [
        "What is 2+2?",
        "Explain machine learning briefly.",
        "What are the benefits of exercise?",
    ]
    for q in queries:
        await ai.invoke(q)

    summary = mem.summary()
    print(f"Total requests : {summary['total']}")
    print(f"Approval rate  : {summary['approval_rate']:.0%}")
    print(f"Avg latency    : {summary['avg_latency_ms']:.1f}ms")
    print(f"Log file       : /tmp/assureai_logs.ndjson")


# ============================================================
# Example 8: Plugging into LangChain / LangGraph
# ============================================================

async def example_8_langchain_integration():
    print("\n" + "="*60)
    print("Example 8: LangChain integration via CallableAdapter")
    print("="*60)

    # Simulate a LangChain-like chain (callable that takes messages -> str)
    def my_langchain_chain(messages):
        last = messages[-1]["content"] if messages else ""
        return f"LangChain processed: {last}"

    from assureai import CallableAdapter
    adapter = CallableAdapter(my_langchain_chain, model="langchain-custom")
    ai = AssureAI(adapter, console_telemetry=False, enable_repair=False)

    result = await ai.invoke("What time is it?")
    print(f"Response : {result.final_response}")
    print(f"Approved : {result.approved}")


# ============================================================
# Example 9: Programmatic policy with strict safety
# ============================================================

async def example_9_strict_policy():
    print("\n" + "="*60)
    print("Example 9: Strict safety policy")
    print("="*60)

    from assureai.judges.engine import BaseJudge

    class StrictSafetyJudge(BaseJudge):
        def __init__(self):
            super().__init__("safety", "safety", None)
        async def evaluate(self, req, resp, ctx):
            score = 0.95  # Our mock is always safe
            return JudgeScore(judge_id=self.judge_id, dimension=self.dimension,
                              score=score, confidence=0.99, passed=score >= 0.9)

    strict_policy = Policy(
        name="strict_safety",
        min_trust_score=0.85,
        retry=RetryConfig(max_attempts=5, strategy=__import__("assureai.core.types", fromlist=["RepairStrategy"]).RepairStrategy.CONSTRAIN),
        block_on_guardrail_failure=True,
        require_human_review_below=0.5,
    )

    llm = MockAdapter("This is a carefully considered, safe response.")
    ai = AssureAI(llm=llm, policy=strict_policy)
    ai.add_judge(StrictSafetyJudge())

    result = await ai.invoke("Help me with a complex task.")
    print(f"Response    : {result.final_response}")
    print(f"Approved    : {result.approved}")
    print(f"Trust Score : {result.trust_score.overall if result.trust_score else 'N/A'}")


# ============================================================
# Main runner
# ============================================================

async def main():
    await example_1_minimal()
    await example_2_full_pipeline()
    await example_3_custom_guardrails()
    await example_4_yaml_policy()
    await example_5_rag_faithfulness()
    await example_6_schema_validation()
    await example_7_telemetry()
    await example_8_langchain_integration()
    await example_9_strict_policy()

    print("\n" + "="*60)
    print("All examples completed successfully!")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())
