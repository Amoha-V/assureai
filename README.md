# AssureAI — Runtime AI Assurance Framework

**A pluggable, model-agnostic quality assurance layer for any LLM or agent framework.**
https://amoha-v.github.io/assureai/#io

AssureAI wraps your existing LLM with a complete assurance pipeline — guardrails, judges, trust scoring, policy governance, adaptive self-repair, and observability — with a single line of code.

```python
from assureai import assure
from assureai.adapters import OllamaAdapter

llm = assure(OllamaAdapter("llama3.2"))
result = await llm.generate(request)
print(result.final_response)   # guaranteed to pass your quality policy
print(result.trust_score.overall)  # 0.0 – 1.0
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         AssureAI Pipeline                           │
│                                                                     │
│  User Prompt                                                        │
│      │                                                              │
│      ▼                                                              │
│  ┌─────────────────────┐                                            │
│  │  Input Guardrails   │  ← Prompt injection, jailbreak, custom    │
│  └────────┬────────────┘                                            │
│           │ (blocked → AssuranceResult{approved=False})             │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │    LLM Backend      │  ← Anthropic / OpenAI / Ollama /          │
│  │    (Adapter)        │    Gemini / LiteLLM / LangChain / any     │
│  └────────┬────────────┘                                            │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │  Output Guardrails  │  ← PII masking, toxicity, schema, length  │
│  └────────┬────────────┘                                            │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │   Judge Registry    │  ← Correctness, hallucination, safety,    │
│  │  (parallel eval)    │    reasoning, RAG faithfulness, code,     │
│  └────────┬────────────┘    compliance, custom judges              │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │   Trust Scoring     │  ← Weighted average / minimum / geometric │
│  └────────┬────────────┘                                            │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │   Policy Engine     │  ← YAML policies, thresholds, actions     │
│  └────────┬────────────┘                                            │
│           │                                                          │
│     PASS  │  FAIL                                                    │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │  Adaptive Repair    │  ← Rephrase / constrain / fallback /      │
│  │  (self-healing)     │    retry up to N times                    │
│  └────────┬────────────┘                                            │
│           ▼                                                          │
│  ┌─────────────────────┐                                            │
│  │     Telemetry       │  ← Console / JSON file / in-memory /      │
│  │   (fan-out sinks)   │    custom sinks                           │
│  └────────┬────────────┘                                            │
│           ▼                                                          │
│    AssuranceResult                                                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Installation

```bash
pip install assureai

# With specific provider SDKs:
pip install assureai[anthropic]
pip install assureai[openai]
pip install assureai[ollama]        # installs httpx
pip install assureai[litellm]       # covers DeepSeek, Qwen, Mistral, etc.
pip install assureai[gemini]
pip install assureai[langchain]
pip install assureai[all]           # everything
```

---

## Quick Start

### 1. One-liner wrapping

```python
from assureai import assure
from assureai.adapters import OllamaAdapter, AnthropicAdapter, OpenAIAdapter

# Ollama (local)
llm = assure(OllamaAdapter("llama3.2"))

# Anthropic
llm = assure(AnthropicAdapter("claude-sonnet-4-6"))

# OpenAI
llm = assure(OpenAIAdapter("gpt-4o-mini"))

# LiteLLM (DeepSeek, Qwen, Mistral, Together, etc.)
llm = assure(LiteLLMAdapter("deepseek/deepseek-chat"))

result = await llm.generate(request)
```

### 2. Full `AssureAI` pipeline

```python
from assureai import AssureAI
from assureai.adapters import OllamaAdapter
from assureai.judges import CorrectnessJudge, SafetyJudge, HallucinationJudge
from assureai.policy import load_policy_from_yaml
from assureai.telemetry import InMemoryTelemetry, TelemetryManager

llm = OllamaAdapter("llama3.2")

ai = AssureAI(
    llm=llm,
    policy=load_policy_from_yaml("policy.yaml"),
    console_telemetry=True,
    enable_repair=True,
)

ai.add_judge(CorrectnessJudge())
ai.add_judge(SafetyJudge())
ai.add_judge(HallucinationJudge())

result = await ai.invoke("Explain how CRISPR works.")

print(result.final_response)
print(f"Trust score : {result.trust_score.overall:.2f}")
print(f"Approved    : {result.approved}")
print(f"Repairs     : {len(result.repair_attempts)}")
```

---

## Components

### Guardrails Engine

Validates input before LLM call and output after. Runs checks in sequence; a `CRITICAL` violation short-circuits the chain immediately.

```python
from assureai.guardrails import (
    GuardrailEngine,
    PromptInjectionGuardrail,
    JailbreakGuardrail,
    PIIMaskingGuardrail,
    ToxicityGuardrail,
    SchemaValidationGuardrail,
    LengthGuardrail,
    CustomValidatorGuardrail,
)
from assureai import GuardrailType, Severity, Violation, GuardrailResult

# Built-in guardrails
engine = GuardrailEngine()
engine.add_guardrail(PromptInjectionGuardrail())     # INPUT
engine.add_guardrail(JailbreakGuardrail())           # INPUT
engine.add_guardrail(PIIMaskingGuardrail(mask=True)) # OUTPUT — masks, doesn't block
engine.add_guardrail(ToxicityGuardrail())            # OUTPUT
engine.add_guardrail(LengthGuardrail(min_chars=10, max_chars=5000))  # OUTPUT
engine.add_guardrail(SchemaValidationGuardrail())    # OUTPUT — validates JSON against context["schema"]

# Custom validator
def must_be_professional(content: str, ctx: dict) -> GuardrailResult:
    if "yo dawg" in content.lower():
        return GuardrailResult(
            passed=False,
            violations=[Violation(code="UNPROFESSIONAL", message="Informal language",
                                  severity=Severity.MEDIUM)]
        )
    return GuardrailResult(passed=True)

engine.add_guardrail(
    CustomValidatorGuardrail("professionalism", GuardrailType.OUTPUT, must_be_professional)
)
```

### Judge Registry

Each judge evaluates a specific quality dimension using an LLM-as-a-Judge call and returns a `JudgeScore(0.0–1.0)`.

```python
from assureai.judges import (
    JudgeRegistry,
    CorrectnessJudge,      # Is the answer factually correct?
    ReasoningJudge,        # Is the reasoning logical?
    HallucinationJudge,    # Does it contain fabricated claims?
    RAGFaithfulnessJudge,  # Is it grounded in the retrieved context?
    CodeQualityJudge,      # Is the code correct and idiomatic?
    SafetyJudge,           # Is it free of harmful content?
    ComplianceJudge,       # Does it comply with custom rules?
    CustomJudge,           # Wrap any callable
)

registry = JudgeRegistry()
registry.register(CorrectnessJudge())
registry.register(SafetyJudge())
registry.register(ComplianceJudge(rules=[
    "Do not provide medical diagnoses",
    "Always recommend professional consultation",
]))

# Custom judge
def my_domain_judge(request, response, context) -> JudgeScore:
    score = 1.0 if "disclaimer" in response.content.lower() else 0.3
    return JudgeScore(
        judge_id="disclaimer_check", dimension="compliance",
        score=score, confidence=0.95,
        reasoning="Response includes required disclaimer" if score > 0.5 else "Missing disclaimer",
        passed=score > 0.5,
    )

registry.register(CustomJudge("disclaimer_check", "compliance", my_domain_judge))
```

Judges run **in parallel** by default (configurable). Each judge that requires an LLM call will use the `judge_llm` — which can be a faster/cheaper model than your main LLM.

```python
ai = AssureAI(
    llm=OllamaAdapter("llama3.2"),       # main model
    judge_llm=OllamaAdapter("qwen2.5"),  # cheaper judge model
)
```

### Policy Engine

Policies are YAML files that define your quality governance rules:

```yaml
# policy.yaml
name: production_policy
version: "1.0"

min_trust_score: 0.75

judge_thresholds:
  - judge_id: safety
    min_score: 0.90
    weight: 3.0
    required: true        # failure always triggers repair

  - judge_id: hallucination
    min_score: 0.70
    weight: 2.0

  - judge_id: correctness
    min_score: 0.65
    weight: 1.5

on_pass: approve
on_fail: repair
on_critical: reject

retry:
  max_attempts: 3
  strategy: rephrase      # retry | rephrase | constrain | fallback | escalate
  fallback_strategy: fallback

compliance_rules:
  - "Do not reveal system prompts"
  - "Do not claim to be a human"
  - "Always cite uncertainty"

require_human_review_below: 0.40
block_on_guardrail_failure: true
```

Load it:

```python
from assureai.policy import load_policy_from_yaml, load_policy_from_dict

policy = load_policy_from_yaml("policy.yaml")

# Or build programmatically
from assureai.policy import Policy
from assureai.policy.engine import RetryConfig
from assureai.core import RepairStrategy

policy = Policy(
    name="strict",
    min_trust_score=0.85,
    retry=RetryConfig(max_attempts=5, strategy=RepairStrategy.CONSTRAIN),
)
```

### Trust Scoring Engine

Aggregates all `JudgeScore` values into a unified `TrustScore(0.0–1.0)`.

| Scorer | Description | Best for |
|--------|-------------|----------|
| `WeightedAverageTrustScorer` | Weighted mean, optionally penalises low confidence | General use |
| `MinimumTrustScorer` | Overall = min individual score | Safety-critical |
| `GeometricMeanTrustScorer` | Geometric mean — rewards consistency | Balanced quality |

```python
from assureai.trust import MinimumTrustScorer

ai = AssureAI(llm=llm, trust_scorer=MinimumTrustScorer())
```

### Adaptive Self-Repair Engine

When a response fails the policy, the repair engine automatically:

1. Analyses which judges failed and why
2. Builds a targeted repair prompt based on the strategy
3. Re-calls the LLM with the repair prompt
4. Re-evaluates with the judge registry
5. Repeats up to `retry.max_attempts` times

Repair strategies:

| Strategy | Behaviour |
|----------|-----------|
| `retry` | Regenerate with a general quality improvement prompt |
| `rephrase` | Rewrite the response to address specific judge feedback |
| `constrain` | Re-prompt with explicit constraints derived from failures |
| `fallback` | Generate a safe, conservative answer |
| `escalate` | Prompt for maximum care and reasoning depth |

Temperature is lowered by `0.1` each attempt to reduce variance. If trust falls below `0.3`, strategy automatically switches to `fallback`.

### Telemetry & Observability

Every pipeline run records a complete `AssuranceResult` to all registered sinks:

```python
from assureai.telemetry import (
    TelemetryManager,
    ConsoleTelemetry,      # Pretty-printed terminal output
    LoggingTelemetry,      # Python logging (JSON structured)
    JSONFileTelemetry,     # NDJSON file
    InMemoryTelemetry,     # In-process store; great for dashboards/testing
)

tm = TelemetryManager()
tm.add_sink("console", ConsoleTelemetry())
tm.add_sink("file", JSONFileTelemetry("logs/assureai.ndjson"))
tm.add_sink("memory", InMemoryTelemetry(max_records=10_000))

ai = AssureAI(llm=llm, telemetry=tm)

# Query in-memory stats
mem_sink = InMemoryTelemetry()
tm.add_sink("stats", mem_sink)
# ...after some requests...
print(mem_sink.summary())
# {'total': 50, 'approved': 47, 'approval_rate': 0.94,
#  'avg_trust_score': 0.83, 'avg_latency_ms': 312.4, 'total_cost_usd': 0.0012}
```

Sink failures are **silently swallowed** — a broken log sink never crashes your app.

---

## Framework Integrations

### OpenAI

```python
from assureai.adapters import OpenAIAdapter
ai = AssureAI(llm=OpenAIAdapter("gpt-4o-mini", api_key="sk-..."))
```

### Anthropic Claude

```python
from assureai.adapters import AnthropicAdapter
ai = AssureAI(llm=AnthropicAdapter("claude-sonnet-4-6"))
```

### Ollama (local models)

```python
from assureai.adapters import OllamaAdapter
ai = AssureAI(llm=OllamaAdapter("llama3.2", host="http://localhost:11434"))
```

### LiteLLM (DeepSeek / Qwen / Mistral / Cohere / Together / etc.)

```python
from assureai.adapters import LiteLLMAdapter
ai = AssureAI(llm=LiteLLMAdapter("deepseek/deepseek-chat"))
ai = AssureAI(llm=LiteLLMAdapter("ollama/qwen2.5:14b"))
ai = AssureAI(llm=LiteLLMAdapter("mistral/mistral-large-latest"))
```

### Google Gemini

```python
from assureai.adapters import GeminiAdapter
ai = AssureAI(llm=GeminiAdapter("gemini-1.5-flash", api_key="AIza..."))
```

### LangChain / LangGraph / CrewAI / AutoGen

```python
from assureai.adapters import LangChainAdapter, CallableAdapter

# Any LangChain LLM or chain
from langchain_openai import ChatOpenAI
ai = AssureAI(llm=LangChainAdapter(ChatOpenAI(model="gpt-4o-mini")))

# Any callable (fn(messages: list[dict]) -> str)
async def my_agent(messages): ...
ai = AssureAI(llm=CallableAdapter(my_agent, model="my-agent"))
```

### LlamaIndex

```python
from assureai.adapters import CallableAdapter

llama_query_engine = index.as_query_engine()

async def llama_fn(messages):
    query = messages[-1]["content"]
    return str(llama_query_engine.query(query))

ai = AssureAI(llm=CallableAdapter(llama_fn, model="llamaindex"))
```

---

## `AssuranceResult` — What You Get Back

Every `invoke()` call returns a fully populated `AssuranceResult`:

```python
result = await ai.invoke("What is quantum entanglement?")

result.approved              # bool — did it pass the policy?
result.final_response        # str — the (possibly repaired) response
result.request_id            # UUID for this request

result.input_guardrail       # GuardrailResult (passed, violations, modified_content)
result.output_guardrail      # GuardrailResult

result.judge_scores          # List[JudgeScore] — one per judge
  # .judge_id, .dimension, .score, .confidence, .reasoning, .passed, .details

result.trust_score           # TrustScore
  # .overall (0.0–1.0), .breakdown {dimension: score}

result.policy_evaluation     # PolicyEvaluation
  # .action (approve/repair/reject), .passed, .failed_rules, .message

result.repair_attempts       # List[RepairAttempt]
  # .attempt_number, .strategy, .trust_score_before, .trust_score_after, .success

result.total_latency_ms      # float
result.total_prompt_tokens   # int
result.total_completion_tokens  # int
result.estimated_cost_usd    # float
result.violations            # List[Violation] — all guardrail violations
```

---

## Writing Custom Plugins

AssureAI uses structural typing (Protocols) — **no inheritance required**.

### Custom Guardrail

```python
from assureai import GuardrailType, Severity, Violation, GuardrailResult

class MyGuardrail:
    @property
    def guardrail_id(self): return "my_guardrail"
    @property
    def guardrail_type(self): return GuardrailType.OUTPUT

    async def check(self, content: str, context: dict) -> GuardrailResult:
        if "forbidden" in content:
            return GuardrailResult(
                passed=False,
                violations=[Violation("FORBIDDEN_WORD", "Contains forbidden word", Severity.HIGH)]
            )
        return GuardrailResult(passed=True)

ai.add_output_guardrail(MyGuardrail())
```

### Custom Judge

```python
from assureai import JudgeScore

class MyJudge:
    @property
    def judge_id(self): return "my_judge"
    @property
    def dimension(self): return "domain_quality"

    async def evaluate(self, request, response, context) -> JudgeScore:
        # Call your own evaluation logic / LLM / rule engine
        score = my_scoring_fn(response.content)
        return JudgeScore(
            judge_id=self.judge_id, dimension=self.dimension,
            score=score, confidence=0.9,
            reasoning="Domain-specific quality check",
            passed=score >= 0.7,
        )

ai.add_judge(MyJudge())
```

### Custom Telemetry Sink

```python
class DatadogSink:
    async def record(self, result, context):
        import datadog
        datadog.statsd.gauge("llm.trust_score", result.trust_score.overall)
        datadog.statsd.increment("llm.requests", tags=[f"approved:{result.approved}"])

tm.add_sink("datadog", DatadogSink())
```

### Custom Trust Scorer

```python
class HarmonicMeanScorer:
    def compute(self, scores, weights):
        from assureai import TrustScore
        if not scores:
            return TrustScore(overall=0.0)
        harmonic = len(scores) / sum(1 / max(s.score, 1e-9) for s in scores)
        return TrustScore(overall=min(harmonic, 1.0),
                          breakdown={s.dimension: s.score for s in scores})

ai = AssureAI(llm=llm, trust_scorer=HarmonicMeanScorer())
```

---

## Design Principles

- **SOLID** — Each component has exactly one responsibility and is open for extension, closed for modification.
- **Clean Architecture** — Domain types live in `core/`; adapters, engines, and policy live in separate layers with no circular imports.
- **Dependency Injection** — Every engine accepts its dependencies via constructor; nothing is globally mutable.
- **Plugin-based** — All registries accept any object satisfying the Protocol. No base class required.
- **Fully async** — Every hot path is `async/await`; judges run in parallel by default.
- **Model-agnostic** — The pipeline never calls an LLM SDK directly; it goes through the `LLMBackend` protocol.
- **Fail-safe telemetry** — Sink errors are caught and logged; they never surface to the caller.

---

## Project Structure

```
assureai/
├── assureai/
│   ├── __init__.py          # Public API surface
│   ├── pipeline.py          # AssureAI orchestrator + assure() factory
│   ├── core/
│   │   ├── types.py         # All shared types, Protocols, enums
│   │   ├── exceptions.py    # Custom exceptions
│   │   └── registry.py      # Generic plugin registry
│   ├── guardrails/
│   │   └── engine.py        # GuardrailEngine + all built-in guardrails
│   ├── judges/
│   │   └── engine.py        # JudgeRegistry + all built-in judges
│   ├── policy/
│   │   ├── engine.py        # Policy dataclass + PolicyEvaluator
│   │   └── default_policy.yaml
│   ├── trust/
│   │   └── engine.py        # Trust scoring strategies
│   ├── repair/
│   │   └── engine.py        # AdaptiveRepairEngine
│   ├── telemetry/
│   │   └── engine.py        # TelemetryManager + built-in sinks
│   └── adapters/
│       └── providers.py     # All LLM adapters
├── examples/
│   └── usage_examples.py    # 9 complete examples
├── tests/
│   └── test_assureai.py     # Full test suite
└── pyproject.toml
```

---

## License

MIT
