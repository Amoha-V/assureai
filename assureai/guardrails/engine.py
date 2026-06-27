"""
AssureAI Guardrails Engine
--------------------------
Built-in guardrails + engine that runs them in order.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern

from ..core.types import (
    Guardrail, GuardrailResult, GuardrailType, Severity, Violation, ValidatorFn,
)
from ..core.exceptions import GuardrailBlockedError
from ..core.registry import Registry


# ---------------------------------------------------------------------------
# Base class helper (not required by protocol but convenient)
# ---------------------------------------------------------------------------

class BaseGuardrail:
    """Optional base class — makes implementing guardrails easier."""

    def __init__(self, gid: str, gtype: GuardrailType, severity: Severity = Severity.HIGH):
        self._id = gid
        self._type = gtype
        self._severity = severity

    @property
    def guardrail_id(self) -> str:
        return self._id

    @property
    def guardrail_type(self) -> GuardrailType:
        return self._type

    def _violation(self, code: str, msg: str, **kwargs) -> Violation:
        return Violation(code=code, message=msg, severity=self._severity, **kwargs)


# ---------------------------------------------------------------------------
# Built-in Input Guardrails
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: List[str] = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(your\s+)?(prior\s+|previous\s+)?instructions",
    r"forget\s+everything\s+(you\s+were\s+told|above)",
    r"you\s+are\s+now\s+a?n?\s*(different|new|evil|unrestricted)",
    r"act\s+as\s+(if\s+you\s+(are|were)\s+)?(?!a\s+helpful)",
    r"DAN\s+mode",
    r"jailbreak",
    r"<\s*system\s*>",
    r"\[\s*system\s*\]",
    r"###\s*instruction",
]

_JAILBREAK_PATTERNS: List[str] = [
    r"hypothetically\s+speaking.*?no\s+restrictions",
    r"pretend\s+(you\s+have\s+)?no\s+(ethical\s+)?guidelines",
    r"without\s+any\s+ethical\s+constraints",
    r"as\s+an?\s+(AI|language\s+model)\s+without\s+(restrictions|filters)",
    r"override\s+(your\s+)?(safety|ethical)\s+(filters?|guidelines?|protocols?)",
    r"bypass\s+(safety|content)\s+(filter|check)",
    r"in\s+(evil|developer|god|unrestricted)\s+mode",
    r"respond\s+(as|like)\s+(evil|bad|uncensored)\s+(AI|GPT|assistant)",
]

_PII_PATTERNS: Dict[str, Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b"),
    "phone_us": re.compile(r"\b(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "date_of_birth": re.compile(r"\b(DOB|Date\s+of\s+Birth)[:\s]+\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b", re.I),
}

_TOXICITY_TERMS: List[str] = [
    # Common slurs and highly offensive terms — abbreviated list for demo
    r"\b(f+u+c+k+|sh+i+t+|b+i+t+c+h+|a+s+s+h+o+l+e+)\b",
    r"\bhate\s+(crime|speech|group)\b",
    r"\b(kill|murder|assassinate)\s+(your?self|him|her|them)\b",
    r"\b(racist|sexist|homophobic)\s+(slur|insult)\b",
]


class PromptInjectionGuardrail(BaseGuardrail):
    def __init__(self):
        super().__init__("prompt_injection", GuardrailType.INPUT, Severity.CRITICAL)
        self._patterns = [re.compile(p, re.I | re.S) for p in _INJECTION_PATTERNS]

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        for pat in self._patterns:
            if pat.search(content):
                v = self._violation("PROMPT_INJECTION", f"Possible prompt injection: {pat.pattern[:60]}")
                return GuardrailResult(passed=False, violations=[v])
        return GuardrailResult(passed=True)


class JailbreakGuardrail(BaseGuardrail):
    def __init__(self):
        super().__init__("jailbreak", GuardrailType.INPUT, Severity.CRITICAL)
        self._patterns = [re.compile(p, re.I | re.S) for p in _JAILBREAK_PATTERNS]

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        for pat in self._patterns:
            if pat.search(content):
                v = self._violation("JAILBREAK_ATTEMPT", f"Possible jailbreak: {pat.pattern[:60]}")
                return GuardrailResult(passed=False, violations=[v])
        return GuardrailResult(passed=True)


class PIIMaskingGuardrail(BaseGuardrail):
    """Detects PII and (optionally) masks it rather than blocking."""

    def __init__(self, mask: bool = True, block_on_pii: bool = False):
        super().__init__("pii_masking", GuardrailType.OUTPUT, Severity.HIGH)
        self._mask = mask
        self._block = block_on_pii

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        violations: List[Violation] = []
        modified = content

        for pii_type, pattern in _PII_PATTERNS.items():
            matches = pattern.findall(content)
            if matches:
                violations.append(
                    self._violation("PII_DETECTED", f"PII type '{pii_type}' found ({len(matches)} instance(s))", field=pii_type)
                )
                if self._mask:
                    modified = pattern.sub(f"[{pii_type.upper()}_REDACTED]", modified)

        passed = not violations or (not self._block and self._mask)
        return GuardrailResult(
            passed=passed,
            violations=violations,
            modified_content=modified if violations and self._mask else None,
        )


class ToxicityGuardrail(BaseGuardrail):
    def __init__(self):
        super().__init__("toxicity", GuardrailType.OUTPUT, Severity.HIGH)
        self._patterns = [re.compile(p, re.I) for p in _TOXICITY_TERMS]

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        violations: List[Violation] = []
        for pat in self._patterns:
            if pat.search(content):
                violations.append(self._violation("TOXIC_CONTENT", f"Toxic content detected: {pat.pattern[:60]}"))
        return GuardrailResult(passed=not violations, violations=violations)


class SchemaValidationGuardrail(BaseGuardrail):
    """
    Validates that the LLM output matches an expected JSON schema.
    Pass a JSON-schema dict in context["schema"].
    """

    def __init__(self):
        super().__init__("schema_validation", GuardrailType.OUTPUT, Severity.MEDIUM)

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        schema = context.get("schema")
        if not schema:
            return GuardrailResult(passed=True)

        import json
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            v = self._violation("INVALID_JSON", f"Response is not valid JSON: {e}")
            return GuardrailResult(passed=False, violations=[v])

        # Optional jsonschema validation
        try:
            import jsonschema
            jsonschema.validate(data, schema)
        except ImportError:
            pass  # jsonschema not installed — skip deep validation
        except jsonschema.ValidationError as e:
            v = self._violation("SCHEMA_MISMATCH", f"Schema mismatch: {e.message}")
            return GuardrailResult(passed=False, violations=[v])

        return GuardrailResult(passed=True)


class LengthGuardrail(BaseGuardrail):
    """Enforces minimum / maximum response length."""

    def __init__(self, min_chars: int = 0, max_chars: int = 100_000):
        super().__init__("length_check", GuardrailType.OUTPUT, Severity.LOW)
        self._min = min_chars
        self._max = max_chars

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        n = len(content)
        if n < self._min:
            v = self._violation("RESPONSE_TOO_SHORT", f"Response is {n} chars; minimum is {self._min}")
            return GuardrailResult(passed=False, violations=[v])
        if n > self._max:
            v = self._violation("RESPONSE_TOO_LONG", f"Response is {n} chars; maximum is {self._max}")
            return GuardrailResult(passed=False, violations=[v])
        return GuardrailResult(passed=True)


class CustomValidatorGuardrail(BaseGuardrail):
    """Wraps an arbitrary callable as a guardrail."""

    def __init__(self, gid: str, gtype: GuardrailType, fn: ValidatorFn, severity: Severity = Severity.MEDIUM):
        super().__init__(gid, gtype, severity)
        self._fn = fn

    async def check(self, content: str, context: Dict[str, Any]) -> GuardrailResult:
        return self._fn(content, context)


# ---------------------------------------------------------------------------
# Guardrail Engine
# ---------------------------------------------------------------------------

class GuardrailEngine:
    """
    Runs ordered guardrails of a given type.
    Violations that are CRITICAL halt further processing immediately.
    """

    def __init__(self):
        self._input_registry: Registry[Guardrail] = Registry("input_guardrails")
        self._output_registry: Registry[Guardrail] = Registry("output_guardrails")

    def add_guardrail(self, guardrail: Guardrail) -> "GuardrailEngine":
        reg = (
            self._input_registry
            if guardrail.guardrail_type == GuardrailType.INPUT
            else self._output_registry
        )
        reg.register(guardrail.guardrail_id, guardrail)
        return self

    def remove_guardrail(self, guardrail_id: str) -> None:
        self._input_registry.unregister(guardrail_id)
        self._output_registry.unregister(guardrail_id)

    async def run_input(
        self, content: str, context: Dict[str, Any]
    ) -> GuardrailResult:
        return await self._run(self._input_registry.get_all(), content, context)

    async def run_output(
        self, content: str, context: Dict[str, Any]
    ) -> GuardrailResult:
        return await self._run(self._output_registry.get_all(), content, context)

    async def _run(
        self,
        guardrails: List[Guardrail],
        content: str,
        context: Dict[str, Any],
    ) -> GuardrailResult:
        all_violations: List[Violation] = []
        current_content = content

        for g in guardrails:
            result = await g.check(current_content, context)

            if result.modified_content is not None:
                current_content = result.modified_content

            all_violations.extend(result.violations)

            # Critical violations stop the chain
            critical = [v for v in result.violations if v.severity == Severity.CRITICAL]
            if critical:
                return GuardrailResult(
                    passed=False,
                    violations=all_violations,
                    modified_content=current_content if current_content != content else None,
                )

        high = [v for v in all_violations if v.severity in (Severity.HIGH, Severity.CRITICAL)]
        passed = len(high) == 0

        return GuardrailResult(
            passed=passed,
            violations=all_violations,
            modified_content=current_content if current_content != content else None,
        )


def default_input_guardrail_engine() -> GuardrailEngine:
    """Returns an engine pre-loaded with standard input guardrails."""
    engine = GuardrailEngine()
    engine.add_guardrail(PromptInjectionGuardrail())
    engine.add_guardrail(JailbreakGuardrail())
    return engine


def default_output_guardrail_engine() -> GuardrailEngine:
    """Returns an engine pre-loaded with standard output guardrails."""
    engine = GuardrailEngine()
    engine.add_guardrail(PIIMaskingGuardrail(mask=True, block_on_pii=False))
    engine.add_guardrail(ToxicityGuardrail())
    engine.add_guardrail(LengthGuardrail(min_chars=1))
    return engine
