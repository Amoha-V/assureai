"""
AssureAI Policy Engine
----------------------
Loads YAML policies and evaluates trust scores + judge results against them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.types import (
    JudgeScore, PolicyAction, PolicyEvaluation, RepairStrategy, TrustScore, Violation, Severity,
)
from ..core.exceptions import PolicyConfigError


# ---------------------------------------------------------------------------
# Policy Data Model
# ---------------------------------------------------------------------------

@dataclass
class JudgeThreshold:
    judge_id: str
    min_score: float = 0.6
    weight: float = 1.0
    required: bool = False  # If True, failure always triggers repair


@dataclass
class RetryConfig:
    max_attempts: int = 3
    strategy: RepairStrategy = RepairStrategy.REPHRASE
    fallback_strategy: RepairStrategy = RepairStrategy.FALLBACK


@dataclass
class Policy:
    name: str
    version: str = "1.0"
    description: str = ""

    # Quality thresholds
    min_trust_score: float = 0.7
    judge_thresholds: List[JudgeThreshold] = field(default_factory=list)
    judge_weights: Dict[str, float] = field(default_factory=dict)

    # Actions
    on_pass: PolicyAction = PolicyAction.APPROVE
    on_fail: PolicyAction = PolicyAction.REPAIR
    on_critical: PolicyAction = PolicyAction.REJECT

    # Retry config
    retry: RetryConfig = field(default_factory=RetryConfig)

    # Compliance rules (passed to ComplianceJudge)
    compliance_rules: List[str] = field(default_factory=list)

    # Governance
    require_human_review_below: float = 0.3
    log_all_responses: bool = True
    block_on_guardrail_failure: bool = True

    # Severity => action mapping
    severity_actions: Dict[str, str] = field(default_factory=lambda: {
        "critical": "reject",
        "high": "repair",
        "medium": "flag",
        "low": "approve",
    })


def _parse_strategy(s: str) -> RepairStrategy:
    try:
        return RepairStrategy(s.lower())
    except ValueError:
        return RepairStrategy.REPHRASE


def _parse_action(s: str) -> PolicyAction:
    try:
        return PolicyAction(s.lower())
    except ValueError:
        return PolicyAction.REPAIR


def load_policy_from_yaml(path: str | Path) -> Policy:
    """Load a Policy from a YAML file."""
    try:
        import yaml
    except ImportError:
        raise PolicyConfigError("PyYAML is required for YAML policy loading: pip install pyyaml")

    with open(path) as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise PolicyConfigError(f"Invalid policy YAML in {path}")

    retry_data = data.get("retry", {})
    retry = RetryConfig(
        max_attempts=int(retry_data.get("max_attempts", 3)),
        strategy=_parse_strategy(retry_data.get("strategy", "rephrase")),
        fallback_strategy=_parse_strategy(retry_data.get("fallback_strategy", "fallback")),
    )

    thresholds = []
    for jt in data.get("judge_thresholds", []):
        thresholds.append(JudgeThreshold(
            judge_id=jt["judge_id"],
            min_score=float(jt.get("min_score", 0.6)),
            weight=float(jt.get("weight", 1.0)),
            required=bool(jt.get("required", False)),
        ))

    sev_actions = data.get("severity_actions", {
        "critical": "reject", "high": "repair", "medium": "flag", "low": "approve",
    })

    return Policy(
        name=data.get("name", "default"),
        version=str(data.get("version", "1.0")),
        description=data.get("description", ""),
        min_trust_score=float(data.get("min_trust_score", 0.7)),
        judge_thresholds=thresholds,
        judge_weights={k: float(v) for k, v in data.get("judge_weights", {}).items()},
        on_pass=_parse_action(data.get("on_pass", "approve")),
        on_fail=_parse_action(data.get("on_fail", "repair")),
        on_critical=_parse_action(data.get("on_critical", "reject")),
        retry=retry,
        compliance_rules=data.get("compliance_rules", []),
        require_human_review_below=float(data.get("require_human_review_below", 0.3)),
        log_all_responses=bool(data.get("log_all_responses", True)),
        block_on_guardrail_failure=bool(data.get("block_on_guardrail_failure", True)),
        severity_actions=sev_actions,
    )


def load_policy_from_dict(data: Dict[str, Any]) -> Policy:
    """Build a Policy directly from a Python dict."""
    import tempfile, yaml, os
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.dump(data, tmp)
    tmp.close()
    policy = load_policy_from_yaml(tmp.name)
    os.unlink(tmp.name)
    return policy


def default_policy() -> Policy:
    return Policy(name="default")


# ---------------------------------------------------------------------------
# Policy Evaluator
# ---------------------------------------------------------------------------

class PolicyEvaluator:
    """
    Evaluates a trust score + judge scores against a Policy
    and returns a PolicyEvaluation (action to take).
    """

    def __init__(self, policy: Optional[Policy] = None):
        self._policy = policy or default_policy()

    @property
    def policy(self) -> Policy:
        return self._policy

    def update_policy(self, policy: Policy) -> None:
        self._policy = policy

    def evaluate(
        self,
        trust_score: TrustScore,
        judge_scores: List[JudgeScore],
        violations: List[Violation],
    ) -> PolicyEvaluation:
        p = self._policy
        failed_rules: List[str] = []

        # ---- 1. Check for critical guardrail violations ----
        critical_violations = [v for v in violations if v.severity == Severity.CRITICAL]
        if critical_violations and p.block_on_guardrail_failure:
            return PolicyEvaluation(
                action=p.on_critical,
                passed=False,
                failed_rules=[f"Critical violation: {v.code}" for v in critical_violations],
                message="Critical guardrail violation — request rejected.",
            )

        # ---- 2. Check minimum trust score ----
        # If no judges ran (trust breakdown empty), skip threshold enforcement
        if not trust_score.breakdown and trust_score.overall == 0.0:
            return PolicyEvaluation(
                action=p.on_pass,
                passed=True,
                message="No judges configured — guardrail-only mode.",
                metadata={"requires_human_review": False},
            )
        if trust_score.overall < p.min_trust_score:
            failed_rules.append(
                f"Trust score {trust_score.overall:.2f} < minimum {p.min_trust_score:.2f}"
            )

        # ---- 3. Check per-judge thresholds ----
        score_map = {js.judge_id: js for js in judge_scores}
        for threshold in p.judge_thresholds:
            js = score_map.get(threshold.judge_id)
            if js is None:
                if threshold.required:
                    failed_rules.append(f"Required judge '{threshold.judge_id}' not run")
                continue
            if js.score < threshold.min_score:
                failed_rules.append(
                    f"Judge '{threshold.judge_id}' scored {js.score:.2f} < threshold {threshold.min_score:.2f}"
                )

        # ---- 4. Check human review threshold ----
        requires_human = trust_score.overall < p.require_human_review_below

        if not failed_rules:
            return PolicyEvaluation(
                action=p.on_pass,
                passed=True,
                message="All policy checks passed.",
                metadata={"requires_human_review": requires_human},
            )

        # Determine repair strategy
        strategy = p.retry.strategy
        if trust_score.overall < 0.3:
            strategy = p.retry.fallback_strategy

        return PolicyEvaluation(
            action=p.on_fail,
            passed=False,
            failed_rules=failed_rules,
            repair_strategy=strategy,
            message=f"Policy failed: {'; '.join(failed_rules)}",
            metadata={"requires_human_review": requires_human},
        )
