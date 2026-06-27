"""AssureAI custom exceptions."""


class AssureAIError(Exception):
    """Base exception."""


class GuardrailBlockedError(AssureAIError):
    """Raised when a critical guardrail blocks the request/response."""
    def __init__(self, message: str, violations=None):
        super().__init__(message)
        self.violations = violations or []


class PolicyRejectedError(AssureAIError):
    """Raised when policy engine hard-rejects a response."""
    def __init__(self, message: str, evaluation=None):
        super().__init__(message)
        self.evaluation = evaluation


class RepairExhaustedError(AssureAIError):
    """Raised when all repair attempts are exhausted."""


class JudgeError(AssureAIError):
    """Raised when a judge fails unexpectedly."""


class AdapterError(AssureAIError):
    """Raised when an LLM adapter encounters an error."""


class PolicyConfigError(AssureAIError):
    """Raised when policy YAML is invalid."""
