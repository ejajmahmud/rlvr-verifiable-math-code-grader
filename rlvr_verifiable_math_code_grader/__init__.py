"""RLVR Verifiable Math & Code Grader: deterministic rule-based verifiers for RLVR pipelines."""
from .core import (
    AstConstraintSpec,
    CheckResult,
    GradeReport,
    GraderError,
    GroupRolloutStats,
    JsonContractSpec,
    VerifiableTaskSpec,
    grade_completion,
    grade_rollout_group,
    verify_math_answer,
    verify_python_ast,
    verify_json_contract,
)

__version__ = "0.1.0"
__all__ = [
    "AstConstraintSpec",
    "CheckResult",
    "GradeReport",
    "GraderError",
    "GroupRolloutStats",
    "JsonContractSpec",
    "VerifiableTaskSpec",
    "grade_completion",
    "grade_rollout_group",
    "verify_math_answer",
    "verify_python_ast",
    "verify_json_contract",
]
