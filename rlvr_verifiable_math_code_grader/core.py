"""Deterministic math, AST safety/structure, JSON contract, and regex verifiers for RLVR."""
import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


class GraderError(ValueError):
    """Raised when verifier specification or group grading parameters are invalid."""


DEFAULT_FORBIDDEN_IMPORTS = frozenset({"os", "subprocess", "sys", "socket", "ctypes", "shutil", "importlib"})
DEFAULT_FORBIDDEN_CALLS = frozenset({"eval", "exec", "__import__", "compile", "open", "system", "popen"})

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@dataclass(frozen=True)
class AstConstraintSpec:
    """Static Python AST safety and structural constraints."""

    required_functions: Tuple[str, ...] = ()
    min_args_by_function: Dict[str, int] = None  # type: ignore[assignment]
    require_return: bool = True
    require_loop_or_recursion: bool = False
    forbidden_imports: Tuple[str, ...] = tuple(sorted(DEFAULT_FORBIDDEN_IMPORTS))
    forbidden_calls: Tuple[str, ...] = tuple(sorted(DEFAULT_FORBIDDEN_CALLS))

    def __post_init__(self) -> None:
        if self.min_args_by_function is None:
            object.__setattr__(self, "min_args_by_function", {})


@dataclass(frozen=True)
class JsonContractSpec:
    """Declarative JSON output contract rules."""

    required_keys: Tuple[str, ...] = ()
    field_types: Dict[str, str] = None  # type: ignore[assignment]
    allowed_values: Dict[str, Tuple[Any, ...]] = None  # type: ignore[assignment]
    numeric_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.field_types is None:
            object.__setattr__(self, "field_types", {})
        if self.allowed_values is None:
            object.__setattr__(self, "allowed_values", {})
        if self.numeric_bounds is None:
            object.__setattr__(self, "numeric_bounds", {})


@dataclass(frozen=True)
class VerifiableTaskSpec:
    """Composite RLVR verifier specification combining math, AST, JSON, and regex rules."""

    task_id: str
    expected_math: Optional[str] = None
    math_rel_tol: float = 1e-6
    math_abs_tol: float = 1e-9
    ast_spec: Optional[AstConstraintSpec] = None
    json_spec: Optional[JsonContractSpec] = None
    regex_must_match: Tuple[str, ...] = ()
    regex_must_not_match: Tuple[str, ...] = ()
    weights: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # math, ast, json, regex

    def __post_init__(self) -> None:
        if not self.task_id:
            raise GraderError("task_id must be non-empty.")
        if any(w < 0.0 for w in self.weights):
            raise GraderError("Verifier weights must be non-negative.")


@dataclass(frozen=True)
class CheckResult:
    """Result of an individual deterministic verifier check."""

    check_name: str
    passed: bool
    score: float
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "score": round(self.score, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GradeReport:
    """Aggregate RLVR reward and pass/fail report for a single completion."""

    task_id: str
    passed: bool
    reward: float
    checks: Tuple[CheckResult, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "reward": round(self.reward, 4),
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class GroupRolloutStats:
    """GRPO-style group rollout statistics and normalized advantages."""

    task_id: str
    group_size: int
    pass_rate: float
    mean_reward: float
    std_reward: float
    rewards: Tuple[float, ...]
    advantages: Tuple[float, ...]
    reports: Tuple[GradeReport, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "group_size": self.group_size,
            "pass_rate": round(self.pass_rate, 4),
            "mean_reward": round(self.mean_reward, 4),
            "std_reward": round(self.std_reward, 4),
            "rewards": [round(r, 4) for r in self.rewards],
            "advantages": [round(a, 4) for a in self.advantages],
        }


def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def _extract_math_candidate(text: str) -> str:
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed
    m = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _safe_eval_arith_node(node: ast.AST) -> Union[Fraction, float]:
    if isinstance(node, ast.Expression):
        return _safe_eval_arith_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise GraderError("Non-numeric constant in math expression.")
        if isinstance(node.value, int):
            return Fraction(node.value)
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        val = _safe_eval_arith_node(node.operand)
        return _UNARY_OPS[type(node.op)](val)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_arith_node(node.left)
        right = _safe_eval_arith_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise GraderError("Division by zero.")
        if isinstance(node.op, ast.Pow):
            if abs(float(right)) > 100:
                raise GraderError("Exponent magnitude exceeds safe limit.")
            return float(left) ** float(right)
        if isinstance(node.op, ast.Div) and isinstance(left, Fraction) and isinstance(right, Fraction):
            return left / right
        return _BIN_OPS[type(node.op)](left, right)
    raise GraderError(f"Unsupported math AST node: {type(node).__name__}")


def _parse_numeric_expr(expr: str) -> Union[Fraction, float]:
    cleaned = expr.strip().replace(",", "").replace("$", "")
    # Convert LaTeX \frac{a}{b} to (a)/(b)
    cleaned = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", cleaned)
    if cleaned.endswith("%"):
        inner = _parse_numeric_expr(cleaned[:-1])
        return inner / 100 if isinstance(inner, Fraction) else inner / 100.0
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise GraderError(f"Invalid math syntax '{expr}': {exc}") from exc
    return _safe_eval_arith_node(tree)


def verify_math_answer(
    completion: str,
    expected: str,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> CheckResult:
    """Deterministically verify numeric/fraction/arithmetic equivalence."""
    cand_raw = _extract_math_candidate(completion)
    if not cand_raw:
        return CheckResult("math", False, 0.0, "No candidate math expression extracted.")
    try:
        cand_val = _parse_numeric_expr(cand_raw)
        exp_val = _parse_numeric_expr(expected)
    except GraderError as exc:
        return CheckResult("math", False, 0.0, f"Parse failure: {exc}")

    if isinstance(cand_val, Fraction) and isinstance(exp_val, Fraction):
        ok = cand_val == exp_val
    else:
        ok = math.isclose(float(cand_val), float(exp_val), rel_tol=rel_tol, abs_tol=abs_tol)
    detail = f"candidate='{cand_raw}' ({float(cand_val):.6g}) vs expected='{expected}' ({float(exp_val):.6g})"
    return CheckResult("math", ok, 1.0 if ok else 0.0, detail)


def _extract_code_block(text: str, lang_hint: str) -> str:
    pattern = re.compile(rf"```{lang_hint}\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    m = pattern.search(text)
    if m:
        return m.group(1).strip()
    generic = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    return generic.group(1).strip() if generic else text.strip()


def verify_python_ast(completion: str, spec: AstConstraintSpec) -> CheckResult:
    """Inspect Python AST for forbidden imports/calls and required structural properties."""
    code = _extract_code_block(completion, "python")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return CheckResult("ast", False, 0.0, f"SyntaxError: {exc.msg} at line {exc.lineno}")

    forbidden_imp = set(spec.forbidden_imports)
    forbidden_call = set(spec.forbidden_calls)
    funcs: Dict[str, ast.FunctionDef] = {}
    has_loop = False
    has_return = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in forbidden_imp:
                    return CheckResult("ast", False, 0.0, f"Forbidden import '{alias.name}'.")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg in forbidden_imp:
                return CheckResult("ast", False, 0.0, f"Forbidden import from '{node.module}'.")
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in forbidden_call:
                return CheckResult("ast", False, 0.0, f"Forbidden call '{fn_name}()'.")
        elif isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            has_loop = True
        elif isinstance(node, ast.Return) and node.value is not None:
            has_return = True

    issues: List[str] = []
    for req_fn in spec.required_functions:
        if req_fn not in funcs:
            issues.append(f"missing function '{req_fn}'")
        elif req_fn in spec.min_args_by_function:
            min_a = spec.min_args_by_function[req_fn]
            if len(funcs[req_fn].args.args) < min_a:
                issues.append(f"function '{req_fn}' has < {min_a} args")

    if spec.require_return and not has_return:
        issues.append("missing non-empty return statement")

    if spec.require_loop_or_recursion and not has_loop:
        has_recursion = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn_name
            for fn_name, fn_node in funcs.items()
            for n in ast.walk(fn_node)
        )
        if not has_recursion:
            issues.append("missing iteration or recursion")

    if issues:
        total_req = max(1, len(spec.required_functions) + (1 if spec.require_return else 0) + (1 if spec.require_loop_or_recursion else 0))
        score = max(0.0, 1.0 - (len(issues) / total_req))
        return CheckResult("ast", False, score, "; ".join(issues))
    return CheckResult("ast", True, 1.0, f"AST clean ({len(funcs)} function(s) verified).")


def _matches_json_type(val: Any, type_name: str) -> bool:
    if type_name == "string":
        return isinstance(val, str)
    if type_name == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if type_name == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if type_name == "boolean":
        return isinstance(val, bool)
    if type_name == "array":
        return isinstance(val, list)
    if type_name == "object":
        return isinstance(val, dict)
    return True


def verify_json_contract(completion: str, spec: JsonContractSpec) -> CheckResult:
    """Validate JSON extraction and declarative field types, enums, and numeric ranges."""
    raw = _extract_code_block(completion, "json")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return CheckResult("json", False, 0.0, f"Invalid JSON: {exc.msg}")
    if not isinstance(payload, dict):
        return CheckResult("json", False, 0.0, "Top-level JSON must be an object.")

    issues: List[str] = []
    for k in spec.required_keys:
        if k not in payload:
            issues.append(f"missing key '{k}'")
    for k, expected_type in spec.field_types.items():
        if k in payload and not _matches_json_type(payload[k], expected_type):
            issues.append(f"key '{k}' expected type '{expected_type}'")
    for k, allowed in spec.allowed_values.items():
        if k in payload and payload[k] not in allowed:
            issues.append(f"key '{k}' value {payload[k]!r} not in {allowed!r}")
    for k, (lo, hi) in spec.numeric_bounds.items():
        if k in payload:
            val = payload[k]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                issues.append(f"key '{k}' must be numeric for bounds check")
            else:
                if lo is not None and val < lo:
                    issues.append(f"key '{k}'={val} < {lo}")
                if hi is not None and val > hi:
                    issues.append(f"key '{k}'={val} > {hi}")

    if issues:
        denom = max(1, len(spec.required_keys) + len(spec.field_types) + len(spec.allowed_values) + len(spec.numeric_bounds))
        return CheckResult("json", False, max(0.0, 1.0 - len(issues) / denom), "; ".join(issues))
    return CheckResult("json", True, 1.0, "JSON contract satisfied.")


def _verify_regex(completion: str, must_match: Tuple[str, ...], must_not_match: Tuple[str, ...]) -> CheckResult:
    total = len(must_match) + len(must_not_match)
    if total == 0:
        return CheckResult("regex", True, 1.0, "No regex assertions.")
    failures: List[str] = []
    for pat in must_match:
        if not re.search(pat, completion, re.MULTILINE):
            failures.append(f"missing pattern /{pat}/")
    for pat in must_not_match:
        if re.search(pat, completion, re.MULTILINE):
            failures.append(f"matched forbidden /{pat}/")
    passed = len(failures) == 0
    score = (total - len(failures)) / total
    return CheckResult("regex", passed, score, "All regex assertions passed." if passed else "; ".join(failures))


def grade_completion(completion: str, spec: VerifiableTaskSpec) -> GradeReport:
    """Run all configured deterministic verifiers and compute weighted RLVR reward."""
    checks: List[CheckResult] = []
    active_weights: List[float] = []

    if spec.expected_math is not None:
        checks.append(verify_math_answer(completion, spec.expected_math, spec.math_rel_tol, spec.math_abs_tol))
        active_weights.append(spec.weights[0])
    if spec.ast_spec is not None:
        checks.append(verify_python_ast(completion, spec.ast_spec))
        active_weights.append(spec.weights[1])
    if spec.json_spec is not None:
        checks.append(verify_json_contract(completion, spec.json_spec))
        active_weights.append(spec.weights[2])
    if spec.regex_must_match or spec.regex_must_not_match:
        checks.append(_verify_regex(completion, spec.regex_must_match, spec.regex_must_not_match))
        active_weights.append(spec.weights[3])

    if not checks:
        raise GraderError("VerifiableTaskSpec must configure at least one verifier check.")

    total_w = sum(active_weights)
    if total_w <= 0.0:
        reward = sum(c.score for c in checks) / len(checks)
    else:
        reward = sum(c.score * w for c, w in zip(checks, active_weights)) / total_w

    passed = all(c.passed for c in checks)
    return GradeReport(task_id=spec.task_id, passed=passed, reward=reward, checks=tuple(checks))


def grade_rollout_group(completions: Sequence[str], spec: VerifiableTaskSpec) -> GroupRolloutStats:
    """Grade a group of rollouts and compute GRPO zero-mean unit-variance advantages."""
    if not completions:
        raise GraderError("completions must not be empty.")
    reports = tuple(grade_completion(c, spec) for c in completions)
    rewards = tuple(r.reward for r in reports)
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    advantages = tuple(((r - mean_r) / std_r) if std_r > 1e-12 else 0.0 for r in rewards)
    pass_rate = sum(1 for r in reports if r.passed) / n
    return GroupRolloutStats(
        task_id=spec.task_id,
        group_size=n,
        pass_rate=pass_rate,
        mean_reward=mean_r,
        std_reward=std_r,
        rewards=rewards,
        advantages=advantages,
        reports=reports,
    )
