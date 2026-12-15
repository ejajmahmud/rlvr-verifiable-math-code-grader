"""Unit tests for rlvr_verifiable_math_code_grader."""
import io
import json
import unittest
from contextlib import redirect_stdout

from rlvr_verifiable_math_code_grader import (
    AstConstraintSpec,
    GraderError,
    JsonContractSpec,
    VerifiableTaskSpec,
    grade_completion,
    grade_rollout_group,
    verify_json_contract,
    verify_math_answer,
    verify_python_ast,
)
from rlvr_verifiable_math_code_grader.cli import main


class TestRlvrVerifiableMathCodeGrader(unittest.TestCase):
    def test_math_equivalence_fraction_decimal_and_latex(self) -> None:
        self.assertTrue(verify_math_answer(r"Result: \boxed{\frac{3}{4}}", "0.75").passed)
        self.assertTrue(verify_math_answer(r"\boxed{25%}", "1/4").passed)
        self.assertFalse(verify_math_answer(r"\boxed{0.74}", "3/4").passed)

    def test_ast_safety_blocks_os_and_eval_and_checks_structure(self) -> None:
        spec = AstConstraintSpec(
            required_functions=("fib",),
            min_args_by_function={"fib": 1},
            require_return=True,
            require_loop_or_recursion=True,
        )
        good_code = """```python
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
```"""
        unsafe_code = """```python
import os
def fib(n):
    os.system("id")
    return n
```"""
        self.assertTrue(verify_python_ast(good_code, spec).passed)
        bad_res = verify_python_ast(unsafe_code, spec)
        self.assertFalse(bad_res.passed)
        self.assertIn("Forbidden import", bad_res.detail)

    def test_json_contract_and_composite_grpo_group(self) -> None:
        jspec = JsonContractSpec(
            required_keys=("status", "score"),
            field_types={"status": "string", "score": "number"},
            allowed_values={"status": ("pass", "fail")},
            numeric_bounds={"score": (0.0, 1.0)},
        )
        self.assertTrue(verify_json_contract('```json\n{"status": "pass", "score": 0.9}\n```', jspec).passed)
        self.assertFalse(verify_json_contract('{"status": "pass", "score": 1.5}', jspec).passed)

        tspec = VerifiableTaskSpec(task_id="t1", expected_math="42", regex_must_match=(r"\\boxed",))
        stats = grade_rollout_group([r"\boxed{42}", r"\boxed{41}"], tspec)
        self.assertAlmostEqual(stats.pass_rate, 0.5)
        self.assertGreater(stats.advantages[0], 0.0)
        self.assertLess(stats.advantages[1], 0.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(GraderError):
            grade_completion("hi", VerifiableTaskSpec(task_id="empty"))
        with self.assertRaises(GraderError):
            grade_rollout_group([], VerifiableTaskSpec(task_id="x", expected_math="1"))

    def test_cli_demo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["group_stats"]["group_size"], 3)


if __name__ == "__main__":
    unittest.main()
