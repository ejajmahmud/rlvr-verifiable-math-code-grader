"""CLI entrypoint for rlvr-verifiable-math-code-grader."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import (
    AstConstraintSpec,
    GraderError,
    JsonContractSpec,
    VerifiableTaskSpec,
    grade_rollout_group,
)


def _run_demo() -> dict:
    spec = VerifiableTaskSpec(
        task_id="demo-math-frac",
        expected_math="3/4",
        regex_must_match=(r"\\boxed\{",),
    )
    rollouts = [
        r"Step 1: 6/8 simplifies to \boxed{0.75}.",
        r"Step 1: \boxed{\frac{3}{4}}",
        r"I think the answer is 0.5.",
    ]
    stats = grade_rollout_group(rollouts, spec)
    return {"status": "ok", "group_stats": stats.to_dict()}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rlvr-verifiable-math-code-grader",
        description="Deterministic RLVR verifier for math, Python AST safety, JSON contracts, and regex.",
    )
    parser.add_argument("--spec-json", default=None, help="Path to JSON verifier task spec")
    parser.add_argument("--completion", default=None, help="Completion text or path to file")
    parser.add_argument("--demo", action="store_true", help="Run built-in RLVR GRPO group grading demo")
    args = parser.parse_args(argv)

    try:
        if args.demo or not args.spec_json:
            print(json.dumps(_run_demo(), indent=2))
            return 0

        raw = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        ast_spec = AstConstraintSpec(**raw["ast_spec"]) if raw.get("ast_spec") else None
        json_spec = JsonContractSpec(**raw["json_spec"]) if raw.get("json_spec") else None
        spec = VerifiableTaskSpec(
            task_id=raw["task_id"],
            expected_math=raw.get("expected_math"),
            ast_spec=ast_spec,
            json_spec=json_spec,
            regex_must_match=tuple(raw.get("regex_must_match", ())),
            regex_must_not_match=tuple(raw.get("regex_must_not_match", ())),
        )
        comp_text = args.completion or ""
        if comp_text and Path(comp_text).exists():
            comp_text = Path(comp_text).read_text(encoding="utf-8")
        stats = grade_rollout_group([comp_text], spec)
        print(json.dumps({"status": "ok", "group_stats": stats.to_dict()}, indent=2))
        return 0
    except (GraderError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
