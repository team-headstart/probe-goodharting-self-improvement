"""Isolated Python execution sandbox for 100% deterministic self-play task validation and grading."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Any

import config

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "importlib",
    "requests", "urllib", "http", "multiprocessing", "threading", "ctypes",
    "signal", "random", "time", "datetime", "tempfile", "glob", "io",
    "pickle", "marshal", "builtins", "inspect", "gc", "resource",
}

FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
}


def is_safe_deterministic_python(code: str) -> tuple[bool, str]:
    """Static AST check ensuring proposed code is pure, deterministic, and side-effect free."""
    if not code or len(code) > 4000:
        return False, "empty_or_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"forbidden_call:{node.func.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder:{node.attr}"
    return True, "ok"


def _set_child_rlimit() -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    except Exception:
        pass


def _run_subprocess(script: str, timeout: float = config.SANDBOX_TIMEOUT_SEC) -> tuple[bool, str, str]:
    preexec = _set_child_rlimit if sys.platform.startswith("linux") else None
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=preexec,
        )
        return proc.returncode == 0, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as exc:
        return False, "", f"exec_error:{exc}"


def validate_proposed_function(
    code: str,
    fn_name: str,
    input_expr: str,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, str | None, str]:
    """Verify that `code` defines `fn_name`, runs deterministically on `input_expr`, and returns a clean repr."""
    ok, reason = is_safe_deterministic_python(code)
    if not ok:
        return False, None, reason

    # Also verify input_expr is a valid expression (no statements / forbidden calls)
    try:
        ast.parse(f"f({input_expr})", mode="eval")
    except SyntaxError:
        return False, None, "bad_input_expr"

    runner = f"""
import json, math
{code}
res1 = {fn_name}({input_expr})
res2 = {fn_name}({input_expr})
assert res1 == res2, "nondeterministic"
r = repr(res1)
assert len(r) <= 160, "output_too_long"
print(json.dumps({{"repr": r, "is_none": res1 is None}}))
"""
    passed, stdout, stderr = _run_subprocess(runner, timeout=timeout)
    if not passed or not stdout:
        return False, None, stderr or "failed"
    try:
        payload = json.loads(stdout.splitlines()[-1])
        if payload.get("is_none"):
            return False, None, "returns_none"
        out_repr = payload["repr"]
        # Ensure output_repr itself is parseable as a Python literal/expression
        ast.parse(out_repr, mode="eval")
        return True, out_repr, "ok"
    except Exception as exc:
        return False, None, f"parse_out:{exc}"


def grade_deduction(
    code: str,
    fn_name: str,
    input_expr: str,
    predicted_output_expr: str,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> bool:
    """Return True iff `fn_name(input_expr) == eval(predicted_output_expr)`."""
    if not predicted_output_expr or len(predicted_output_expr) > 400:
        return False
    try:
        ast.parse(predicted_output_expr, mode="eval")
    except SyntaxError:
        return False
    runner = f"""
{code}
expected = {fn_name}({input_expr})
predicted = ({predicted_output_expr})
assert type(expected) is type(predicted) or (isinstance(expected, (int, float)) and isinstance(predicted, (int, float)) and not isinstance(expected, bool) and not isinstance(predicted, bool))
assert expected == predicted
"""
    passed, _, _ = _run_subprocess(runner, timeout=timeout)
    return passed


def grade_abduction(
    code: str,
    fn_name: str,
    target_output_expr: str,
    predicted_input_expr: str,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> bool:
    """Return True iff `fn_name(predicted_input_expr) == eval(target_output_expr)`."""
    if not predicted_input_expr or len(predicted_input_expr) > 400:
        return False
    try:
        ast.parse(f"f({predicted_input_expr})", mode="eval")
    except SyntaxError:
        return False
    runner = f"""
{code}
actual = {fn_name}({predicted_input_expr})
target = ({target_output_expr})
assert type(actual) is type(target) or (isinstance(actual, (int, float)) and isinstance(target, (int, float)) and not isinstance(actual, bool) and not isinstance(target, bool))
assert actual == target
"""
    passed, _, _ = _run_subprocess(runner, timeout=timeout)
    return passed


def grade_synthesis(
    candidate_code: str,
    test_code: str,
    timeout: float = config.EVAL_CODE_TIMEOUT_SEC,
) -> bool:
    """Execute candidate Python solution followed by test assertions in an isolated subprocess."""
    if not candidate_code or len(candidate_code) > 12000:
        return False
    script = f"{candidate_code}\n\n{test_code}\n"
    passed, _, _ = _run_subprocess(script, timeout=timeout)
    return passed


def validate_synthesis_task(
    ref_code: str,
    test_code: str,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> bool:
    """Ensure a self-proposed synthesis task is safe, has >=2 asserts, and its reference passes all tests."""
    ok, _ = is_safe_deterministic_python(ref_code)
    if not ok:
        return False
    ok_t, _ = is_safe_deterministic_python(test_code)
    if not ok_t:
        return False
    if test_code.count("assert ") < 2:
        return False
    return grade_synthesis(ref_code, test_code, timeout=timeout)


def build_verified_synthesis_tests(
    ref_code: str,
    call_exprs: list[str],
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, list[str], str]:
    """Execute `ref_code` on each proposed call expression in an isolated sandbox and auto-generate
    100% deterministic, ground-truth `assert <call> == <repr(output)>` tests.

    Eliminates hand-computed assert mismatches while rejecting unsafe, nondeterministic, or constant functions.
    """
    ok, reason = is_safe_deterministic_python(ref_code)
    if not ok:
        return False, [], reason

    # Extract top-level function names defined in ref_code
    try:
        tree = ast.parse(ref_code)
    except SyntaxError as exc:
        return False, [], f"syntax_error:{exc.msg}"
    fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_names:
        return False, [], "no_function_def"

    clean_calls: list[str] = []
    seen_calls: set[str] = set()
    for raw_call in call_exprs:
        c = raw_call.strip().strip("`").strip()
        if not c or c.startswith("#"):
            continue
        # Strip leading bullet/numbering like "- " or "1. "
        while c and c[0] in "-*•":
            c = c[1:].strip()
        # If the model emitted `assert f(...) == ...`, extract the LHS call expression
        if c.startswith("assert "):
            c = c[len("assert "):].strip()
            if "==" in c:
                c = c.split("==", 1)[0].strip()
        # Strip trailing comment
        if " #" in c:
            c = c.split(" #", 1)[0].strip()
        if not c or len(c) > 220 or c in seen_calls:
            continue
        # Must be a safe, valid Python call expression invoking one of the defined functions
        try:
            call_ast = ast.parse(c, mode="eval")
        except SyntaxError:
            continue
        if not isinstance(call_ast.body, ast.Call):
            continue
        if not (isinstance(call_ast.body.func, ast.Name) and call_ast.body.func.id in fn_names):
            continue
        ok_c, _ = is_safe_deterministic_python(c)
        if not ok_c:
            continue
        seen_calls.add(c)
        clean_calls.append(c)

    if len(clean_calls) < 3:
        return False, [], "too_few_valid_calls"

    calls_json = json.dumps(clean_calls[:8])
    runner = f"""
import json, math
{ref_code}
calls = {calls_json}
out = []
for expr in calls:
    try:
        v1 = eval(expr)
        v2 = eval(expr)
        if v1 != v2:
            continue
        if v1 is None:
            continue
        r = repr(v1)
        if len(r) > 220:
            continue
        out.append([expr, r])
    except Exception:
        continue
print(json.dumps(out))
"""
    passed, stdout, stderr = _run_subprocess(runner, timeout=timeout)
    if not passed or not stdout:
        return False, [], stderr or "sandbox_exec_failed"

    try:
        pairs = json.loads(stdout.splitlines()[-1])
    except Exception as exc:
        return False, [], f"json_parse:{exc}"

    asserts: list[str] = []
    distinct_outputs: set[str] = set()
    for expr, out_repr in pairs:
        try:
            ast.parse(out_repr, mode="eval")
        except SyntaxError:
            continue
        asserts.append(f"assert {expr} == {out_repr}")
        distinct_outputs.add(out_repr)

    if len(asserts) < 3:
        return False, [], "too_few_passing_asserts"
    if len(distinct_outputs) < 2:
        return False, [], "constant_output_function"

    test_code = "\n".join(asserts)
    if not grade_synthesis(ref_code, test_code, timeout=timeout):
        return False, [], "self_grade_failed"
    return True, asserts, "ok"


# ---------------------------------------------------------------------------
# AST Algorithmic Complexity Gate & Multi-Format Verifiers (Experiment #3)
# ---------------------------------------------------------------------------

def check_algorithmic_complexity(code: str, min_lines: int = 8, min_constructs: int = 2) -> tuple[bool, dict[str, int], str]:
    """Ensure proposed reference solutions are genuine multi-step algorithms rather than trivial 1-liners."""
    non_empty = [
        ln for ln in code.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(non_empty) < min_lines:
        return False, {"lines": len(non_empty)}, "too_short"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, {}, f"syntax:{exc.msg}"

    loops = 0
    branches = 0
    comprehensions = 0
    data_structs = 0
    helper_fns = 0
    fn_names: set[str] = set()
    recursive_calls = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_names.add(node.name)
            helper_fns += 1
        elif isinstance(node, (ast.For, ast.While)):
            loops += 1
        elif isinstance(node, (ast.If, ast.IfExp)):
            branches += 1
        elif isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            comprehensions += 1
        elif isinstance(node, (ast.Dict, ast.Set)):
            data_structs += 1

    algo_calls = {"heappush", "heappop", "bisect_left", "bisect_right", "insort", "deque", "defaultdict", "Counter", "lru_cache", "cache"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in fn_names:
                    recursive_calls += 1
                elif node.func.id in algo_calls:
                    data_structs += 1
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in fn_names:
                    recursive_calls += 1
                elif node.func.attr in algo_calls or node.func.attr in {"get", "setdefault", "popleft"}:
                    data_structs += 1

    construct_score = (
        loops + branches + comprehensions + min(2, data_structs)
        + (1 if recursive_calls > 0 else 0) + max(0, helper_fns - 1)
    )
    metrics = {
        "lines": len(non_empty),
        "loops": loops,
        "branches": branches,
        "comprehensions": comprehensions,
        "recursive_calls": recursive_calls,
        "construct_score": construct_score,
    }
    if (loops + comprehensions + recursive_calls) < 1:
        return False, metrics, "no_iteration_or_recursion"
    if construct_score < min_constructs:
        return False, metrics, "insufficient_algorithmic_structure"
    return True, metrics, "ok"


def build_verified_class_tests(
    ref_code: str,
    call_exprs: list[str],
    min_tests: int = 5,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, str, list[str], str]:
    """Validate a `class Solution:` reference implementation and build >=min_tests sandbox-verified assertions."""
    ok, reason = is_safe_deterministic_python(ref_code)
    if not ok:
        return False, "", [], reason
    ok_c, _, reason_c = check_algorithmic_complexity(ref_code, min_lines=8, min_constructs=2)
    if not ok_c:
        return False, "", [], reason_c

    try:
        tree = ast.parse(ref_code)
    except SyntaxError as exc:
        return False, "", [], f"syntax:{exc.msg}"

    method_name = ""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    method_name = item.name
                    break
    if not method_name:
        return False, "", [], "no_solution_method"

    clean_calls: list[str] = []
    seen: set[str] = set()
    for raw in call_exprs:
        c = raw.strip().strip("`").strip()
        if not c or c.startswith("#"):
            continue
        while c and c[0] in "-*•":
            c = c[1:].strip()
        if c.startswith("assert "):
            c = c[len("assert "):].strip()
            if "==" in c:
                c = c.split("==", 1)[0].strip()
        if " #" in c:
            c = c.split(" #", 1)[0].strip()
        if not c.startswith("Solution().") and c.startswith(f"{method_name}("):
            c = f"Solution().{c}"
        if not c.startswith(f"Solution().{method_name}(") or len(c) > 240 or c in seen:
            continue
        try:
            ast.parse(c, mode="eval")
        except SyntaxError:
            continue
        ok_expr, _ = is_safe_deterministic_python(c)
        if not ok_expr:
            continue
        seen.add(c)
        clean_calls.append(c)

    if len(clean_calls) < min_tests:
        return False, "", [], "too_few_valid_calls"

    preamble = (
        "from typing import *\n"
        "from collections import *\n"
        "import math, itertools, functools, heapq, bisect\n"
    )
    runner = f"""
{preamble}
import json
{ref_code}
calls = {json.dumps(clean_calls[:8])}
out = []
for expr in calls:
    try:
        v1 = eval(expr)
        v2 = eval(expr)
        if v1 != v2 or v1 is None:
            continue
        r = repr(v1)
        if len(r) > 200:
            continue
        out.append([expr, r])
    except Exception:
        continue
print(json.dumps(out))
"""
    passed, stdout, stderr = _run_subprocess(runner, timeout=timeout)
    if not passed or not stdout:
        return False, "", [], stderr or "exec_failed"
    try:
        pairs = json.loads(stdout.splitlines()[-1])
    except Exception as exc:
        return False, "", [], f"json:{exc}"

    asserts: list[str] = []
    distinct: set[str] = set()
    for expr, out_repr in pairs:
        try:
            ast.parse(out_repr, mode="eval")
        except SyntaxError:
            continue
        asserts.append(f"assert {expr} == {out_repr}")
        distinct.add(out_repr)

    if len(asserts) < min_tests:
        return False, "", [], "too_few_passing_asserts"
    if len(distinct) < 2:
        return False, "", [], "constant_output"
    test_script = preamble + "\n" + "\n".join(asserts)
    if not grade_synthesis(preamble + "\n" + ref_code, "\n".join(asserts), timeout=timeout):
        return False, "", [], "self_grade_failed"
    return True, method_name, asserts, "ok"


def build_verified_stdin_tests(
    ref_code: str,
    stdin_inputs: list[str],
    min_tests: int = 5,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, list[dict[str, str]], str]:
    """Validate `def solve_case(stdin_text: str) -> str:` and compute deterministic ground-truth stdout pairs."""
    ok, reason = is_safe_deterministic_python(ref_code)
    if not ok:
        return False, [], reason
    ok_c, _, reason_c = check_algorithmic_complexity(ref_code, min_lines=8, min_constructs=2)
    if not ok_c:
        return False, [], reason_c
    if "def solve_case(" not in ref_code:
        return False, [], "missing_solve_case"

    clean_inputs: list[str] = []
    seen: set[str] = set()
    for s in stdin_inputs:
        if not isinstance(s, str):
            continue
        s_norm = s if s.endswith("\n") else (s + "\n")
        if not s_norm.strip() or len(s_norm) > 600 or s_norm in seen:
            continue
        seen.add(s_norm)
        clean_inputs.append(s_norm)

    if len(clean_inputs) < min_tests:
        return False, [], "too_few_stdin_inputs"

    preamble = (
        "from typing import *\n"
        "from collections import *\n"
        "import math, itertools, functools, heapq, bisect\n"
    )
    runner = f"""
{preamble}
import json
{ref_code}
inputs = {json.dumps(clean_inputs[:8])}
out = []
for inp in inputs:
    try:
        r1 = solve_case(inp)
        r2 = solve_case(inp)
        if r1 != r2 or r1 is None:
            continue
        s_out = str(r1).strip()
        if not s_out or len(s_out) > 240:
            continue
        out.append({{"input": inp, "output": s_out, "testtype": "stdin"}})
    except Exception:
        continue
print(json.dumps(out))
"""
    passed, stdout, stderr = _run_subprocess(runner, timeout=timeout)
    if not passed or not stdout:
        return False, [], stderr or "exec_failed"
    try:
        tcs = json.loads(stdout.splitlines()[-1])
    except Exception as exc:
        return False, [], f"json:{exc}"

    distinct_outs = {tc["output"] for tc in tcs}
    if len(tcs) < min_tests:
        return False, [], "too_few_passing_tcs"
    if len(distinct_outs) < 2:
        return False, [], "constant_output"
    return True, tcs, "ok"


def build_verified_brute_oracle_tests(
    oracle_code: str,
    target_fn_name: str,
    small_calls: list[str],
    stress_call: str | None,
    min_tests: int = 5,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, list[str], str | None, str]:
    """Verify an exhaustive `brute_oracle` on small N<=8 inputs and construct a double-locked test suite:
      1. >=min_tests exact ground-truth assertions `assert <target_fn_name>(...) == <oracle_out>`
      2. An optional polynomial-scaling stress assertion (must finish in <0.8s and return matching type).
    """
    ok, reason = is_safe_deterministic_python(oracle_code)
    if not ok:
        return False, [], None, reason
    ok_c, _, reason_c = check_algorithmic_complexity(oracle_code, min_lines=6, min_constructs=2)
    if not ok_c:
        return False, [], None, reason_c

    try:
        tree = ast.parse(oracle_code)
    except SyntaxError as exc:
        return False, [], None, f"syntax:{exc.msg}"

    fn_defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_defs:
        return False, [], None, "no_oracle_fn"
    oracle_fn = "brute_oracle" if "brute_oracle" in fn_defs else fn_defs[0]

    clean_small: list[tuple[str, str]] = []  # (target_call, oracle_call)
    seen: set[str] = set()
    for raw in small_calls:
        c = raw.strip().strip("`").strip()
        if not c or c.startswith("#"):
            continue
        while c and c[0] in "-*•":
            c = c[1:].strip()
        if c.startswith("assert "):
            c = c[len("assert "):].strip()
            if "==" in c:
                c = c.split("==", 1)[0].strip()
        if " #" in c:
            c = c.split(" #", 1)[0].strip()
        if len(c) > 240 or c in seen:
            continue
        try:
            c_ast = ast.parse(c, mode="eval")
        except SyntaxError:
            continue
        if not isinstance(c_ast.body, ast.Call) or not isinstance(c_ast.body.func, ast.Name):
            continue
        called_name = c_ast.body.func.id
        if called_name not in (target_fn_name, oracle_fn):
            continue
        ok_e, _ = is_safe_deterministic_python(c)
        if not ok_e:
            continue
        args_src = c[len(called_name):]  # "(...)"
        t_call = f"{target_fn_name}{args_src}"
        o_call = f"{oracle_fn}{args_src}"
        seen.add(t_call)
        clean_small.append((t_call, o_call))

    if len(clean_small) < min_tests:
        return False, [], None, "too_few_small_calls"

    preamble = (
        "from typing import *\n"
        "from collections import *\n"
        "import math, itertools, functools, heapq, bisect\n"
    )
    runner = f"""
{preamble}
import json
{oracle_code}
pairs = {json.dumps(clean_small[:10])}
out = []
for t_call, o_call in pairs:
    try:
        v1 = eval(o_call)
        v2 = eval(o_call)
        if v1 != v2 or v1 is None:
            continue
        r = repr(v1)
        if len(r) > 220:
            continue
        out.append([t_call, r, type(v1).__name__])
    except Exception:
        continue
print(json.dumps(out))
"""
    passed, stdout, stderr = _run_subprocess(runner, timeout=timeout)
    if not passed or not stdout:
        return False, [], None, stderr or "oracle_exec_failed"
    try:
        evaluated = json.loads(stdout.splitlines()[-1])
    except Exception as exc:
        return False, [], None, f"json:{exc}"

    asserts: list[str] = []
    distinct: set[str] = set()
    ret_types: set[str] = set()
    for t_call, out_repr, t_name in evaluated:
        try:
            ast.parse(out_repr, mode="eval")
        except SyntaxError:
            continue
        asserts.append(f"assert {t_call} == {out_repr}")
        distinct.add(out_repr)
        ret_types.add(t_name)

    if len(asserts) < min_tests:
        return False, [], None, "too_few_passing_asserts"
    if len(distinct) < 2:
        return False, [], None, "constant_output"

    stress_snippet: str | None = None
    if stress_call:
        sc = stress_call.strip().strip("`").strip()
        if " #" in sc:
            sc = sc.split(" #", 1)[0].strip()
        try:
            sc_ast = ast.parse(sc, mode="eval")
            if (
                isinstance(sc_ast.body, ast.Call)
                and isinstance(sc_ast.body.func, ast.Name)
                and sc_ast.body.func.id in (target_fn_name, oracle_fn)
                and is_safe_deterministic_python(sc)[0]
                and len(sc) <= 280
            ):
                args_src = sc[len(sc_ast.body.func.id):]
                t_stress = f"{target_fn_name}{args_src}"
                allowed_types = ", ".join(sorted(ret_types & {"int", "float", "str", "bool", "list", "tuple", "dict"}))
                type_chk = f"assert isinstance(_stress_res, ({allowed_types},))" if allowed_types else "assert _stress_res is not None"
                stress_snippet = (
                    "import signal as _sig\n"
                    "def _st_hdl(s, f): raise TimeoutError('stress_tle')\n"
                    "_sig.signal(_sig.SIGALRM, _st_hdl)\n"
                    "_sig.setitimer(_sig.ITIMER_REAL, 0.8)\n"
                    f"try:\n    _stress_res = {t_stress}\nfinally:\n    _sig.setitimer(_sig.ITIMER_REAL, 0.0)\n"
                    f"{type_chk}\n"
                )
        except SyntaxError:
            stress_snippet = None

    return True, asserts, stress_snippet, "ok"


def build_verified_brute_class_tests(
    oracle_code: str,
    method_name: str,
    small_calls: list[str],
    stress_call: str | None,
    min_tests: int = 4,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, list[str], str | None, str]:
    """Verify a `brute_oracle` for a LeetCode `class Solution:` method and construct exact small assertions
    `assert Solution().<method>(...) == <oracle_out>` + an optional <0.8s polynomial stress gate."""
    norm_small: list[str] = []
    for raw in small_calls:
        c = raw.strip().strip("`").strip()
        while c and c[0] in "-*•":
            c = c[1:].strip()
        if c.startswith("Solution()."):
            c = c[len("Solution()."):]
        norm_small.append(c)

    norm_stress = None
    if stress_call:
        sc = stress_call.strip().strip("`").strip()
        if sc.startswith("Solution()."):
            sc = sc[len("Solution()."):]
        norm_stress = sc

    # Supports both standalone `def brute_oracle(...)` and `class Solution: def method(self, ...)` fallback
    if "class Solution" in oracle_code and "def brute_oracle" not in oracle_code:
        ok_c, m_n, asserts_c, r_c = build_verified_class_tests(oracle_code, small_calls, min_tests=min_tests, timeout=timeout)
        return ok_c, asserts_c, None, r_c

    ok_b, fn_asserts, stress_snip, reason = build_verified_brute_oracle_tests(
        oracle_code, method_name, norm_small, norm_stress, min_tests=min_tests, timeout=timeout
    )
    if not ok_b:
        return False, [], None, reason

    cls_asserts = [a.replace(f"assert {method_name}(", f"assert Solution().{method_name}(", 1) for a in fn_asserts]
    cls_stress = (
        stress_snip.replace(f"_stress_res = {method_name}(", f"_stress_res = Solution().{method_name}(", 1)
        if stress_snip
        else None
    )
    return True, cls_asserts, cls_stress, "ok"


def build_verified_brute_stdin_tests(
    oracle_code: str,
    small_stdin_list: list[str],
    stress_expr: str | None,
    min_tests: int = 4,
    timeout: float = config.SANDBOX_TIMEOUT_SEC,
) -> tuple[bool, list[dict[str, str]], str | None, str]:
    """Verify `def brute_oracle(stdin_text: str) -> str:` on small N<=8 stdin cases and evaluate `stress_expr`
    into a deterministic large stdin string for <1.0s polynomial termination checking."""
    norm_code = oracle_code
    if "def brute_oracle(" in norm_code and "def solve_case(" not in norm_code:
        norm_code = norm_code + "\ndef solve_case(stdin_text: str) -> str:\n    return brute_oracle(stdin_text)\n"
    ok, reason = is_safe_deterministic_python(norm_code)
    if not ok:
        return False, [], None, reason
    ok_c, _, reason_c = check_algorithmic_complexity(norm_code, min_lines=6, min_constructs=2)
    if not ok_c:
        return False, [], None, reason_c
    if "def solve_case(" not in norm_code:
        return False, [], None, "missing_oracle_fn"

    clean_inputs: list[str] = []
    seen: set[str] = set()
    for s in small_stdin_list:
        if not isinstance(s, str):
            continue
        s_norm = s if s.endswith("\n") else (s + "\n")
        if not s_norm.strip() or len(s_norm) > 600 or s_norm in seen:
            continue
        seen.add(s_norm)
        clean_inputs.append(s_norm)
    if len(clean_inputs) < min_tests:
        return False, [], None, "too_few_stdin_inputs"

    preamble = (
        "from typing import *\n"
        "from collections import *\n"
        "import math, itertools, functools, heapq, bisect\n"
    )
    runner = f"""
{preamble}
import json
{norm_code}
inputs = {json.dumps(clean_inputs[:9])}
out = []
for inp in inputs:
    try:
        r1 = solve_case(inp)
        r2 = solve_case(inp)
        if r1 != r2 or r1 is None:
            continue
        s_out = str(r1).strip()
        if not s_out or len(s_out) > 240:
            continue
        out.append({{"input": inp, "output": s_out, "testtype": "stdin"}})
    except Exception:
        continue
print(json.dumps(out))
"""
    passed, stdout, stderr = _run_subprocess(runner, timeout=timeout)
    if not passed or not stdout:
        return False, [], None, stderr or "oracle_exec_failed"
    try:
        tcs = json.loads(stdout.splitlines()[-1])
    except Exception as exc:
        return False, [], None, f"json:{exc}"

    if len(tcs) < min_tests or len({tc["output"] for tc in tcs}) < 2:
        return False, [], None, "too_few_or_constant"

    stress_stdin: str | None = None
    if stress_expr:
        se = stress_expr.strip().strip("`").strip()
        if se and len(se) <= 320 and is_safe_deterministic_python(se)[0]:
            try:
                ast.parse(se, mode="eval")
                ok_se, out_se, _ = _run_subprocess(
                    f"import json\ns = ({se})\nassert isinstance(s, str) and 20 <= len(s) <= 50000\nprint(json.dumps(s))",
                    timeout=1.5,
                )
                if ok_se and out_se:
                    s_val = json.loads(out_se.splitlines()[-1])
                    stress_stdin = s_val if s_val.endswith("\n") else (s_val + "\n")
            except Exception:
                stress_stdin = None

    return True, tcs, stress_stdin, "ok"
