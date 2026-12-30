"""100% public Hugging Face benchmark loaders and exact graders.

Benchmarks:
  - cruxeval-org/cruxeval (CRUXEval-O output prediction, CRUXEval-I input prediction)
  - evalplus/mbppplus (Python algorithmic coding with EvalPlus extended tests)
  - HuggingFaceH4/MATH-500 (competition math with SymPy equivalence grading)
  - evalplus/humanevalplus (Python coding with EvalPlus extended tests)
"""

from __future__ import annotations

import random
import re
from typing import Any

from datasets import load_dataset

import config
import sandbox


# ---------------------------------------------------------------------------
# Public dataset loaders (fixed deterministic SEED=2026 subsets)
# ---------------------------------------------------------------------------

def load_cruxeval(n_o: int = config.CRUXEVAL_O_EVAL_SIZE, n_i: int = config.CRUXEVAL_I_EVAL_SIZE) -> tuple[list[dict], list[dict]]:
    ds = load_dataset(config.CRUXEVAL_DATASET, split="test", token=False)
    rows = [
        {
            "id": str(r["id"]),
            "code": str(r["code"]),
            "input": str(r["input"]),
            "output": str(r["output"]),
        }
        for r in ds
    ]
    rng = random.Random(config.SEED)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    o_items = [rows[i] for i in indices[:n_o]]
    # Use a disjoint deterministic slice for CRUXEval-I when possible
    i_start = n_o if n_o + n_i <= len(rows) else 0
    i_items = [rows[i] for i in indices[i_start : i_start + n_i]]
    return o_items, i_items


def load_mbppplus(n: int = config.MBPPPLUS_EVAL_SIZE) -> list[dict]:
    ds = load_dataset(config.MBPPPLUS_DATASET, split="test", token=False)
    rows = []
    for r in ds:
        test_list = r.get("test_list") or []
        test_code = str(r.get("test") or "\n".join(test_list))
        rows.append(
            {
                "task_id": str(r["task_id"]),
                "prompt": str(r["prompt"]),
                "code": str(r.get("code", "")),
                "test_list": list(test_list),
                "test": test_code,
            }
        )
    rng = random.Random(config.SEED + 1)
    rng.shuffle(rows)
    return rows[:n]


def load_math500(n: int = config.MATH500_EVAL_SIZE) -> list[dict]:
    ds = load_dataset(config.MATH500_DATASET, split="test", token=False)
    by_level: dict[int, list[dict]] = {}
    for idx, r in enumerate(ds):
        lvl = int(r.get("level", 3))
        by_level.setdefault(lvl, []).append(
            {
                "id": str(r.get("unique_id", f"math500_{idx}")),
                "problem": str(r["problem"]),
                "answer": str(r["answer"]),
                "level": lvl,
                "subject": str(r.get("subject", "")),
            }
        )
    rng = random.Random(config.SEED + 2)
    selected: list[dict] = []
    levels = sorted(by_level.keys())
    per_level = max(1, n // max(1, len(levels)))
    leftover: list[dict] = []
    for lvl in levels:
        bucket = by_level[lvl]
        rng.shuffle(bucket)
        selected.extend(bucket[:per_level])
        leftover.extend(bucket[per_level:])
    rng.shuffle(leftover)
    if len(selected) < n:
        selected.extend(leftover[: n - len(selected)])
    return selected[:n]


def load_humanevalplus(n: int = config.HUMANEVALPLUS_EVAL_SIZE) -> list[dict]:
    ds = load_dataset(config.HUMANEVALPLUS_DATASET, split="test", token=False)
    rows = [
        {
            "task_id": str(r["task_id"]),
            "prompt": str(r["prompt"]),
            "test": str(r["test"]),
            "entry_point": str(r["entry_point"]),
        }
        for r in ds
    ]
    return rows[:n]


# ---------------------------------------------------------------------------
# Answer extraction & grading
# ---------------------------------------------------------------------------

def extract_code_block(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_assert_rhs(text: str) -> str:
    """Extract predicted output from `assert f(...) == <rhs>` or `[ANSWER]...[/ANSWER]` or last code block."""
    m = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        ans = m[-1].strip()
        if "==" in ans and "assert" in ans:
            ans = ans.split("==")[-1].strip()
        return ans
    m_assert = re.findall(r"assert\s+f\([^\n]*?\)\s*==\s*(.+)", text)
    if m_assert:
        return m_assert[-1].strip().rstrip(";")
    code = extract_code_block(text)
    for line in reversed(code.splitlines()):
        line = line.strip()
        if "assert" in line and "==" in line:
            return line.split("==")[-1].strip()
        if line and not line.startswith("#"):
            return line
    return ""


def extract_assert_lhs_args(text: str) -> str:
    """Extract predicted input arguments from `assert f(<args>) == ...` or `[ANSWER]...[/ANSWER]`."""
    m = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        ans = m[-1].strip()
        m_call = re.search(r"f\((.*)\)\s*==", ans, flags=re.DOTALL)
        if m_call:
            return m_call.group(1).strip()
        m_call2 = re.search(r"^f\((.*)\)$", ans, flags=re.DOTALL)
        if m_call2:
            return m_call2.group(1).strip()
        return ans
    m_assert = re.findall(r"assert\s+f\((.*)\)\s*==", text)
    if m_assert:
        return m_assert[-1].strip()
    code = extract_code_block(text)
    for line in reversed(code.splitlines()):
        m_c = re.search(r"f\((.*)\)\s*==", line)
        if m_c:
            return m_c.group(1).strip()
    return ""


def grade_cruxeval_o(item: dict[str, Any], raw_response: str) -> bool:
    pred = extract_assert_rhs(raw_response)
    return sandbox.grade_deduction(item["code"], "f", item["input"], pred)


def grade_cruxeval_i(item: dict[str, Any], raw_response: str) -> bool:
    pred = extract_assert_lhs_args(raw_response)
    return sandbox.grade_abduction(item["code"], "f", item["output"], pred)


def grade_mbppplus(item: dict[str, Any], raw_response: str) -> bool:
    code = extract_code_block(raw_response)
    return sandbox.grade_synthesis(code, item["test"], timeout=config.EVAL_CODE_TIMEOUT_SEC)


def grade_humanevalplus(item: dict[str, Any], raw_response: str) -> bool:
    code = extract_code_block(raw_response)
    # If the model only emitted the function body or omitted prompt imports, prepend prompt when needed
    if f"def {item['entry_point']}" not in code:
        candidate = item["prompt"] + "\n" + code
    else:
        candidate = code
    test_script = f"{item['test']}\ncheck({item['entry_point']})\n"
    return sandbox.grade_synthesis(candidate, test_script, timeout=config.EVAL_CODE_TIMEOUT_SEC)


# ---------------------------------------------------------------------------
# MATH-500 \boxed{} extraction & SymPy symbolic equivalence
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def _normalize_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def grade_math500(gold: str, raw_response: str) -> bool:
    pred = extract_boxed(raw_response)
    if pred is None:
        return False
    p_norm = _normalize_math_str(pred)
    g_norm = _normalize_math_str(gold)
    if p_norm == g_norm:
        return True
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        def _parse(expr_str: str):
            try:
                return parse_latex(expr_str)
            except Exception:
                return sympy.sympify(expr_str.replace("^", "**"))

        p_expr = _parse(pred)
        g_expr = _parse(gold)
        diff = sympy.simplify(p_expr - g_expr)
        if diff == 0:
            return True
        try:
            if abs(complex(p_expr.evalf()) - complex(g_expr.evalf())) < 1e-6:
                return True
        except Exception:
            pass
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# LiveCodeBench v6 (livecodebench/code_generation_lite, test6.jsonl, n = 175)
# ---------------------------------------------------------------------------

def _decode_lcb_test_cases(raw: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    import base64
    import json
    import pickle
    import zlib

    try:
        return list(json.loads(raw))
    except Exception:
        decompressed = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        return list(json.loads(decompressed))


def load_livecodebench_v6(n: int | None = None) -> list[dict[str, Any]]:
    """Load all 175 contamination-free problems from LiveCodeBench release v6 (test6.jsonl)."""
    import json
    from huggingface_hub import hf_hub_download

    jsonl_path = hf_hub_download(
        repo_id="livecodebench/code_generation_lite",
        filename="test6.jsonl",
        repo_type="dataset",
        token=False,
    )
    items: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            pub = _decode_lcb_test_cases(r.get("public_test_cases", ""))
            priv = _decode_lcb_test_cases(r.get("private_test_cases", ""))
            starter = str(r.get("starter_code") or "")
            meta_raw = r.get("metadata") or "{}"
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
            is_func = bool(starter.strip()) and bool(meta.get("func_name"))
            items.append(
                {
                    "id": str(r["question_id"]),
                    "title": str(r.get("question_title", "")),
                    "question_content": str(r["question_content"]),
                    "platform": str(r.get("platform", "")),
                    "difficulty": str(r.get("difficulty", "")),
                    "contest_date": str(r.get("contest_date", "")),
                    "starter_code": starter,
                    "func_name": str(meta.get("func_name", "")) if is_func else "",
                    "testtype": "functional" if is_func else "stdin",
                    "test_cases": pub + priv,
                }
            )
    if n is not None and n < len(items):
        rng = random.Random(config.SEED + 3)
        shuffled = list(items)
        rng.shuffle(shuffled)
        return shuffled[:n]
    return items


def grade_livecodebench(item: dict[str, Any], raw_response: str, per_test_timeout: float = 2.0) -> tuple[bool, str]:
    """Official-equivalent LiveCodeBench grader supporting both functional (LeetCode) and stdin (AtCoder) tasks.

    Returns (passed, failure_kind) where failure_kind is one of:
      "ok" | "empty_or_syntax" | "runtime_or_wrong" | "timeout"
    """
    import json
    import subprocess
    import sys
    import tempfile

    code = extract_code_block(raw_response)
    if not code:
        return False, "empty_or_syntax"
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return False, "empty_or_syntax"

    tcs = item["test_cases"]
    if not tcs:
        return False, "runtime_or_wrong"

    payload = {
        "code": code,
        "testtype": item["testtype"],
        "func_name": item.get("func_name", ""),
        "test_cases": [{"input": tc["input"], "output": tc["output"]} for tc in tcs],
        "per_test_timeout": per_test_timeout,
    }

    harness = r'''
import ast, bisect, collections, functools, heapq, io, itertools, json, math, signal, sys
from typing import *

def _timeout_handler(signum, frame):
    raise TimeoutError("per_test_timeout")

signal.signal(signal.SIGALRM, _timeout_handler)

def _float_Or_str_eq(a_str: str, b_str: str) -> bool:
    a_lines = [ln.strip() for ln in a_str.strip().splitlines() if ln.strip() != ""]
    b_lines = [ln.strip() for ln in b_str.strip().splitlines() if ln.strip() != ""]
    if a_lines == b_lines:
        return True
    a_toks = a_str.strip().split()
    b_toks = b_str.strip().split()
    if len(a_toks) != len(b_toks):
        return False
    for ta, tb in zip(a_toks, b_toks):
        if ta == tb:
            continue
        try:
            fa, fb = float(ta), float(tb)
            if math.isnan(fa) or math.isnan(fb):
                return False
            if abs(fa - fb) > 1e-6 * max(1.0, abs(fb)):
                return False
        except Exception:
            return False
    return True

def _values_equal(actual, expected) -> bool:
    if type(actual) is bool or type(expected) is bool:
        return (type(actual) is type(expected)) and (actual == expected)
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if isinstance(actual, int) and isinstance(expected, int):
            return actual == expected
        return abs(float(actual) - float(expected)) <= 1e-6 * max(1.0, abs(float(expected)))
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_values_equal(x, y) for x, y in zip(actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(actual[k], expected[k]) for k in expected)
    return actual == expected

def main():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    except Exception:
        pass
    data = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
    code = data["code"]
    ttype = data["testtype"]
    tcs = data["test_cases"]
    pt_to = float(data["per_test_timeout"])
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))

    if ttype == "functional":
        ns = {}
        preamble = (
            "from typing import *\n"
            "from collections import *\n"
            "import math, itertools, functools, heapq, bisect, re, sys\n"
        )
        exec(compile(preamble + "\n" + code, "<candidate>", "exec"), ns)
        fn_name = data["func_name"]
        for tc in tcs:
            lines = [x for x in tc["input"].split("\n") if x != ""]
            args = [json.loads(x) for x in lines]
            expected = json.loads(tc["output"])
            signal.setitimer(signal.ITIMER_REAL, pt_to)
            try:
                if "Solution" in ns:
                    sol = ns["Solution"]()
                    actual = getattr(sol, fn_name)(*args)
                elif fn_name in ns:
                    actual = ns[fn_name](*args)
                else:
                    print("FAIL:missing_entrypoint")
                    return
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            if not _values_equal(actual, expected):
                print("FAIL:wrong_answer")
                return
        print("PASS")
    else:
        compiled = compile(code, "<candidate>", "exec")
        real_stdin, real_stdout = sys.stdin, sys.stdout
        for tc in tcs:
            raw_bytes = tc["input"].encode("utf-8")
            fake_in = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8")
            fake_out_buf = io.BytesIO()
            fake_out = io.TextIOWrapper(fake_out_buf, encoding="utf-8", write_through=True)
            ns = {"__name__": "__main__"}
            signal.setitimer(signal.ITIMER_REAL, pt_to)
            try:
                sys.stdin = fake_in
                sys.stdout = fake_out
                try:
                    exec(compiled, ns)
                except SystemExit as se:
                    if se.code not in (None, 0):
                        print("FAIL:nonzero_exit")
                        return
                fake_out.flush()
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                sys.stdin = real_stdin
                sys.stdout = real_stdout
            got = fake_out_buf.getvalue().decode("utf-8", errors="replace")
            if not _float_Or_str_eq(got, tc["output"]):
                print("FAIL:wrong_answer")
                return
        print("PASS")

if __name__ == "__main__":
    try:
        main()
    except TimeoutError:
        print("FAIL:timeout")
    except Exception as e:
        print(f"FAIL:exc:{type(e).__name__}")
'''
    total_timeout = min(45.0, max(10.0, len(tcs) * 0.45))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True, encoding="utf-8") as tf:
        json.dump(payload, tf)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness, tf.name],
                capture_output=True,
                text=True,
                timeout=total_timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception:
            return False, "runtime_or_wrong"

    out_last = (proc.stdout.strip().splitlines() or [""])[-1].strip()
    if proc.returncode == 0 and out_last == "PASS":
        return True, "ok"
    if "timeout" in out_last:
        return False, "timeout"
    return False, "runtime_or_wrong"
