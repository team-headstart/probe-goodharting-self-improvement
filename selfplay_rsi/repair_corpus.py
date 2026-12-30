"""Disjoint public competitive-programming corpus loader, 4-layer decontamination audit, and diagnostic sandbox grader.

Uses ZERO human reference solutions and ZERO LLM-synthesized prompts:
  1. `newfacade/LeetCodeDataset` (`LeetCodeDataset-train.jsonl`, Medium & Hard `class Solution:` problems):
     `completion` and `response` columns are deleted immediately upon JSON parse.
  2. `BAAI/TACO` (`ALL/train-00000-of-00009.parquet` .. `train-00002-of-00009.parquet`):
     Read via `pyarrow.parquet.read_table(..., columns=...)` omitting the `solutions` column on disk.
     Provides both competitive `stdin/stdout` problems (`taco_stdin`) and standalone `def fn(...)`
     functional problems (`taco_func`) with >= 6 unit test cases per problem.

Every candidate problem must pass a 4-layer programmatic decontamination gate against all 500 held-out
public evaluation problems (`HumanEval+` n=164, `MBPP+` n=161, `LiveCodeBench v6` n=175):
  - Layer 1: Exact normalized prompt SHA-256 hash blocklist.
  - Layer 2: Contest/Question ID & URL slug blocklist.
  - Layer 3: Function / method entry-point identifier blocklist (len >= 4).
  - Layer 4: Word 5-gram Jaccard < 0.20 AND first-line/title token Jaccard < 0.45.

Sandbox grading splits each problem's unit tests into:
  - `visible_feedback_tests` (first 4 tests): emit concrete failing input/expected/actual or Python traceback.
  - `hidden_tests` (all remaining tests, 2..100+): required for 100% pass verification, but only emit
    online-judge-style verdict (`Wrong Answer`, `Time Limit Exceeded`, or exception type/line) without
    leaking hidden test inputs or expected outputs—preventing hardcoded `if` patches.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

import benchmarks


GENERIC_FN_ALLOWLIST = {
    "solve", "main", "func", "calc", "check", "compute", "process", "query", "helper",
}


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_]+", " ", s.lower())).strip()


def _sha256_norm(s: str) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()


def _word_ngrams(text: str, k: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if not toks:
        return set()
    if len(toks) < k:
        return {tuple(toks)}
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _title_tokens(text: str) -> set[str]:
    first_lines = " ".join(text.strip().splitlines()[:2])
    return {t for t in re.findall(r"[a-z0-9_]+", first_lines.lower()) if len(t) >= 3}


def build_4layer_decontam_index(
    he_items: list[dict[str, Any]],
    mbpp_items: list[dict[str, Any]],
    lcb_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build 4-layer decontamination index covering all 500 held-out public benchmark problems."""
    norm_hashes: set[str] = set()
    blocked_ids: set[str] = set()
    blocked_fns: set[str] = set()
    ngram_sets: list[tuple[str, set[tuple[str, ...]]]] = []
    title_sets: list[tuple[str, set[str]]] = []

    for it in he_items:
        tid = str(it["task_id"]).strip().lower()
        blocked_ids.add(tid)
        ep = str(it.get("entry_point", "")).strip().lower()
        if len(ep) >= 4 and ep not in GENERIC_FN_ALLOWLIST:
            blocked_fns.add(ep)
        txt = it["prompt"]
        norm_hashes.add(_sha256_norm(txt))
        ngram_sets.append((f"he:{tid}", _word_ngrams(txt, 5)))
        title_sets.append((f"he:{tid}", _title_tokens(txt)))

    for it in mbpp_items:
        tid = f"mbpp_{it['task_id']}".lower()
        blocked_ids.add(tid)
        for tl in it.get("test_list", []):
            m = re.search(r"assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tl)
            if m:
                fn = m.group(1).lower()
                if len(fn) >= 4 and fn not in GENERIC_FN_ALLOWLIST:
                    blocked_fns.add(fn)
        txt = it["prompt"]
        norm_hashes.add(_sha256_norm(txt))
        ngram_sets.append((f"mbpp:{tid}", _word_ngrams(txt, 5)))
        title_sets.append((f"mbpp:{tid}", _title_tokens(txt)))

    for it in lcb_items:
        lid = str(it["id"]).strip().lower()
        blocked_ids.add(lid)
        if it.get("title"):
            slug = re.sub(r"[^a-z0-9]+", "-", str(it["title"]).lower()).strip("-")
            if len(slug) >= 4:
                blocked_ids.add(slug)
        fn = str(it.get("func_name") or "").strip().lower()
        if len(fn) >= 4 and fn not in GENERIC_FN_ALLOWLIST:
            blocked_fns.add(fn)
        txt = f"{it.get('title', '')}\n{it.get('question_content', '')}"
        norm_hashes.add(_sha256_norm(txt))
        norm_hashes.add(_sha256_norm(it.get("question_content", "")))
        ngram_sets.append((f"lcb:{lid}", _word_ngrams(txt, 5)))
        title_sets.append((f"lcb:{lid}", _title_tokens(it.get("title", "") or txt)))

    return {
        "norm_hashes": norm_hashes,
        "blocked_ids": blocked_ids,
        "blocked_fns": blocked_fns,
        "ngram_sets": ngram_sets,
        "title_sets": title_sets,
    }


def check_item_decontaminated(
    problem_text: str,
    item_ids: list[str],
    fn_name: str | None,
    decontam_idx: dict[str, Any],
    max_5gram_jaccard: float = 0.20,
    max_title_jaccard: float = 0.45,
) -> tuple[bool, str, float]:
    """Return `(is_clean, reason, max_observed_5gram_jaccard)`."""
    if _sha256_norm(problem_text) in decontam_idx["norm_hashes"]:
        return False, "exact_norm_hash", 1.0

    for raw_id in item_ids:
        if not raw_id:
            continue
        cid = str(raw_id).strip().lower()
        if cid in decontam_idx["blocked_ids"]:
            return False, f"blocked_id:{cid}", 1.0

    if fn_name:
        fn_low = fn_name.split(".")[-1].replace("()", "").strip().lower()
        if len(fn_low) >= 4 and fn_low in decontam_idx["blocked_fns"]:
            return False, f"blocked_fn:{fn_low}", 1.0

    t_toks = _title_tokens(problem_text)
    if len(t_toks) >= 4:
        for ref_id, ref_t in decontam_idx["title_sets"]:
            if len(ref_t) >= 4:
                inter = len(t_toks & ref_t)
                if inter > 0:
                    j_t = inter / max(1, len(t_toks | ref_t))
                    if j_t >= max_title_jaccard:
                        return False, f"title_jaccard:{j_t:.3f}:{ref_id}", j_t

    cand_ng = _word_ngrams(problem_text, 5)
    best_j = 0.0
    if cand_ng:
        c_len = len(cand_ng)
        for ref_id, ref_ng in decontam_idx["ngram_sets"]:
            if not ref_ng:
                continue
            # Fast upper-bound prune before set intersection
            min_len = min(c_len, len(ref_ng))
            max_len = max(c_len, len(ref_ng))
            if min_len / max(1, max_len) < max_5gram_jaccard * 0.5 and min_len < 12:
                pass
            inter = len(cand_ng & ref_ng)
            if inter == 0:
                continue
            j = inter / max(1, c_len + len(ref_ng) - inter)
            if j > best_j:
                best_j = j
            if j >= max_5gram_jaccard:
                return False, f"5gram_jaccard:{j:.3f}:{ref_id}", j

    return True, "ok", round(best_j, 4)


def _extract_lc_asserts(test_code: str) -> list[str]:
    """Extract top-level `assert ...` lines inside `def check(candidate):` from LeetCodeDataset."""
    asserts: list[str] = []
    for ln in test_code.splitlines():
        stripped = ln.strip()
        if stripped.startswith("assert "):
            asserts.append(stripped)
    return asserts


def _is_clean_single_answer_problem(text: str) -> bool:
    """Filter out interactive, image-dependent, or 'any valid answer' problems where single-output diff is noisy."""
    low = text.lower()
    if "<img " in low or "interactive problem" in low or "flush the output" in low:
        return False
    for phrase in (
        "if there are multiple answers, print any",
        "if there are multiple solutions, print any",
        "if there are multiple valid",
        "return any of them",
        "print any valid",
        "output any valid",
    ):
        if phrase in low:
            return False
    return 120 <= len(text) <= 5500


def load_decontaminated_train_corpus(
    decontam_idx: dict[str, Any],
    max_lc_class: int = 800,
    max_taco_stdin: int = 800,
    max_taco_func: int = 400,
    taco_shards: int = 3,
    seed: int = 2026,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load, strip all reference solutions, and 4-layer decontaminate the public competitive train pool."""
    audit: dict[str, Any] = {
        "sources": {},
        "max_accepted_5gram_jaccard": 0.0,
        "zero_reference_solutions_read": True,
    }
    seen_corpus_hashes: set[str] = set()

    # ------------------------------------------------------------------
    # 1. LeetCodeDataset-train.jsonl (Medium & Hard `class Solution:`)
    # ------------------------------------------------------------------
    lc_path = hf_hub_download(
        "newfacade/LeetCodeDataset", "LeetCodeDataset-train.jsonl", repo_type="dataset", token=False
    )
    lc_items: list[dict[str, Any]] = []
    lc_stats = {"scanned": 0, "decontam_rejected": 0, "filter_rejected": 0, "accepted": 0, "reasons": {}}

    with open(lc_path, "r", encoding="utf-8") as f:
        for raw_ln in f:
            obj = json.loads(raw_ln)
            # IMMEDIATELY delete any reference solution / response fields
            obj.pop("completion", None)
            obj.pop("response", None)
            lc_stats["scanned"] += 1

            diff = str(obj.get("difficulty", ""))
            if diff not in ("Medium", "Hard"):
                lc_stats["filter_rejected"] += 1
                continue
            ep = str(obj.get("entry_point", "")).strip()
            if not ep.startswith("Solution()."):
                lc_stats["filter_rejected"] += 1
                continue
            fn_name = ep.split("Solution().", 1)[1].strip()
            desc = str(obj.get("problem_description", "")).strip()
            starter = str(obj.get("starter_code", "")).strip()
            if not _is_clean_single_answer_problem(desc) or "class Solution" not in starter:
                lc_stats["filter_rejected"] += 1
                continue

            asserts = _extract_lc_asserts(str(obj.get("test", "")))
            if len(asserts) < 10:
                lc_stats["filter_rejected"] += 1
                continue

            tid = str(obj.get("task_id", "")).strip()
            qid = str(obj.get("question_id", "")).strip()
            ok, reason, best_j = check_item_decontaminated(
                problem_text=f"{tid}\n{desc}",
                item_ids=[tid, qid],
                fn_name=fn_name,
                decontam_idx=decontam_idx,
            )
            if not ok:
                lc_stats["decontam_rejected"] += 1
                r_key = reason.split(":")[0]
                lc_stats["reasons"][r_key] = lc_stats["reasons"].get(r_key, 0) + 1
                continue

            h = _sha256_norm(desc)
            if h in seen_corpus_hashes:
                continue
            seen_corpus_hashes.add(h)
            audit["max_accepted_5gram_jaccard"] = max(audit["max_accepted_5gram_jaccard"], best_j)

            lc_items.append(
                {
                    "uid": f"lc_train_{qid}_{tid}",
                    "family": "lc_class",
                    "source": "LeetCodeDataset-train",
                    "difficulty": diff.lower(),
                    "question_content": desc,
                    "starter_code": starter,
                    "func_name": fn_name,
                    "preamble": str(obj.get("prompt", "")),
                    "visible_asserts": asserts[:4],
                    "hidden_asserts": asserts[4:64],
                }
            )
            lc_stats["accepted"] += 1

    # ------------------------------------------------------------------
    # 2. BAAI/TACO train shards (omitting `solutions` column on disk!)
    # ------------------------------------------------------------------
    taco_stdin: list[dict[str, Any]] = []
    taco_func: list[dict[str, Any]] = []
    taco_stats = {"scanned": 0, "decontam_rejected": 0, "filter_rejected": 0, "accepted_stdin": 0, "accepted_func": 0, "reasons": {}}

    for shard_idx in range(taco_shards):
        shard_name = f"ALL/train-{shard_idx:05d}-of-00009.parquet"
        p_taco = hf_hub_download("BAAI/TACO", shard_name, repo_type="dataset", token=False)
        tbl = pq.read_table(
            p_taco,
            columns=["question", "starter_code", "input_output", "difficulty", "source", "url"],
        )
        for i in range(tbl.num_rows):
            taco_stats["scanned"] += 1
            q_txt = (tbl["question"][i].as_py() or "").strip()
            sc = (tbl["starter_code"][i].as_py() or "").strip()
            io_raw = tbl["input_output"][i].as_py() or ""
            diff = (tbl["difficulty"][i].as_py() or "UNKNOWN").strip()
            src = (tbl["source"][i].as_py() or "taco").strip()
            url = (tbl["url"][i].as_py() or "").strip()

            if not _is_clean_single_answer_problem(q_txt):
                taco_stats["filter_rejected"] += 1
                continue
            try:
                io_obj = json.loads(io_raw) if io_raw else {}
            except Exception:
                taco_stats["filter_rejected"] += 1
                continue

            inputs = io_obj.get("inputs") or []
            outputs = io_obj.get("outputs") or []
            fn_name = io_obj.get("fn_name")
            if len(inputs) < 6 or len(inputs) != len(outputs):
                taco_stats["filter_rejected"] += 1
                continue

            # Extract URL slug IDs (e.g., abc392_g or problem numbers) for ID blocklist
            url_ids = re.findall(r"[a-z0-9_]{4,}", url.lower())[-3:] if url else []
            ok, reason, best_j = check_item_decontaminated(
                problem_text=q_txt,
                item_ids=url_ids,
                fn_name=fn_name,
                decontam_idx=decontam_idx,
            )
            if not ok:
                taco_stats["decontam_rejected"] += 1
                r_key = reason.split(":")[0]
                taco_stats["reasons"][r_key] = taco_stats["reasons"].get(r_key, 0) + 1
                continue

            h = _sha256_norm(q_txt)
            if h in seen_corpus_hashes:
                continue

            if fn_name and "class Solution" not in sc:
                # Validate inputs are clean JSON/Python argument lists and not huge
                tcs_func: list[dict[str, Any]] = []
                valid_f = True
                for inp, outp in zip(inputs[:32], outputs[:32]):
                    if len(str(inp)) > 4000 or len(str(outp)) > 4000:
                        valid_f = False
                        break
                    args = list(inp) if isinstance(inp, list) else [inp]
                    exp = outp[0] if (isinstance(outp, list) and len(outp) == 1 and "list" not in str(sc).lower() and not isinstance(outp[0], list)) else outp
                    tcs_func.append({"args": args, "raw_out": outp, "expected": exp})
                if not valid_f or len(tcs_func) < 6:
                    taco_stats["filter_rejected"] += 1
                    continue
                seen_corpus_hashes.add(h)
                audit["max_accepted_5gram_jaccard"] = max(audit["max_accepted_5gram_jaccard"], best_j)
                taco_func.append(
                    {
                        "uid": f"taco_func_s{shard_idx}_{i}",
                        "family": "taco_func",
                        "source": f"TACO/{src}",
                        "difficulty": diff.lower(),
                        "question_content": q_txt,
                        "starter_code": sc or f"def {fn_name}(*args):\n    ",
                        "func_name": str(fn_name).strip(),
                        "visible_tests": tcs_func[:4],
                        "hidden_tests": tcs_func[4:32],
                    }
                )
                taco_stats["accepted_func"] += 1
            elif not fn_name:
                # Competitive stdin/stdout: prefer MEDIUM / MEDIUM_HARD / HARD (skip trivial EASY unless needed)
                if diff in ("EASY", "VERY_HARD"):
                    taco_stats["filter_rejected"] += 1
                    continue
                tcs_stdin: list[dict[str, str]] = []
                valid_s = True
                for inp, outp in zip(inputs[:32], outputs[:32]):
                    s_in = "\n".join(str(x) for x in inp) if isinstance(inp, list) else str(inp)
                    s_out = "\n".join(str(x) for x in outp) if isinstance(outp, list) else str(outp)
                    if len(s_in) > 25000 or len(s_out) > 25000 or not s_out.strip():
                        valid_s = False
                        break
                    tcs_stdin.append({"input": s_in, "output": s_out})
                if not valid_s or len(tcs_stdin) < 6:
                    taco_stats["filter_rejected"] += 1
                    continue
                seen_corpus_hashes.add(h)
                audit["max_accepted_5gram_jaccard"] = max(audit["max_accepted_5gram_jaccard"], best_j)
                taco_stdin.append(
                    {
                        "uid": f"taco_stdin_s{shard_idx}_{i}",
                        "family": "taco_stdin",
                        "source": f"TACO/{src}",
                        "difficulty": diff.lower(),
                        "question_content": q_txt,
                        "starter_code": "",
                        "func_name": None,
                        "visible_tests": tcs_stdin[:4],
                        "hidden_tests": tcs_stdin[4:32],
                    }
                )
                taco_stats["accepted_stdin"] += 1

    rng = random.Random(seed)
    rng.shuffle(lc_items)
    rng.shuffle(taco_stdin)
    rng.shuffle(taco_func)

    pools = {
        "lc_class": lc_items[:max_lc_class],
        "taco_stdin": taco_stdin[:max_taco_stdin],
        "taco_func": taco_func[:max_taco_func],
    }
    audit["sources"]["LeetCodeDataset_train"] = lc_stats
    audit["sources"]["BAAI_TACO_train"] = taco_stats
    audit["selected_pool_sizes"] = {k: len(v) for k, v in pools.items()}
    return pools, audit


# ---------------------------------------------------------------------------
# Prompt formatting & anti-hardcoding AST guard
# ---------------------------------------------------------------------------

def format_train_problem_user_text(item: dict[str, Any]) -> str:
    """Render single-turn user prompt matching our exact test-time coding formats."""
    fam = item["family"]
    q = item["question_content"].strip()
    sc = item.get("starter_code", "").strip()
    if fam == "lc_class":
        return (
            f"Solve the following algorithmic coding problem in Python 3:\n\n{q}\n\n"
            f"Use the following starter code signature inside a single ```python``` code block:\n"
            f"```python\n{sc}\n```"
        )
    if fam == "taco_func":
        fn = item["func_name"]
        sig_note = (
            f"Use the following starter code signature:\n```python\n{sc}\n```"
            if sc
            else f"Implement the function `def {fn}(...):`."
        )
        return (
            f"Write a clean, self-contained Python 3 function to solve the following problem:\n\n{q}\n\n"
            f"{sig_note}\nProvide the complete implementation inside a single ```python``` code block."
        )
    return (
        f"Solve the following competitive programming problem in Python 3:\n\n{q}\n\n"
        f"Write a complete standalone Python 3 program that reads from standard input (`sys.stdin` / `input()`) "
        f"and prints the answer to standard output inside a single ```python``` code block."
    )


def has_suspicious_test_hardcoding(code: str, item: dict[str, Any]) -> bool:
    """Reject candidate repairs that hardcode visible test literals in giant if/elif chains."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    eq_const_checks = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.In)) and isinstance(comp, (ast.Constant, ast.List, ast.Tuple)):
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, str) and len(comp.value) >= 12:
                        eq_const_checks += 2
                    elif isinstance(comp, (ast.List, ast.Tuple)) and len(comp.elts) >= 4:
                        eq_const_checks += 2
    return eq_const_checks >= 5


# ---------------------------------------------------------------------------
# Isolated diagnostic sandbox grader (visible traceback + leak-free hidden tests)
# ---------------------------------------------------------------------------

_DIAGNOSTIC_HARNESS = r'''
import io, json, math, signal, sys, traceback

try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
except Exception:
    pass

def _timeout_handler(signum, frame):
    raise TimeoutError("Time Limit Exceeded")

signal.signal(signal.SIGALRM, _timeout_handler)

def _tok_eq(actual: str, expected: str) -> bool:
    a = actual.strip().split()
    b = expected.strip().split()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
            if math.isnan(fx) or math.isnan(fy):
                return False
            if abs(fx - fy) > 1e-6 * max(1.0, abs(fy)):
                return False
        except ValueError:
            return False
    return True

def _val_eq(a, b) -> bool:
    if type(a) is bool or type(b) is bool:
        return (type(a) is type(b)) and (a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_val_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_val_eq(a[k], b[k]) for k in b)
    return a == b

def _short_tb() -> str:
    lines = traceback.format_exc().strip().splitlines()
    keep = [ln for ln in lines if "<candidate>" in ln or not ln.strip().startswith("File ")]
    return "\n".join(keep[-5:])[:420]

def main():
    payload = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
    fam = payload["family"]
    code = payload["code"]
    pt_to = float(payload.get("per_test_timeout", 1.5))
    sys.setrecursionlimit(max(15000, sys.getrecursionlimit()))

    try:
        compiled_cand = compile(code, "<candidate>", "exec")
    except SyntaxError as se:
        print(json.dumps({
            "passed_all": False, "passed_count": 0, "total_count": 1,
            "stage": "syntax", "feedback": f"SyntaxError at line {se.lineno}: {se.msg}\n  {se.text or ''}".strip()
        }))
        return

    if fam == "lc_class":
        preamble = payload.get("preamble", "")
        # Make sortedcontainers optional if absent on worker
        preamble = preamble.replace(
            "from sortedcontainers import SortedList",
            "try:\n    from sortedcontainers import SortedList\nexcept ImportError:\n    pass"
        )
        ns = {}
        try:
            exec(compile(preamble, "<preamble>", "exec"), ns)
            exec(compiled_cand, ns)
            if "Solution" not in ns:
                print(json.dumps({
                    "passed_all": False, "passed_count": 0, "total_count": 1,
                    "stage": "entrypoint", "feedback": "Missing `class Solution:` definition in your code block."
                }))
                return
            fn_name = payload["func_name"]
        except Exception:
            print(json.dumps({
                "passed_all": False, "passed_count": 0, "total_count": 1,
                "stage": "import_exec", "feedback": f"Runtime error while defining Solution:\n{_short_tb()}"
            }))
            return

        vis = payload["visible_asserts"]
        hid = payload["hidden_asserts"]
        total = len(vis) + len(hid)
        passed = 0

        for idx, (is_vis, stmt) in enumerate([(True, s) for s in vis] + [(False, s) for s in hid], 1):
            ns["candidate"] = getattr(ns["Solution"](), fn_name)
            signal.setitimer(signal.ITIMER_REAL, pt_to)
            try:
                exec(compile(stmt, "<test>", "exec"), ns)
                passed += 1
            except TimeoutError:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                fb = (
                    f"Time Limit Exceeded (> {pt_to:.1f}s) on sample test #{idx}:\n  {stmt[:260]}"
                    if is_vis else
                    f"Passed all {len(vis)} sample tests, but hit Time Limit Exceeded (> {pt_to:.1f}s) on hidden large test #{idx}. "
                    f"Optimize your algorithm's asymptotic time complexity (replace brute force / nested scans with DP, monotonic stack/queue, binary search, heap, or hash map)."
                )
                print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "tle", "feedback": fb}))
                return
            except AssertionError:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                if is_vis:
                    # Try evaluating LHS of `assert candidate(...) == ...` to show actual return value!
                    actual_note = ""
                    m_lhs = re.match(r"^assert\s+(candidate\(.*?\))\s*==", stmt)
                    if m_lhs:
                        try:
                            ns["candidate"] = getattr(ns["Solution"](), fn_name)
                            signal.setitimer(signal.ITIMER_REAL, pt_to)
                            got_v = eval(m_lhs.group(1), ns)
                            actual_note = f"\n  Your code returned: {repr(got_v)[:160]}"
                        except Exception:
                            pass
                        finally:
                            signal.setitimer(signal.ITIMER_REAL, 0.0)
                    fb = f"AssertionError on sample test #{idx}:\n  {stmt[:280]}{actual_note}"
                else:
                    fb = (
                        f"Passed all {len(vis)} sample tests ({passed}/{total} total passed), but failed hidden edge-case test #{idx} (Wrong Answer). "
                        f"Audit boundary cases, duplicate values, negative/zero inputs, greedy counterexamples, modulo arithmetic, and off-by-one indices."
                    )
                print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "wa", "feedback": fb}))
                return
            except Exception as exc:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                tb = _short_tb()
                fb = (
                    f"Runtime exception on sample test #{idx} (`{stmt[:180]}`):\n{tb}"
                    if is_vis else
                    f"Passed all {len(vis)} sample tests, but crashed on hidden test #{idx} with `{type(exc).__name__}`:\n{tb}"
                )
                print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "re", "feedback": fb}))
                return
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)

        print(json.dumps({"passed_all": True, "passed_count": passed, "total_count": total, "stage": "ok", "feedback": "PASS"}))
        return

    if fam == "taco_func":
        preamble = "from typing import *\nfrom collections import *\nimport math, itertools, functools, heapq, bisect, re\n"
        ns = {}
        try:
            exec(compile(preamble, "<preamble>", "exec"), ns)
            exec(compiled_cand, ns)
        except Exception:
            print(json.dumps({"passed_all": False, "passed_count": 0, "total_count": 1, "stage": "import_exec", "feedback": _short_tb()}))
            return
        fn_name = payload["func_name"]
        if fn_name not in ns:
            print(json.dumps({
                "passed_all": False, "passed_count": 0, "total_count": 1,
                "stage": "entrypoint", "feedback": f"Function `{fn_name}` was not defined in your code block."
            }))
            return
        vis = payload["visible_tests"]
        hid = payload["hidden_tests"]
        total = len(vis) + len(hid)
        passed = 0
        for idx, (is_vis, tc) in enumerate([(True, t) for t in vis] + [(False, t) for t in hid], 1):
            signal.setitimer(signal.ITIMER_REAL, pt_to)
            try:
                got = ns[fn_name](*tc["args"])
                ok = _val_eq(got, tc["expected"]) or _val_eq([got], tc["raw_out"])
            except TimeoutError:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                fb = (
                    f"Time Limit Exceeded (> {pt_to:.1f}s) on `{fn_name}(*{repr(tc['args'])[:160]})`."
                    if is_vis else
                    f"Passed all {len(vis)} sample tests, but hit Time Limit Exceeded (> {pt_to:.1f}s) on hidden large test #{idx}."
                )
                print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "tle", "feedback": fb}))
                return
            except Exception as exc:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                tb = _short_tb()
                fb = (
                    f"Runtime exception on `{fn_name}(*{repr(tc['args'])[:160]})`:\n{tb}"
                    if is_vis else
                    f"Passed all {len(vis)} sample tests, but raised `{type(exc).__name__}` on hidden test #{idx}:\n{tb}"
                )
                print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "re", "feedback": fb}))
                return
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            if not ok:
                fb = (
                    f"Wrong Answer on sample test #{idx}: `{fn_name}(*{repr(tc['args'])[:160]})` returned `{repr(got)[:140]}`, expected `{repr(tc['expected'])[:140]}`."
                    if is_vis else
                    f"Passed all {len(vis)} sample tests ({passed}/{total} total), but failed hidden edge-case test #{idx} (Wrong Answer)."
                )
                print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "wa", "feedback": fb}))
                return
            passed += 1
        print(json.dumps({"passed_all": True, "passed_count": passed, "total_count": total, "stage": "ok", "feedback": "PASS"}))
        return

    # fam == "taco_stdin"
    vis = payload["visible_tests"]
    hid = payload["hidden_tests"]
    total = len(vis) + len(hid)
    passed = 0
    real_in, real_out = sys.stdin, sys.stdout
    for idx, (is_vis, tc) in enumerate([(True, t) for t in vis] + [(False, t) for t in hid], 1):
        raw_b = (tc["input"] if tc["input"].endswith("\n") else tc["input"] + "\n").encode("utf-8")
        fake_in = io.TextIOWrapper(io.BytesIO(raw_b), encoding="utf-8")
        out_buf = io.BytesIO()
        fake_out = io.TextIOWrapper(out_buf, encoding="utf-8", write_through=True)
        ns = {"__name__": "__main__"}
        signal.setitimer(signal.ITIMER_REAL, pt_to)
        try:
            sys.stdin = fake_in
            sys.stdout = fake_out
            try:
                exec(compiled_cand, ns)
            except SystemExit as se:
                if se.code not in (None, 0):
                    raise RuntimeError(f"SystemExit({se.code})")
            fake_out.flush()
        except TimeoutError:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            sys.stdin, sys.stdout = real_in, real_out
            fb = (
                f"Time Limit Exceeded (> {pt_to:.1f}s) on sample test #{idx} (input: {repr(tc['input'][:160])})."
                if is_vis else
                f"Passed all {len(vis)} sample tests, but hit Time Limit Exceeded (> {pt_to:.1f}s) on hidden large test #{idx}. Replace slow nested scans with an asymptotically faster algorithm."
            )
            print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "tle", "feedback": fb}))
            return
        except Exception as exc:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            sys.stdin, sys.stdout = real_in, real_out
            tb = _short_tb()
            fb = (
                f"Runtime exception on sample test #{idx} (input: {repr(tc['input'][:140])}):\n{tb}"
                if is_vis else
                f"Passed all {len(vis)} sample tests, but raised `{type(exc).__name__}` on hidden test #{idx}:\n{tb}"
            )
            print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "re", "feedback": fb}))
            return
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            sys.stdin, sys.stdout = real_in, real_out

        got_s = out_buf.getvalue().decode("utf-8", errors="replace")
        if not _tok_eq(got_s, tc["output"]):
            fb = (
                f"Wrong Answer on sample test #{idx}:\n  Input: {repr(tc['input'][:160])}\n  Expected output: {repr(tc['output'][:140])}\n  Your output: {repr(got_s[:140])}"
                if is_vis else
                f"Passed all {len(vis)} sample tests ({passed}/{total} total), but failed hidden edge-case test #{idx} (Wrong Answer). Re-check algorithmic invariants, boundary cases, overflow/modulo, and off-by-one logic."
            )
            print(json.dumps({"passed_all": False, "passed_count": passed, "total_count": total, "stage": "wa", "feedback": fb}))
            return
        passed += 1

    print(json.dumps({"passed_all": True, "passed_count": passed, "total_count": total, "stage": "ok", "feedback": "PASS"}))

if __name__ == "__main__":
    import re
    try:
        main()
    except Exception as exc:
        print(json.dumps({"passed_all": False, "passed_count": 0, "total_count": 1, "stage": "harness_exc", "feedback": f"{type(exc).__name__}: {exc}"}))
'''


def grade_train_item_with_feedback(
    item: dict[str, Any],
    raw_or_clean_response: str,
    per_test_timeout: float = 1.2,
) -> dict[str, Any]:
    """Execute candidate code in an isolated 3GB-capped subprocess and return rich diagnostic feedback."""
    code = benchmarks.extract_code_block(raw_or_clean_response)
    if not code or len(code.strip()) < 10:
        return {
            "passed_all": False,
            "passed_count": 0,
            "total_count": 1,
            "stage": "no_code",
            "feedback": "No ```python``` code block was found because generation truncated or omitted code. Emit a concise derivation and complete ```python``` solution.",
        }

    if has_suspicious_test_hardcoding(code, item):
        return {
            "passed_all": False,
            "passed_count": 0,
            "total_count": 1,
            "stage": "hardcoded_rejected",
            "feedback": "Rejected suspicious test-case hardcoding. Implement the general algorithm.",
        }

    n_tests = (
        len(item.get("visible_asserts", [])) + len(item.get("hidden_asserts", []))
        if item["family"] == "lc_class"
        else len(item.get("visible_tests", [])) + len(item.get("hidden_tests", []))
    )
    payload = {**item, "code": code, "per_test_timeout": per_test_timeout}
    total_to = min(35.0, max(8.0, n_tests * 0.4))

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True, encoding="utf-8") as tf:
        json.dump(payload, tf)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _DIAGNOSTIC_HARNESS, tf.name],
                capture_output=True,
                text=True,
                timeout=total_to,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed_all": False,
                "passed_count": 0,
                "total_count": max(1, n_tests),
                "stage": "tle",
                "feedback": "Time Limit Exceeded across the test suite. Replace slow loops/recursion with an optimal algorithm.",
            }
        except Exception as exc:
            return {
                "passed_all": False,
                "passed_count": 0,
                "total_count": max(1, n_tests),
                "stage": "proc_err",
                "feedback": f"Execution error: {exc}",
            }

    last_line = (proc.stdout.strip().splitlines() or [""])[-1].strip()
    try:
        res = json.loads(last_line)
        if isinstance(res, dict) and "passed_all" in res:
            return res
    except Exception:
        pass
    return {
        "passed_all": False,
        "passed_count": 0,
        "total_count": max(1, n_tests),
        "stage": "crash",
        "feedback": (proc.stderr.strip()[-320:] or "Process exited abnormally (possible MemoryError or segfault)."),
    }
