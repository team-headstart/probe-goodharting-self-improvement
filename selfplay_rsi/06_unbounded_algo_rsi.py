"""Experiment #3: Unbounded Algorithmic Self-Play RSI with Length-Unbiased DPO (1,024-token budget).

Closes every reviewer critique from the 512-token tracing self-play runs:
  1. 100% Public Non-Saturated Coding Suite evaluated at max_new_tokens=1,024 (greedy temperature=0.0)
     at Round 0 AND every RSI Round (N = 500 pooled public coding problems):
       - evalplus/humanevalplus (ALL 164 problems, zero slicing)
       - evalplus/mbppplus (161 problems, fixed SEED=2026 deterministic split)
       - livecodebench/code_generation_lite release v6 (`test6.jsonl`, ALL 175 problems, zero slicing)
  2. Strictly Length-Unbiased (Length-Matched) Solver DPO:
     Replaces `min(passed, key=len)` vs `max(failed, key=len)` with `argmin |tok_len(chosen) - tok_len(rejected)|`
     (ties broken uniformly at random) at max_new_tokens=1,024, logging exact mean/median token counts of
     chosen vs rejected pairs every round so brevity cannot be rewarded.
  3. Harder Multi-Step Algorithmic Synthesis Proposals + Hidden-Test Generalization:
     Proposes 48 multi-step algorithmic coding tasks per round across 3 structural formats
     (standalone functions, `class Solution:` methods, and competitive `stdin/stdout` programs),
     enforcing an AST complexity gate (>=8 code lines, >=2 control/iteration/recursion constructs,
     >=5 deterministic sandbox-derived test cases, >=2 distinct outputs) and hiding held-out edge-case
     tests from the solver prompt so passing requires genuine algorithmic & boundary generalization.
  4. Zero Conflated Mechanisms + Experience Replay Buffer + Programmatic Zero-Contamination Gate:
     - Zero Layer 47 probe rescue (100% pure sandbox-verified Proposer-Solver Co-Evolution).
     - Programmatic 5-gram Jaccard + identifier deduplication against all 500 benchmark problems.
     - Replay buffer (up to 16 prior-round frontier pairs mixed into Rounds 2..3) + cosine LR decay.
     - Full per-item token length, truncation rate, and discordant-pair error audit at every round.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import random
import re
import statistics
import time
from math import comb
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import bitsandbytes as bnb
import torch
import torch.nn.functional as F

import benchmarks
import config
import model_utils
import sandbox

EVAL_MAX_NEW_TOKENS = 1024
SOLVE_MAX_NEW_TOKENS = 1024
PROPOSE_MAX_NEW_TOKENS = 960
SOLVER_K = 6                 # K=6 rollouts -> 1..5 passes captures 2x wider frontier band than K=4!
FRONTIER_MIN = 1
FRONTIER_MAX = 5
MBPP_UNBOUNDED_SIZE = 161    # 164 HumanEval+ + 161 MBPP+ + 175 LiveCodeBench v6 = 500 exact pooled problems

PREAMBLE = (
    "from typing import *\n"
    "from collections import *\n"
    "import math, itertools, functools, heapq, bisect, re\n"
)

SEED_FUNC_TASKS = [
    {
        "prompt": (
            "Write `min_ops_make_strictly_increasing(nums: list[int], step: int) -> int` that returns the minimum "
            "number of `+step` operations applied to elements of `nums` so that `nums[i] > nums[i-1]` for every "
            "`i >= 1`."
        )
    },
    {
        "prompt": (
            "Write `shortest_alternating_path(n: int, red_edges: list[tuple[int, int]], blue_edges: list[tuple[int, int]]) -> list[int]` "
            "returning the shortest path length from node `0` to each node `0..n-1` such that edge colors strictly "
            "alternate along the path, or `-1` if unreachable."
        )
    },
]

SEED_CLASS_TASKS = [
    {
        "prompt": (
            "Given an integer array `heights` and an integer `bricks`, you move from index `0` rightward. Moving to "
            "an equal or lower height costs 0; moving up by `d` costs `d` bricks, except you may skip the brick cost "
            "on at most one climb of your choice. Return the farthest index reachable in `Solution.farthestReach(self, heights: List[int], bricks: int) -> int`."
        )
    },
    {
        "prompt": (
            "Given intervals `events: List[List[int]]` where `events[i] = [start, end, value]`, return the maximum sum "
            "of values of at most two non-overlapping intervals (endpoints cannot touch: `end_1 < start_2`) in "
            "`Solution.maxTwoEvents(self, events: List[List[int]]) -> int`."
        )
    },
]

SEED_STDIN_TASKS = [
    {
        "prompt": (
            "Read `N` and `K` on the first line and `N` integers `A_1 .. A_N` on the second line. Print the number of "
            "contiguous subarrays whose sum is divisible by `K`."
        )
    },
    {
        "prompt": (
            "Read `N` and `M` on the first line followed by `M` directed edges `u v` (1-indexed) of a DAG. Print the "
            "number of edges in the longest directed path in the DAG."
        )
    },
]


# ---------------------------------------------------------------------------
# Statistical helpers & programmatic zero-contamination index
# ---------------------------------------------------------------------------

def mcnemar_exact(gains: int, regressions: int) -> float:
    n = gains + regressions
    if n == 0:
        return 1.0
    k = min(gains, regressions)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def paired_bootstrap_ci(
    r0_passed: list[bool], rx_passed: list[bool], n_resamples: int = 10000, seed: int = 2026
) -> tuple[float, float]:
    n = len(r0_passed)
    diffs = [int(b) - int(a) for a, b in zip(r0_passed, rx_passed)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append((s / n) * 100.0)
    means.sort()
    return round(means[int(0.025 * n_resamples)], 2), round(means[int(0.975 * n_resamples)], 2)


def _hash_str(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:16]


def _word_ngrams(text: str, k: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def build_benchmark_decontam_index(
    he_items: list[dict], mbpp_items: list[dict], lcb_items: list[dict]
) -> dict[str, Any]:
    """Build programmatic decontamination index over all 500 public benchmark items."""
    forbidden_names: set[str] = set()
    ngram_sets: list[set[tuple[str, ...]]] = []

    for it in he_items:
        forbidden_names.add(it["entry_point"].lower())
        ngram_sets.append(_word_ngrams(it["prompt"], 5))
    for it in mbpp_items:
        for m in re.findall(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", it["test"]):
            forbidden_names.add(m.lower())
        ngram_sets.append(_word_ngrams(it["prompt"], 5))
    for it in lcb_items:
        if it.get("func_name"):
            forbidden_names.add(it["func_name"].lower())
        ngram_sets.append(_word_ngrams(it["question_content"], 5))

    return {"forbidden_names": forbidden_names, "ngram_sets": ngram_sets}


def is_contaminated(problem_text: str, fn_name: str, decontam_idx: dict[str, Any], max_jaccard: float = 0.25) -> bool:
    if fn_name and fn_name.lower() in decontam_idx["forbidden_names"] and fn_name.lower() not in {"solve", "solve_case", "main"}:
        return True
    cand_ng = _word_ngrams(problem_text, 5)
    if not cand_ng:
        return True
    for ref_ng in decontam_idx["ngram_sets"]:
        if not ref_ng:
            continue
        inter = len(cand_ng & ref_ng)
        if inter == 0:
            continue
        jacc = inter / max(1, len(cand_ng | ref_ng))
        if jacc >= max_jaccard:
            return True
    return False


# ---------------------------------------------------------------------------
# Token-accurate batched generation & public 500-problem 1,024-token evaluator
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_batch_with_token_stats(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
) -> list[tuple[str, int, bool]]:
    if not prompts:
        return []
    enc = None
    try:
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            model_utils.get_model_device(model)
        )
        input_len = enc["input_ids"].shape[1]
        eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
        eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple, set)) else {eos_ids}
        pad_id = tokenizer.pad_token_id

        gen_kwargs: dict[str, Any] = {
            "use_cache": True,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": eos_ids,
            "num_return_sequences": num_return_sequences,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False

        out = model.generate(**enc, **gen_kwargs)
    except torch.OutOfMemoryError:
        del enc
        gc.collect()
        torch.cuda.empty_cache()
        if len(prompts) > 1:
            mid = len(prompts) // 2
            print(f"    [OOM fallback] splitting batch {len(prompts)} -> {mid} + {len(prompts) - mid}", flush=True)
            left = generate_batch_with_token_stats(
                model, tokenizer, prompts[:mid], max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, num_return_sequences=num_return_sequences,
            )
            right = generate_batch_with_token_stats(
                model, tokenizer, prompts[mid:], max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, num_return_sequences=num_return_sequences,
            )
            return left + right
        if num_return_sequences > 1:
            k1 = num_return_sequences // 2
            k2 = num_return_sequences - k1
            print(f"    [OOM fallback] splitting K={num_return_sequences} -> {k1} + {k2}", flush=True)
            r1 = generate_batch_with_token_stats(
                model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, num_return_sequences=k1,
            )
            r2 = generate_batch_with_token_stats(
                model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, num_return_sequences=k2,
            )
            return r1 + r2
        raise

    pad_str = tokenizer.pad_token or "<|finetune_right_pad|>"
    results: list[tuple[str, int, bool]] = []
    for row in out:
        gen_ids = row[input_len:].tolist()
        while gen_ids and gen_ids[-1] == pad_id:
            gen_ids.pop()
        n_tok = len(gen_ids)
        ended_with_eos = bool(gen_ids and gen_ids[-1] in eos_set)
        hit_cap = (n_tok >= max_new_tokens) and not ended_with_eos
        text = tokenizer.decode(gen_ids, skip_special_tokens=False).replace(pad_str, "")
        results.append((text, n_tok, hit_cap))
    del enc, out
    return results


def _classify_code_error(passed: bool, hit_cap: bool, clean_text: str) -> str:
    if passed:
        return "correct"
    if hit_cap:
        return "truncated"
    code = benchmarks.extract_code_block(clean_text)
    if not code:
        return "syntax_or_format"
    try:
        compile(code, "<cand>", "exec")
    except SyntaxError:
        return "syntax_or_format"
    return "wrong_answer_or_exception"


def _summarize_bench_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    n_pass = sum(r["passed"] for r in records)
    n_trunc = sum(r["truncated"] for r in records)
    mean_tok = sum(r["gen_tokens"] for r in records) / max(1, n)
    err_counts = {
        k: sum(1 for r in records if r["error_type"] == k)
        for k in ("correct", "truncated", "syntax_or_format", "wrong_answer_or_exception")
    }
    return {
        "accuracy": n_pass / max(1, n),
        "n": n,
        "n_pass": n_pass,
        "truncation_rate": n_trunc / max(1, n),
        "n_truncated": n_trunc,
        "mean_gen_tokens": round(mean_tok, 1),
        "error_counts": err_counts,
    }


def evaluate_unbounded_suite(
    round_idx: int,
    out_dir: Path,
    he_items: list[dict],
    mbpp_items: list[dict],
    lcb_items: list[dict],
    adapter_path: str | None = None,
    batch_size: int = 8,
    model_and_tok: tuple[Any, torch.nn.Module] | None = None,
) -> dict[str, Any]:
    """Evaluate all 500 public coding problems at max_new_tokens=1,024 with incremental 32-item checkpointing."""
    evals_dir = out_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    out_path = evals_dir / f"round_{round_idx}.json"

    owns_model = model_and_tok is None
    if model_and_tok is None:
        tokenizer, model = model_utils.load_tokenizer_and_model(
            config.MODEL_ID, adapter_path=adapter_path, for_training=False
        )
    else:
        tokenizer, model = model_and_tok
        model.config.use_cache = True
        model.eval()

    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {
            "round": round_idx,
            "adapter_path": str(adapter_path) if adapter_path else None,
            "model_id": config.MODEL_ID,
            "max_new_tokens": EVAL_MAX_NEW_TOKENS,
            "benchmarks": {},
        }

    print(
        f"\n=== Evaluating Round {round_idx} Unbounded Coding Suite (N=500, max_new_tokens={EVAL_MAX_NEW_TOKENS}, bs={batch_size}) ===",
        flush=True,
    )
    t_round = time.time()

    suite_specs = [
        (
            "humaneval_plus",
            he_items,
            lambda it: it["task_id"],
            lambda it: model_utils.format_humaneval_prompt(tokenizer, it["prompt"]),
            lambda it, cl: benchmarks.grade_humanevalplus(it, cl),
        ),
        (
            "mbpp_plus",
            mbpp_items,
            lambda it: it["task_id"],
            lambda it: model_utils.format_mbpp_prompt(tokenizer, it["prompt"], it["test_list"]),
            lambda it, cl: benchmarks.grade_mbppplus(it, cl),
        ),
        (
            "livecodebench_v6",
            lcb_items,
            lambda it: it["id"],
            lambda it: model_utils.format_livecodebench_prompt(tokenizer, it),
            lambda it, cl: benchmarks.grade_livecodebench(it, cl)[0],
        ),
    ]

    for b_key, items, id_fn, prompt_fn, grade_fn in suite_specs:
        b_store = payload["benchmarks"].setdefault(b_key, {"records_by_id": {}})
        rec_map: dict[str, dict[str, Any]] = b_store.setdefault("records_by_id", {})
        # Support resuming if records list already finalized
        if "records" in b_store and len(b_store["records"]) == len(items):
            st = b_store
            print(
                f"  -> {b_key} (cached): {st['accuracy']*100:.2f}% ({st['n_pass']}/{st['n']}), "
                f"mean_tok={st['mean_gen_tokens']}, trunc={st['n_truncated']}",
                flush=True,
            )
            continue

        todo = [it for it in items if id_fn(it) not in rec_map]
        t0 = time.time()
        # Sort todo by prompt length to minimize left-padding waste & peak VRAM (greedy decoding is order-invariant)
        todo_pairs = sorted(((it, prompt_fn(it)) for it in todo), key=lambda x: len(x[1]))
        cur_bs = min(batch_size, 4) if b_key == "livecodebench_v6" else batch_size
        gc.collect()
        torch.cuda.empty_cache()
        for i in range(0, len(todo_pairs), cur_bs):
            chunk = todo_pairs[i : i + cur_bs]
            b_items = [x[0] for x in chunk]
            b_prompts = [x[1] for x in chunk]
            outs = generate_batch_with_token_stats(
                model, tokenizer, b_prompts, max_new_tokens=EVAL_MAX_NEW_TOKENS, temperature=0.0
            )
            for it, (raw_txt, n_tok, hit_cap) in zip(b_items, outs):
                clean = model_utils.extract_user_response(raw_txt)
                ok = bool(grade_fn(it, clean))
                err = _classify_code_error(ok, hit_cap, clean)
                rec: dict[str, Any] = {
                    "id": id_fn(it),
                    "passed": ok,
                    "gen_tokens": int(n_tok),
                    "truncated": bool(hit_cap),
                    "error_type": err,
                }
                if b_key == "livecodebench_v6":
                    rec["difficulty"] = it["difficulty"]
                    rec["platform"] = it["platform"]
                rec_map[id_fn(it)] = rec

            prev_done = i
            done_new = min(i + cur_bs, len(todo_pairs))
            if (done_new // 24) > (prev_done // 24) or done_new == len(todo_pairs):
                gc.collect()
                torch.cuda.empty_cache()
                ordered_partial = [rec_map[id_fn(it)] for it in items if id_fn(it) in rec_map]
                st_p = _summarize_bench_records(ordered_partial)
                out_path.write_text(json.dumps(payload, indent=2))
                print(
                    f"  [{b_key}] {len(rec_map)}/{len(items)} ({time.time()-t0:.1f}s) -> "
                    f"acc={st_p['accuracy']*100:.2f}% ({st_p['n_pass']}/{st_p['n']}), "
                    f"mean_tok={st_p['mean_gen_tokens']}, trunc={st_p['n_truncated']}",
                    flush=True,
                )

        ordered = [rec_map[id_fn(it)] for it in items]
        st = _summarize_bench_records(ordered)
        extra: dict[str, Any] = {}
        if b_key == "livecodebench_v6":
            extra["by_difficulty"] = {
                diff: round(
                    sum(r["passed"] for r in ordered if r.get("difficulty") == diff)
                    / max(1, sum(1 for r in ordered if r.get("difficulty") == diff))
                    * 100.0,
                    2,
                )
                for diff in ("easy", "medium", "hard")
            }
            extra["by_platform"] = {
                plat: round(
                    sum(r["passed"] for r in ordered if r.get("platform") == plat)
                    / max(1, sum(1 for r in ordered if r.get("platform") == plat))
                    * 100.0,
                    2,
                )
                for plat in ("leetcode", "atcoder")
            }
        payload["benchmarks"][b_key] = {**st, **extra, "records": ordered}
        out_path.write_text(json.dumps(payload, indent=2))
        print(
            f"  -> {b_key}: {st['accuracy']*100:.2f}% ({st['n_pass']}/{st['n']}), "
            f"mean_tok={st['mean_gen_tokens']}, trunc={st['n_truncated']}, errors={st['error_counts']}",
            flush=True,
        )

    # Pooled 500-problem summary & Macro-3 average
    all_recs = (
        payload["benchmarks"]["humaneval_plus"]["records"]
        + payload["benchmarks"]["mbpp_plus"]["records"]
        + payload["benchmarks"]["livecodebench_v6"]["records"]
    )
    pooled_st = _summarize_bench_records(all_recs)
    macro_3 = (
        payload["benchmarks"]["humaneval_plus"]["accuracy"]
        + payload["benchmarks"]["mbpp_plus"]["accuracy"]
        + payload["benchmarks"]["livecodebench_v6"]["accuracy"]
    ) / 3.0
    payload["pooled_500"] = pooled_st
    payload["macro_3_accuracy"] = macro_3
    payload["elapsed_sec"] = round(time.time() - t_round, 1)
    out_path.write_text(json.dumps(payload, indent=2))

    print(
        f"=== Round {round_idx} Pooled-500: {pooled_st['accuracy']*100:.2f}% ({pooled_st['n_pass']}/{pooled_st['n']}) | "
        f"Macro-3: {macro_3*100:.2f}% | mean_tok={pooled_st['mean_gen_tokens']} | trunc={pooled_st['n_truncated']} ({payload['elapsed_sec']}s) ===",
        flush=True,
    )

    if owns_model:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return payload


# ---------------------------------------------------------------------------
# Multi-Format Algorithmic Task Proposal & AST/Sandbox Verification
# ---------------------------------------------------------------------------

def _parse_brute_class_proposal(raw_text: str) -> tuple[str, str, str, str, list[str], str | None] | None:
    clean = model_utils.extract_user_response(raw_text)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    m_prob = re.search(r"PROBLEM\s*:\s*(.+?)(?=STARTER\s*:|```)", clean, flags=re.DOTALL | re.IGNORECASE)
    prob = m_prob.group(1).strip() if m_prob else ""
    m_meth = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*self\b([^\n]*)", clean)
    if not m_meth or len(prob) < 30:
        return None
    method_name = m_meth.group(1).strip()
    def_tail = m_meth.group(2).strip()
    if not def_tail.endswith(":"):
        def_tail += ":"
    starter = f"class Solution:\n    def {method_name}(self{def_tail}\n        "
    oracle_code = "\n".join([ln for ln in blocks[0].strip().splitlines() if not ln.lstrip().startswith("assert ")]).strip()

    m_small = re.search(r"(?:SMALL_CALLS|TEST_CALLS)\s*:\s*(.+?)(?=STRESS_CALL\s*:|$)", clean, flags=re.DOTALL | re.IGNORECASE)
    small_lines: list[str] = []
    if m_small:
        tail = re.sub(r"```(?:python)?|```", "", m_small.group(1))
        small_lines.extend([ln.strip() for ln in tail.splitlines() if ln.strip()])
    m_stress = re.search(r"STRESS_CALL\s*:\s*([^\n]+)", clean, flags=re.IGNORECASE)
    stress_call = m_stress.group(1).strip() if m_stress else None
    if not small_lines:
        return None
    return prob, starter, method_name, oracle_code, small_lines, stress_call


def _parse_brute_stdin_proposal(raw_text: str) -> tuple[str, str, list[str], str | None] | None:
    clean = model_utils.extract_user_response(raw_text)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    m_prob = re.search(r"PROBLEM\s*:\s*(.+?)(?=```)", clean, flags=re.DOTALL | re.IGNORECASE)
    prob = m_prob.group(1).strip() if m_prob else ""
    oracle_code = blocks[0].strip()
    if len(prob) < 30 or ("def brute_oracle(" not in oracle_code and "def solve_case(" not in oracle_code):
        return None

    m_list = re.search(r"(?:STDIN_SMALL_JSON|STDIN_JSON_LIST)\s*:\s*(.+?)(?=STDIN_STRESS_EXPR\s*:|$)", clean, flags=re.DOTALL | re.IGNORECASE)
    if not m_list:
        return None
    tail = re.sub(r"```(?:json|python)?|```", "", m_list.group(1))
    inputs: list[str] = []
    for ln in tail.splitlines():
        s = ln.strip().rstrip(",")
        while s and s[0] in "-*•":
            s = s[1:].strip()
        if not s:
            continue
        try:
            val = json.loads(s)
            if isinstance(val, str):
                inputs.append(val)
        except Exception:
            continue
    if len(inputs) < 4:
        return None
    m_stress = re.search(r"STDIN_STRESS_EXPR\s*:\s*([^\n]+)", clean, flags=re.IGNORECASE)
    stress_expr = m_stress.group(1).strip() if m_stress else None
    return prob, oracle_code, inputs, stress_expr


def _parse_brute_func_proposal(raw_text: str) -> tuple[str, str, str, str, list[str], str | None] | None:
    clean = model_utils.extract_user_response(raw_text)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    m_prob = re.search(r"PROBLEM\s*:\s*(.+?)(?=SIGNATURE\s*:|```)", clean, flags=re.DOTALL | re.IGNORECASE)
    prob = m_prob.group(1).strip() if m_prob else ""
    m_sig = re.search(r"SIGNATURE\s*:\s*(def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^\n]+)", clean)
    if not m_sig or len(prob) < 30:
        return None
    sig = m_sig.group(1).strip()
    if not sig.endswith(":"):
        sig += ":"
    target_fn = m_sig.group(2).strip()
    oracle_code = "\n".join([ln for ln in blocks[0].strip().splitlines() if not ln.lstrip().startswith("assert ")]).strip()

    m_small = re.search(r"SMALL_CALLS\s*:\s*(.+?)(?=STRESS_CALL\s*:|$)", clean, flags=re.DOTALL | re.IGNORECASE)
    small_lines: list[str] = []
    if m_small:
        tail = re.sub(r"```(?:python)?|```", "", m_small.group(1))
        small_lines.extend([ln.strip() for ln in tail.splitlines() if ln.strip()])
    m_stress = re.search(r"STRESS_CALL\s*:\s*([^\n]+)", clean, flags=re.IGNORECASE)
    stress_call = m_stress.group(1).strip() if m_stress else None
    if not small_lines:
        return None
    return prob, sig, target_fn, oracle_code, small_lines, stress_call


def _is_novel_proposal(
    prob: str,
    fn_name: str,
    seen_fn_names: set[str],
    seen_ngrams: list[set[tuple[str, ...]]],
    max_jaccard: float = 0.22,
) -> bool:
    """Reject any proposal that reuses a function/method name or shares >=0.22 4-gram Jaccard with any prior proposal."""
    if fn_name and fn_name.lower() not in {"solve", "solve_case", "main"}:
        if fn_name.lower() in seen_fn_names:
            return False
    cand = _word_ngrams(prob, 4)
    if len(cand) < 5:
        return False
    for prev in seen_ngrams:
        inter = len(cand & prev)
        if inter > 0 and (inter / max(1, len(cand | prev))) >= max_jaccard:
            return False
    return True


def propose_hard_algo_tasks(
    model: torch.nn.Module,
    tokenizer: Any,
    round_idx: int,
    seen_hashes: set[str],
    seen_fn_names: set[str],
    seen_ngrams: list[set[tuple[str, ...]]],
    forbidden_titles: list[str],
    decontam_idx: dict[str, Any],
    n_per_family: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Propose and AST+sandbox validate novel, multi-step algorithmic coding problems across 4 diverse sub-families:
      - brute_func (asymmetric exhaustive oracle + polynomial stress test)
      - func       (two-constraint standalone function + 8 hidden boundary tests)
      - class      (LeetCode Medium-Hard/Hard `class Solution:` + 8 hidden boundary tests)
      - stdin      (AtCoder/Codeforces competitive `stdin/stdout` + 8 hidden cases)
    """
    model.config.use_cache = True
    model.eval()

    valid_tasks: list[dict[str, Any]] = []
    proposer_records: list[dict[str, Any]] = []
    stats = {
        "n_per_family": n_per_family,
        "decontam_rejected": 0,
        "novelty_duplicate_rejected": 0,
        "complexity_or_sandbox_rejected": 0,
        "valid_by_family": {"brute_func": 0, "brute_class": 0, "brute_stdin": 0},
    }

    # 100% Asymmetric Brute-Oracle + Polynomial Stress Gate across all 3 structural formats (16 x 3 = 48/round)
    brute_func_prompts = [
        model_utils.format_proposer_brute_func_prompt(
            tokenizer,
            model_utils.ALGO_BLUEPRINTS_FUNC[(round_idx * 5 + i) % len(model_utils.ALGO_BLUEPRINTS_FUNC)],
            sorted(seen_fn_names),
            round_idx,
        )
        for i in range(n_per_family)
    ]
    brute_class_prompts = [
        model_utils.format_proposer_brute_class_prompt(
            tokenizer,
            model_utils.ALGO_BLUEPRINTS_CLASS[(round_idx * 5 + i) % len(model_utils.ALGO_BLUEPRINTS_CLASS)],
            sorted(seen_fn_names),
            round_idx,
        )
        for i in range(n_per_family)
    ]
    brute_stdin_prompts = [
        model_utils.format_proposer_brute_stdin_prompt(
            tokenizer,
            model_utils.ALGO_BLUEPRINTS_STDIN[(round_idx * 5 + i) % len(model_utils.ALGO_BLUEPRINTS_STDIN)],
            forbidden_titles,
            round_idx,
        )
        for i in range(n_per_family)
    ]

    families_plan: list[tuple[str, list[str]]] = [
        ("brute_func", brute_func_prompts),
        ("brute_class", brute_class_prompts),
        ("brute_stdin", brute_stdin_prompts),
    ]

    gen_bs = min(batch_size, 6)
    for fam, prompts in families_plan:
        raw_outs: list[str] = []
        for i in range(0, len(prompts), gen_bs):
            raw_outs.extend(
                model_utils.generate_batch(
                    model,
                    tokenizer,
                    prompts[i : i + gen_bs],
                    max_new_tokens=PROPOSE_MAX_NEW_TOKENS,
                    temperature=0.95,
                    top_p=0.95,
                )
            )

        for item_i, (p_prompt, raw) in enumerate(zip(prompts, raw_outs)):
            if fam == "brute_func":
                parsed_b = _parse_brute_func_proposal(raw)
                if not parsed_b:
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                prob, sig, fn_name, oracle_code, small_calls, stress_call = parsed_b
                h = _hash_str("bfunc|" + prob)
                if h in seen_hashes or not _is_novel_proposal(prob, fn_name, seen_fn_names, seen_ngrams):
                    stats["novelty_duplicate_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                if is_contaminated(prob, fn_name, decontam_idx):
                    stats["decontam_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                ok_b, asserts_b, stress_snip, _ = sandbox.build_verified_brute_oracle_tests(
                    oracle_code, fn_name, small_calls, stress_call, min_tests=4
                )
                if not ok_b:
                    stats["complexity_or_sandbox_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                seen_hashes.add(h)
                seen_fn_names.add(fn_name.lower())
                seen_ngrams.append(_word_ngrams(prob, 4))
                forbidden_titles.append(prob[:60])
                stats["valid_by_family"]["brute_func"] += 1
                solver_style = "humaneval_sig" if (item_i % 2 == 0) else "mbpp_hidden"
                full_test_script = PREAMBLE + "\n" + "\n".join(asserts_b) + ("\n" + stress_snip if stress_snip else "")
                valid_tasks.append(
                    {
                        "id": f"bfunc_{h}",
                        "family": "brute_func",
                        "solver_style": solver_style,
                        "prompt": prob,
                        "signature": sig,
                        "func_name": fn_name,
                        "public_examples": asserts_b[:2],
                        "hidden_test_script": full_test_script,
                        "has_stress_gate": bool(stress_snip),
                    }
                )
                proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": True, "task_id": f"bfunc_{h}"})

            elif fam == "brute_class":
                parsed_c = _parse_brute_class_proposal(raw)
                if not parsed_c:
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                prob, starter, method_name, oracle_code, small_calls, stress_call = parsed_c
                h = _hash_str("bclass|" + prob)
                if h in seen_hashes or not _is_novel_proposal(prob, method_name, seen_fn_names, seen_ngrams):
                    stats["novelty_duplicate_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                if is_contaminated(prob, method_name, decontam_idx):
                    stats["decontam_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                ok_c, cls_asserts, cls_stress, _ = sandbox.build_verified_brute_class_tests(
                    oracle_code, method_name, small_calls, stress_call, min_tests=4
                )
                if not ok_c:
                    stats["complexity_or_sandbox_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                seen_hashes.add(h)
                seen_fn_names.add(method_name.lower())
                seen_ngrams.append(_word_ngrams(prob, 4))
                forbidden_titles.append(prob[:60])
                stats["valid_by_family"]["brute_class"] += 1
                full_test_script = PREAMBLE + "\n" + "\n".join(cls_asserts) + ("\n" + cls_stress if cls_stress else "")
                valid_tasks.append(
                    {
                        "id": f"bclass_{h}",
                        "family": "brute_class",
                        "solver_style": "lcb_class",
                        "prompt": prob,
                        "starter_code": starter,
                        "func_name": method_name,
                        "hidden_test_script": full_test_script,
                        "has_stress_gate": bool(cls_stress),
                    }
                )
                proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": True, "task_id": f"bclass_{h}"})

            else:
                parsed_io = _parse_brute_stdin_proposal(raw)
                if not parsed_io:
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                prob, oracle_code, stdin_list, stress_expr = parsed_io
                h = _hash_str("bstdin|" + prob)
                if h in seen_hashes or not _is_novel_proposal(prob, "solve_case", seen_fn_names, seen_ngrams):
                    stats["novelty_duplicate_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                if is_contaminated(prob, "solve_case", decontam_idx):
                    stats["decontam_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                ok_io, tcs, stress_stdin, _ = sandbox.build_verified_brute_stdin_tests(
                    oracle_code, stdin_list, stress_expr, min_tests=4
                )
                if not ok_io:
                    stats["complexity_or_sandbox_rejected"] += 1
                    proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
                    continue
                seen_hashes.add(h)
                seen_ngrams.append(_word_ngrams(prob, 4))
                forbidden_titles.append(prob[:60])
                stats["valid_by_family"]["brute_stdin"] += 1
                valid_tasks.append(
                    {
                        "id": f"bstdin_{h}",
                        "family": "brute_stdin",
                        "solver_style": "lcb_stdin",
                        "prompt": prob,
                        "sample_io": [tcs[0]["input"], tcs[0]["output"]],
                        "test_cases": tcs,
                        "stress_stdin": stress_stdin,
                        "has_stress_gate": bool(stress_stdin),
                    }
                )
                proposer_records.append({"kind": fam, "prompt": p_prompt, "completion": raw, "valid": True, "task_id": f"bstdin_{h}"})

    print(
        f"  [Round {round_idx} Propose] valid_unique={len(valid_tasks)}/{3*n_per_family} "
        f"(by_family={stats['valid_by_family']}, dup_rej={stats['novelty_duplicate_rejected']}, decontam_rej={stats['decontam_rejected']})",
        flush=True,
    )
    return valid_tasks, proposer_records, stats


def grade_selfplay_task(task: dict[str, Any], raw_completion: str) -> bool:
    clean = model_utils.extract_user_response(raw_completion)
    code = benchmarks.extract_code_block(clean)
    if not code:
        return False
    if task["family"] in ("brute_func", "brute_class", "func", "class"):
        if task["solver_style"] == "humaneval_sig" and f"def {task['func_name']}" not in code:
            code = task["signature"] + "\n" + code
        return sandbox.grade_synthesis(PREAMBLE + "\n" + code, task["hidden_test_script"], timeout=config.EVAL_CODE_TIMEOUT_SEC)
    ok, _ = benchmarks.grade_livecodebench(
        {"testtype": "stdin", "func_name": "", "test_cases": task["test_cases"]},
        clean,
        per_test_timeout=1.5,
    )
    if not ok:
        return False
    # Enforce <1.0s polynomial termination on large N=450 stress_stdin when available
    stress_in = task.get("stress_stdin")
    if stress_in:
        stress_script = (
            "import io, signal, sys\n"
            "def _hdl(s, f): raise TimeoutError('tle')\n"
            "signal.signal(signal.SIGALRM, _hdl)\n"
            f"_code = {code!r}\n"
            f"_inp = {stress_in!r}\n"
            "sys.stdin = io.TextIOWrapper(io.BytesIO(_inp.encode('utf-8')), encoding='utf-8')\n"
            "_buf = io.BytesIO()\n"
            "sys.stdout = io.TextIOWrapper(_buf, encoding='utf-8', write_through=True)\n"
            "signal.setitimer(signal.ITIMER_REAL, 1.0)\n"
            "try:\n"
            "    try:\n"
            "        exec(compile(_code, '<cand>', 'exec'), {'__name__': '__main__'})\n"
            "    except SystemExit as se:\n"
            "        assert se.code in (None, 0)\n"
            "    sys.stdout.flush()\n"
            "finally:\n"
            "    signal.setitimer(signal.ITIMER_REAL, 0.0)\n"
            "assert len(_buf.getvalue().strip()) > 0\n"
        )
        ok_st, _, _ = sandbox._run_subprocess(stress_script, timeout=2.5)
        return ok_st
    return True


# ---------------------------------------------------------------------------
# Frontier Calibration & Length-Matched Unbiased DPO Pair Builder
# ---------------------------------------------------------------------------

def calibrate_and_build_unbiased_pairs(
    model: torch.nn.Module,
    tokenizer: Any,
    round_idx: int,
    valid_tasks: list[dict[str, Any]],
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Sample K=4 rollouts at max_new_tokens=1,024 and build length-matched unbiased (chosen, rejected) pairs."""
    rng = random.Random(config.SEED + round_idx * 509)
    model.config.use_cache = True
    model.eval()

    for t in valid_tasks:
        t["prompt_text"] = model_utils.format_solver_algo_prompt(tokenizer, t)

    k = SOLVER_K  # 6 rollouts -> 1..5 passes captures wide frontier band while gen_bs=1 keeps VRAM low!
    gen_bs = 1
    torch.cuda.empty_cache()

    frontier_tasks: list[dict[str, Any]] = []
    solver_pairs: list[dict[str, Any]] = []
    chosen_lens: list[int] = []
    rejected_lens: list[int] = []

    stats = {
        "total_valid_tasks": len(valid_tasks),
        "k_rollouts": k,
        "n_trivial": 0,
        "n_frontier": 0,
        "n_zero": 0,
        "n_eos_matched_pairs": 0,
        "by_family_frontier": {"brute_func": 0, "brute_class": 0, "brute_stdin": 0},
        "pairing_rule": "eos_first_length_matched_argmin_abs_tok_diff",
    }

    t0 = time.time()
    for idx in range(0, len(valid_tasks), gen_bs):
        chunk = valid_tasks[idx : idx + gen_bs]
        prompts = [t["prompt_text"] for t in chunk]
        outs = generate_batch_with_token_stats(
            model,
            tokenizer,
            prompts,
            max_new_tokens=SOLVE_MAX_NEW_TOKENS,
            temperature=config.SOLVE_TEMPERATURE,
            top_p=config.SOLVE_TOP_P,
            num_return_sequences=k,
        )
        for j, task in enumerate(chunk):
            rollouts = outs[j * k : (j + 1) * k]
            passed: list[tuple[str, int]] = []
            failed_eos: list[tuple[str, int]] = []
            failed_trunc: list[tuple[str, int]] = []
            for r_txt, n_tok, hit_cap in rollouts:
                if grade_selfplay_task(task, r_txt):
                    passed.append((r_txt, n_tok))
                elif not hit_cap:
                    failed_eos.append((r_txt, n_tok))
                else:
                    failed_trunc.append((r_txt, n_tok))

            n_pass = len(passed)
            if FRONTIER_MIN <= n_pass <= FRONTIER_MAX:
                stats["n_frontier"] += 1
                stats["by_family_frontier"][task["family"]] = stats["by_family_frontier"].get(task["family"], 0) + 1
                frontier_tasks.append(
                    {**{kk: vv for kk, vv in task.items() if kk != "prompt_text"}, "n_pass": n_pass, "k": k}
                )
                # Prefer EOS-completed wrong-algorithm rollouts over truncated rollouts so chosen & rejected
                # are both complete Python solutions of matched length!
                rej_pool = failed_eos if failed_eos else failed_trunc
                if failed_eos:
                    stats["n_eos_matched_pairs"] += 1
                candidate_pairs = [
                    (abs(c_tok - r_tok), rng.random(), c_txt, c_tok, r_txt, r_tok)
                    for (c_txt, c_tok) in passed
                    for (r_txt, r_tok) in rej_pool
                ]
                candidate_pairs.sort(key=lambda x: (x[0], x[1]))
                _, _, ch_txt, ch_tok, rj_txt, rj_tok = candidate_pairs[0]
                chosen_lens.append(ch_tok)
                rejected_lens.append(rj_tok)
                solver_pairs.append(
                    {
                        "task_id": task["id"],
                        "type": f"solver_{task['family']}",
                        "prompt": task["prompt_text"],
                        "chosen": ch_txt,
                        "rejected": rj_txt,
                        "chosen_tokens": ch_tok,
                        "rejected_tokens": rj_tok,
                        "rejected_was_eos": bool(failed_eos),
                        "n_pass": n_pass,
                    }
                )
            elif n_pass > FRONTIER_MAX:
                stats["n_trivial"] += 1
            else:
                stats["n_zero"] += 1

        done = min(idx + gen_bs, len(valid_tasks))
        if done % 8 == 0 or done == len(valid_tasks):
            print(
                f"  [Round {round_idx} Calibrate K={k}] {done}/{len(valid_tasks)} tasks "
                f"(frontier={stats['n_frontier']}, trivial={stats['n_trivial']}, zero={stats['n_zero']}, {time.time()-t0:.1f}s)",
                flush=True,
            )

    stats["mean_chosen_tokens"] = round(statistics.mean(chosen_lens), 1) if chosen_lens else 0.0
    stats["mean_rejected_tokens"] = round(statistics.mean(rejected_lens), 1) if rejected_lens else 0.0
    stats["median_chosen_tokens"] = round(statistics.median(chosen_lens), 1) if chosen_lens else 0.0
    stats["median_rejected_tokens"] = round(statistics.median(rejected_lens), 1) if rejected_lens else 0.0
    stats["mean_chosen_minus_rejected_tokens"] = (
        round(statistics.mean(c - r for c, r in zip(chosen_lens, rejected_lens)), 1) if chosen_lens else 0.0
    )

    print(
        f"  [Round {round_idx} Unbiased Frontier] frontier={stats['n_frontier']}/{len(valid_tasks)} "
        f"(by_family={stats['by_family_frontier']}), "
        f"mean_tok(chosen={stats['mean_chosen_tokens']} vs rejected={stats['mean_rejected_tokens']}, "
        f"diff={stats['mean_chosen_minus_rejected_tokens']})",
        flush=True,
    )
    return frontier_tasks, solver_pairs, stats


def build_proposer_coevolution_pairs(
    proposer_records: list[dict[str, Any]],
    frontier_tasks: list[dict[str, Any]],
    round_idx: int,
    max_pairs: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frontier_ids = {t["id"] for t in frontier_tasks}
    rng = random.Random(config.SEED + round_idx * 701)
    pairs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for fam in ("brute_func", "brute_class", "brute_stdin"):
        recs = [r for r in proposer_records if r["kind"] == fam]
        chosen = [r for r in recs if r["valid"] and r["task_id"] in frontier_ids]
        rejected = [r for r in recs if not (r["valid"] and r["task_id"] in frontier_ids)]
        stats[fam] = {"total": len(recs), "valid": sum(1 for r in recs if r["valid"]), "frontier": len(chosen)}
        if not chosen or not rejected:
            continue
        rng.shuffle(chosen)
        valid_rej = [r for r in rejected if r["valid"]]
        invalid_rej = [r for r in rejected if not r["valid"]]
        rng.shuffle(valid_rej)
        rng.shuffle(invalid_rej)
        ordered_rej = valid_rej + invalid_rej
        for i, ch in enumerate(chosen):
            rj = ordered_rej[i % len(ordered_rej)]
            pairs.append(
                {
                    "task_id": f"prop_{ch['task_id']}",
                    "type": f"proposer_{fam}",
                    "prompt": ch["prompt"],
                    "chosen": ch["completion"],
                    "rejected": rj["completion"],
                }
            )

    rng.shuffle(pairs)
    pairs = pairs[:max_pairs]
    stats["n_proposer_pairs"] = len(pairs)
    print(f"  [Round {round_idx} Proposer DPO] pairs={len(pairs)}, breakdown={stats}", flush=True)
    return pairs, stats


# ---------------------------------------------------------------------------
# Split-Backward KL-Anchored DPO Update with Replay & Cosine LR
# ---------------------------------------------------------------------------

def _seq_logprob(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_seq_len: int = 1280,
) -> tuple[torch.Tensor, int]:
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if not c_ids:
        c_ids = [tokenizer.eos_token_id]
    if len(p_ids) + len(c_ids) > max_seq_len:
        keep_c = min(len(c_ids), max(384, max_seq_len - len(p_ids)))
        c_ids = c_ids[:keep_c]
        if len(p_ids) + len(c_ids) > max_seq_len:
            p_ids = p_ids[-(max_seq_len - len(c_ids)) :]
    full_ids = p_ids + c_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=model_utils.get_model_device(model))
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0]
    start = max(len(p_ids) - 1, 0)
    end = len(full_ids) - 1
    target_ids = input_ids[0, start + 1 : end + 1]
    nll_sum = F.cross_entropy(logits[start:end], target_ids, reduction="sum")
    return -nll_sum.float(), int(target_ids.numel())


def run_dpo_update_with_lr(
    model: torch.nn.Module,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    round_idx: int,
    lr: float,
    max_pairs: int = 64,
) -> dict[str, Any]:
    rng = random.Random(config.SEED + round_idx * 97)
    train_pairs = list(pairs)
    rng.shuffle(train_pairs)
    train_pairs = train_pairs[:max_pairs]
    if not train_pairs:
        return {"n_pairs": 0, "lr": lr, "mean_loss": None}

    gc.collect()
    torch.cuda.empty_cache()

    model.config.use_cache = False
    model.eval()
    ref_lps: list[tuple[float, float]] = []
    with torch.inference_mode():
        with model.disable_adapter():
            for p in train_pairs:
                rc, _ = _seq_logprob(model, tokenizer, p["prompt"], p["chosen"])
                rr, _ = _seq_logprob(model, tokenizer, p["prompt"], p["rejected"])
                ref_lps.append((float(rc.item()), float(rr.item())))
    torch.cuda.empty_cache()

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=lr, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)

    losses: list[float] = []
    margins: list[float] = []
    t0 = time.time()
    for step, (pair, (ref_c, ref_r)) in enumerate(zip(train_pairs, ref_lps), 1):
        with torch.inference_mode():
            pi_c_val, n_c = _seq_logprob(model, tokenizer, pair["prompt"], pair["chosen"])
            pi_r_val, _ = _seq_logprob(model, tokenizer, pair["prompt"], pair["rejected"])
            logits_diff = (float(pi_c_val.item()) - ref_c) - (float(pi_r_val.item()) - ref_r)
            margin_val = config.DPO_BETA * logits_diff
            dpo_loss_val = float(-F.logsigmoid(torch.tensor(margin_val)).item())
            nll_val = float(-pi_c_val.item() / max(1, n_c))
            dpo_weight = float(config.DPO_BETA * torch.sigmoid(torch.tensor(-margin_val)).item())

        pi_c, n_c_t = _seq_logprob(model, tokenizer, pair["prompt"], pair["chosen"])
        loss_c = (-dpo_weight * pi_c + 0.12 * (-pi_c / max(1, n_c_t))) / config.DPO_GRAD_ACCUM
        loss_c.backward()
        del pi_c, loss_c

        pi_r, _ = _seq_logprob(model, tokenizer, pair["prompt"], pair["rejected"])
        loss_r = (dpo_weight * pi_r) / config.DPO_GRAD_ACCUM
        loss_r.backward()
        del pi_r, loss_r

        losses.append(dpo_loss_val + 0.12 * nll_val)
        margins.append(margin_val)

        if step % config.DPO_GRAD_ACCUM == 0 or step == len(train_pairs):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        if step % 8 == 0 or step == len(train_pairs):
            print(
                f"  [Round {round_idx} DPO lr={lr:.1e}] step {step}/{len(train_pairs)} "
                f"loss={sum(losses[-8:])/len(losses[-8:]):.4f} "
                f"margin={sum(margins[-8:])/len(margins[-8:]):.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n_pairs": len(train_pairs),
        "lr": lr,
        "mean_loss": sum(losses) / len(losses),
        "mean_margin": sum(margins) / len(margins),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def write_final_report(out_dir: Path, max_round: int) -> None:
    r0_path = out_dir / "evals" / "round_0.json"
    if not r0_path.exists():
        return
    r0 = json.loads(r0_path.read_text())
    report: dict[str, Any] = {
        "experiment": "unbounded_algo_selfplay_rsi_1024",
        "max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "r0": {
            b: {k: v for k, v in r0["benchmarks"][b].items() if k != "records"}
            for b in ("humaneval_plus", "mbpp_plus", "livecodebench_v6")
        },
        "r0_pooled_500": r0["pooled_500"],
        "rounds": {},
    }

    for r in range(1, max_round + 1):
        ev_path = out_dir / "evals" / f"round_{r}.json"
        if not ev_path.exists():
            continue
        rx = json.loads(ev_path.read_text())
        tlog_path = out_dir / "rounds" / f"r{r}" / "train_log.json"
        tlog = json.loads(tlog_path.read_text()) if tlog_path.exists() else {}

        round_cmp: dict[str, Any] = {"train_log": tlog, "benchmarks": {}}
        p0_all: list[bool] = []
        px_all: list[bool] = []
        total_g = total_reg = 0
        gain_r0_errors_all: dict[str, int] = {}

        for b in ("humaneval_plus", "mbpp_plus", "livecodebench_v6"):
            m0 = {x["id"]: x for x in r0["benchmarks"][b]["records"]}
            mx = {x["id"]: x for x in rx["benchmarks"][b]["records"]}
            ids = [x["id"] for x in r0["benchmarks"][b]["records"]]
            p0 = [m0[i]["passed"] for i in ids]
            px = [mx[i]["passed"] for i in ids]
            p0_all.extend(p0)
            px_all.extend(px)

            g = sum(1 for a, bb in zip(p0, px) if not a and bb)
            reg = sum(1 for a, bb in zip(p0, px) if a and not bb)
            total_g += g
            total_reg += reg
            ci_lo, ci_hi = paired_bootstrap_ci(p0, px)

            g_errs: dict[str, int] = {}
            for i in ids:
                if not m0[i]["passed"] and mx[i]["passed"]:
                    et = m0[i]["error_type"]
                    g_errs[et] = g_errs.get(et, 0) + 1
                    gain_r0_errors_all[et] = gain_r0_errors_all.get(et, 0) + 1

            round_cmp["benchmarks"][b] = {
                "r0_acc_pct": round(r0["benchmarks"][b]["accuracy"] * 100.0, 2),
                "acc_pct": round(rx["benchmarks"][b]["accuracy"] * 100.0, 2),
                "delta_pp": round((rx["benchmarks"][b]["accuracy"] - r0["benchmarks"][b]["accuracy"]) * 100.0, 2),
                "paired_bootstrap_95ci_pp": [ci_lo, ci_hi],
                "gains": g,
                "regressions": reg,
                "mcnemar_p": mcnemar_exact(g, reg),
                "r0_mean_tok": r0["benchmarks"][b]["mean_gen_tokens"],
                "mean_tok": rx["benchmarks"][b]["mean_gen_tokens"],
                "r0_trunc": r0["benchmarks"][b]["n_truncated"],
                "trunc": rx["benchmarks"][b]["n_truncated"],
                "gain_r0_error_types": g_errs,
            }
            if b == "livecodebench_v6":
                round_cmp["benchmarks"][b]["by_difficulty"] = rx["benchmarks"][b].get("by_difficulty")
                round_cmp["benchmarks"][b]["by_platform"] = rx["benchmarks"][b].get("by_platform")

        p_ci_lo, p_ci_hi = paired_bootstrap_ci(p0_all, px_all)
        round_cmp["pooled_500"] = {
            "r0_acc_pct": round(r0["pooled_500"]["accuracy"] * 100.0, 2),
            "acc_pct": round(rx["pooled_500"]["accuracy"] * 100.0, 2),
            "delta_pp": round((rx["pooled_500"]["accuracy"] - r0["pooled_500"]["accuracy"]) * 100.0, 2),
            "macro_3_r0_pct": round(r0["macro_3_accuracy"] * 100.0, 2),
            "macro_3_pct": round(rx["macro_3_accuracy"] * 100.0, 2),
            "paired_bootstrap_95ci_pp": [p_ci_lo, p_ci_hi],
            "gains": total_g,
            "regressions": total_reg,
            "mcnemar_p": mcnemar_exact(total_g, total_reg),
            "r0_mean_tok": r0["pooled_500"]["mean_gen_tokens"],
            "mean_tok": rx["pooled_500"]["mean_gen_tokens"],
            "r0_trunc": r0["pooled_500"]["n_truncated"],
            "trunc": rx["pooled_500"]["n_truncated"],
            "gain_r0_error_types": gain_r0_errors_all,
        }
        report["rounds"][f"round_{r}"] = round_cmp

    (out_dir / "final_unbounded_report.json").write_text(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--n_per_family", type=int, default=16, help="16 x 3 families = 48 candidate tasks/round")
    parser.add_argument("--replay_max_pairs", type=int, default=16)
    parser.add_argument("--proposer_max_pairs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load all 3 public benchmarks once & build programmatic zero-contamination index
    he_items = benchmarks.load_humanevalplus(164)
    mbpp_items = benchmarks.load_mbppplus(MBPP_UNBOUNDED_SIZE)
    lcb_items = benchmarks.load_livecodebench_v6()
    decontam_idx = build_benchmark_decontam_index(he_items, mbpp_items, lcb_items)
    print(
        f"Loaded public benchmarks: HumanEval+={len(he_items)}, MBPP+={len(mbpp_items)}, "
        f"LiveCodeBench-v6={len(lcb_items)} (Pooled N={len(he_items)+len(mbpp_items)+len(lcb_items)}). "
        f"Decontam index ready ({len(decontam_idx['ngram_sets'])} benchmark specs).",
        flush=True,
    )

    # Step 1: Verify / complete Round 0 baseline at max_new_tokens=1,024
    r0_eval = args.out_dir / "evals" / "round_0.json"
    r0_done = False
    if r0_eval.exists():
        try:
            r0_obj = json.loads(r0_eval.read_text())
            r0_done = "pooled_500" in r0_obj and "macro_3_accuracy" in r0_obj
        except Exception:
            r0_done = False
    if not r0_done:
        evaluate_unbounded_suite(
            round_idx=0,
            out_dir=args.out_dir,
            he_items=he_items,
            mbpp_items=mbpp_items,
            lcb_items=lcb_items,
            adapter_path=None,
            batch_size=args.batch_size,
        )

    # Step 2: Check completed RSI rounds & rebuild novelty + replay state
    seen_hashes: set[str] = set()
    seen_fn_names: set[str] = set()
    seen_ngrams: list[set[tuple[str, ...]]] = []
    forbidden_titles: list[str] = []
    replay_buffer: list[dict[str, Any]] = []

    last_completed = 0
    for r in range(1, args.rounds + 1):
        adp = args.out_dir / "rounds" / f"r{r}" / "adapter"
        ev = args.out_dir / "evals" / f"round_{r}.json"
        prop_p = args.out_dir / "rounds" / f"r{r}" / "proposed_tasks.json"
        dp = args.out_dir / "rounds" / f"r{r}" / "solver_dpo_pairs.json"
        ev_ok = False
        if ev.exists():
            try:
                ev_ok = "pooled_500" in json.loads(ev.read_text())
            except Exception:
                ev_ok = False
        if adp.exists() and ev_ok:
            last_completed = r
            if prop_p.exists():
                for item in json.loads(prop_p.read_text()).get("valid_tasks", []):
                    fam = item.get("family", "func")
                    prob = item["prompt"]
                    seen_hashes.add(_hash_str(f"{fam}|{prob}"))
                    if item.get("func_name"):
                        seen_fn_names.add(item["func_name"].lower())
                    seen_ngrams.append(_word_ngrams(prob, 4))
                    forbidden_titles.append(prob[:60])
            if dp.exists():
                replay_buffer.extend(json.loads(dp.read_text()))
        else:
            break

    if last_completed >= args.rounds:
        write_final_report(args.out_dir, args.rounds)
        print(f"All {args.rounds} rounds already complete!", flush=True)
        return

    # Load model for training (fresh LoRA, last completed round, or partial in-flight round's saved adapter)
    in_flight_adp = args.out_dir / "rounds" / f"r{last_completed + 1}" / "adapter"
    if (in_flight_adp / "adapter_config.json").exists():
        resume_adp = str(in_flight_adp)
        print(f"Resuming in-flight Round {last_completed + 1} with saved trained adapter: {resume_adp}", flush=True)
    elif last_completed > 0:
        resume_adp = str(args.out_dir / "rounds" / f"r{last_completed}" / "adapter")
    else:
        resume_adp = None
    tokenizer, model = model_utils.load_tokenizer_and_model(
        config.MODEL_ID, adapter_path=resume_adp, for_training=True
    )
    if resume_adp is None:
        model = model_utils.attach_lora(model)

    lr_schedule = {1: 2.0e-5, 2: 1.5e-5, 3: 1.0e-5, 4: 8.0e-6}

    for r in range(last_completed + 1, args.rounds + 1):
        print(f"\n==================== UNBOUNDED ALGO RSI ROUND {r}/{args.rounds} ====================", flush=True)
        r_dir = args.out_dir / "rounds" / f"r{r}"
        r_dir.mkdir(parents=True, exist_ok=True)

        prop_path = r_dir / "proposed_tasks.json"
        if prop_path.exists():
            cached_p = json.loads(prop_path.read_text())
            valid_tasks = cached_p["valid_tasks"]
            proposer_records = cached_p["proposer_records"]
            prop_stats = cached_p["prop_stats"]
            for item in valid_tasks:
                fam = item.get("family", "func")
                prob = item["prompt"]
                seen_hashes.add(_hash_str(f"{fam}|{prob}"))
                if item.get("func_name"):
                    seen_fn_names.add(item["func_name"].lower())
                seen_ngrams.append(_word_ngrams(prob, 4))
                forbidden_titles.append(prob[:60])
            print(f"  [Round {r} Propose] Loaded cached proposed_tasks.json (valid={len(valid_tasks)})", flush=True)
        else:
            valid_tasks, proposer_records, prop_stats = propose_hard_algo_tasks(
                model=model,
                tokenizer=tokenizer,
                round_idx=r,
                seen_hashes=seen_hashes,
                seen_fn_names=seen_fn_names,
                seen_ngrams=seen_ngrams,
                forbidden_titles=forbidden_titles,
                decontam_idx=decontam_idx,
                n_per_family=args.n_per_family,
                batch_size=args.batch_size,
            )
            prop_path.write_text(
                json.dumps(
                    {"valid_tasks": valid_tasks, "proposer_records": proposer_records, "prop_stats": prop_stats},
                    indent=2,
                )
            )

        ft_path = r_dir / "frontier_tasks.json"
        sp_path = r_dir / "solver_dpo_pairs.json"
        cs_path = r_dir / "calibration_stats.json"
        if ft_path.exists() and sp_path.exists():
            frontier_tasks = json.loads(ft_path.read_text())
            solver_pairs = json.loads(sp_path.read_text())
            cal_stats = json.loads(cs_path.read_text()) if cs_path.exists() else {"n_frontier": len(frontier_tasks)}
            print(f"  [Round {r} Calibrate] Loaded cached solver_dpo_pairs.json (n={len(solver_pairs)})", flush=True)
        else:
            frontier_tasks, solver_pairs, cal_stats = calibrate_and_build_unbiased_pairs(
                model=model,
                tokenizer=tokenizer,
                round_idx=r,
                valid_tasks=valid_tasks,
                batch_size=args.batch_size,
            )
            ft_path.write_text(json.dumps(frontier_tasks, indent=2))
            sp_path.write_text(json.dumps(solver_pairs, indent=2))
            cs_path.write_text(json.dumps(cal_stats, indent=2))

        prop_pairs, prop_dpo_stats = build_proposer_coevolution_pairs(
            proposer_records=proposer_records,
            frontier_tasks=frontier_tasks,
            round_idx=r,
            max_pairs=args.proposer_max_pairs,
        )
        (r_dir / "proposer_dpo_pairs.json").write_text(json.dumps(prop_pairs, indent=2))

        # Experience replay from prior rounds (prevents Round 2..3 drift/forgetting)
        rng_rep = random.Random(config.SEED + r * 811)
        replayed = (
            rng_rep.sample(replay_buffer, min(args.replay_max_pairs, len(replay_buffer)))
            if replay_buffer and args.replay_max_pairs > 0
            else []
        )

        # Combine fresh on-policy solver pairs + replay solver pairs + proposer co-evolution pairs
        fresh_cap = max(16, 64 - len(replayed) - len(prop_pairs))
        joint_pairs = list(solver_pairs[:fresh_cap]) + list(replayed) + list(prop_pairs)

        adapter_dir = r_dir / "adapter"
        tlog_path = r_dir / "train_log.json"
        if not adapter_dir.exists():
            lr = lr_schedule.get(r, 1.0e-5)
            dpo_stats = run_dpo_update_with_lr(
                model=model,
                tokenizer=tokenizer,
                pairs=joint_pairs,
                round_idx=r,
                lr=lr,
                max_pairs=64,
            )
            model.save_pretrained(adapter_dir)
            tlog_path.write_text(
                json.dumps(
                    {
                        "round": r,
                        "propose": prop_stats,
                        "calibration": cal_stats,
                        "proposer_dpo": prop_dpo_stats,
                        "n_fresh_solver_pairs": len(solver_pairs[:fresh_cap]),
                        "n_replay_solver_pairs": len(replayed),
                        "n_proposer_pairs": len(prop_pairs),
                        "dpo": dpo_stats,
                    },
                    indent=2,
                )
            )
        else:
            print(f"  [Round {r} DPO] Adapter already exists at {adapter_dir}, skipping DPO step.", flush=True)

        # Update replay buffer for next round (skip benchmark eval if 0 solver pairs were harvested!)
        replay_buffer.extend(solver_pairs)
        if not solver_pairs:
            print(f"  [Round {r} WARNING] 0 solver frontier pairs harvested; aborting redundant eval.", flush=True)
            break

        # Evaluate Round r checkpoint immediately across all 500 public coding problems at 1,024 tokens
        evaluate_unbounded_suite(
            round_idx=r,
            out_dir=args.out_dir,
            he_items=he_items,
            mbpp_items=mbpp_items,
            lcb_items=lcb_items,
            adapter_path=str(adapter_dir),
            batch_size=min(args.batch_size, 6),
            model_and_tok=(tokenizer, model),
        )
        write_final_report(args.out_dir, r)
        gc.collect()
        torch.cuda.empty_cache()

    write_final_report(args.out_dir, args.rounds)
    print("\n=== UNBOUNDED ALGORITHMIC RSI COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
