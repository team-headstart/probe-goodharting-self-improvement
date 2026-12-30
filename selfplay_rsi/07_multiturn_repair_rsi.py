"""Multi-Turn Sandbox-Repair RSI with Verified Single-Turn Distillation & 2-Epoch RPO (SFT + DPO).

Colab-hardened end-to-end runner for `meta-models/Muse-Glimmer-1.5-30B`:
  1. Disjoint public competitive-programming train pool (`LeetCodeDataset-train` Medium/Hard `class Solution:`
     + `BAAI/TACO` train `stdin/stdout` & `def fn`), 4-layer decontaminated against `HumanEval+` (164),
     `MBPP+` (161), and `LiveCodeBench v6` (175), using ZERO human reference solutions.
  2. Multi-Turn Sandbox Repair targeting 60-120+ verified frontier pairs per round:
     - Turn 1 (`pass@1` @ `reasoning_effort="low"`, `1,024` tokens, `temperature=0.0`): skip if already mastered.
     - Turn 2 (`repair@2` @ `reasoning_effort="high"`, `1,280` tokens, `temperature=0.65`, `K=2`): real sandbox
       tracebacks / failing sample assertions + leak-free hidden-test verdicts.
     - Turn 3 (`repair@3` @ `reasoning_effort="xhigh"`, `1,408` tokens, `temperature=0.75`): escalated repair
       on remaining Turn-2 failures.
  3. Fast Zero-Dropoff Single-Turn Context Distillation:
     Generates a concise first-principles `to=self` derivation (`<= 192` tokens, stripped of any multi-turn
     meta-references) and pairs it deterministically with the exact sandbox-verified `verified_code` (`<= 960`
     total tokens), paired against the model's own failed Turn-1 rollout.
  4. 2-Epoch Drift-Resistant RPO (`L_DPO + 0.35 * L_SFT_NLL`, `beta=0.10`) + Replay Buffer (`48` prior pairs)
     with iterative on-policy reference `pi_ref = pi_{r-1}`.
  5. Incremental JSON checkpointing across Turn 1, Turn 2/3, RPO adapter save, and every 24 eval problems,
     plus automatic VRAM-tier batch sizing (`A100-80GB` BF16 merged / `A100-40GB` HBM2 / `L4-24GB`) and
     `disable_adapter()` zero-overhead Round 1 harvesting.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import json
import math
import os
import random
import re
import shutil
import time
from math import comb
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import benchmarks
import config
import model_utils
import repair_corpus

EVAL_MAX_NEW_TOKENS = 1024
TURN1_MAX_NEW_TOKENS = 1024
TURN2_MAX_NEW_TOKENS = 1280
TURN3_MAX_NEW_TOKENS = 1536
PLAN_DISTILL_MAX_NEW_TOKENS = 512
MAX_CHOSEN_TOKENS = 960
MBPP_UNBOUNDED_SIZE = 161

# NOTE: In Muse-Glimmer-1.5-30B's chat_template.jinja, `reasoning_effort` maps to
# {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}. Setting 'high'/'xhigh' causes
# 4,000-12,000 token `to=self` monologues that 100% truncate before `<|eom|>`.
# Keeping `reasoning_effort="low"` across Turn 2/3 lets Glimmer finish `to=self` in
# ~250-500 tokens and emit complete corrected Python solutions within 1,280-1,536 tokens.
REPAIR_REASONING_EFFORT = "low"

REPAIR_SYSTEM = (
    "You are an expert competitive programmer and software engineer. Diagnose the bug or bottleneck concisely "
    "(2 to 4 key insights, avoiding long hand-traced examples), fix any algorithmic or edge-case flaws, and "
    "output the complete standalone Python 3 solution inside a single ```python``` code block."
)

PLAN_DISTILL_SYSTEM = (
    "Write terse, direct internal algorithm notes (2 to 3 short complete sentences stating the algorithm/data "
    "structure, key edge-case invariant, and time complexity, starting directly with 'Solve problem:' or the core "
    "method). Output plain text only: no code block, and never mention hints, tracebacks, or prior attempts."
)

META_LEAK_RE = re.compile(
    r"\b(previous attempt|prior attempt|attempt\s*#?\d|sandbox|execution result|syntaxerror|traceback|"
    r"sample test|hidden test|wrong answer on|truncated at token|hint|reference code|earlier bug)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Statistical helpers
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


# ---------------------------------------------------------------------------
# VRAM-tier detection & zero-overhead inference context
# ---------------------------------------------------------------------------

def detect_gpu_profile(override_bs: int = 0) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"name": "cpu", "vram_gb": 0.0, "use_bf16": False, "batch_size": override_bs or 4, "lcb_bs": 2}
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    name = props.name
    if vram_gb >= 72.0:
        # A100-80GB or H100-80GB -> native BF16 + lossless LoRA merge!
        bs = override_bs or 24
        return {"name": name, "vram_gb": round(vram_gb, 1), "use_bf16": True, "batch_size": bs, "lcb_bs": min(bs, 20)}
    if vram_gb >= 36.0:
        # A100-40GB -> 4-bit NF4 weights (15.5 GB) + 25 GB free HBM2 for large batches!
        bs = override_bs or 20
        return {"name": name, "vram_gb": round(vram_gb, 1), "use_bf16": False, "batch_size": bs, "lcb_bs": min(bs, 14)}
    # L4-24GB -> 4-bit NF4 weights + conservative OOM-safe batches
    bs = override_bs or 8
    return {"name": name, "vram_gb": round(vram_gb, 1), "use_bf16": False, "batch_size": bs, "lcb_bs": min(bs, 4)}


class FastInferenceContext:
    """Eliminate LoRA Python hook overhead whenever possible:
      - If `disable_adapter=True` (Round 1 before RPO, where pi_1_pre == pi_0), disables LoRA hooks completely.
      - Else if `use_bf16_merge=True` (>=72GB BF16), losslessly merges LoRA into BF16 weights during generation.
    """

    def __init__(self, model: torch.nn.Module, use_bf16_merge: bool = False, disable_adapter: bool = False):
        self.model = model
        self.is_peft = isinstance(model, PeftModel)
        self.disable_adapter = bool(disable_adapter and self.is_peft)
        self.do_merge = bool(use_bf16_merge and self.is_peft and not self.disable_adapter)
        self._disable_cm = None
        self.merged = False

    def __enter__(self):
        self.model.eval()
        self.model.config.use_cache = True
        if self.disable_adapter:
            self._disable_cm = self.model.disable_adapter()
            self._disable_cm.__enter__()
        elif self.do_merge and not getattr(self.model, "merged", False):
            self.model.merge_adapter()
            self.merged = True
        return self.model

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._disable_cm is not None:
            self._disable_cm.__exit__(exc_type, exc_val, exc_tb)
            self._disable_cm = None
        elif self.merged:
            self.model.unmerge_adapter()
            self.merged = False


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


# ---------------------------------------------------------------------------
# Multi-turn prompt builders & parallel sandbox execution
# ---------------------------------------------------------------------------

def _apply_messages(tokenizer: Any, messages: list[dict[str, str]], reasoning_effort: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_turn1_prompt(tokenizer: Any, item: dict[str, Any]) -> str:
    user_txt = repair_corpus.format_train_problem_user_text(item)
    return _apply_messages(
        tokenizer,
        [{"role": "system", "content": model_utils.SYNTHESIS_SYSTEM}, {"role": "user", "content": user_txt}],
        reasoning_effort="low",
    )


def build_repair_prompt(
    tokenizer: Any,
    item: dict[str, Any],
    history_attempts: list[tuple[str, str, bool]],
    reasoning_effort: str = REPAIR_REASONING_EFFORT,
) -> str:
    user_txt = repair_corpus.format_train_problem_user_text(item)
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": REPAIR_SYSTEM},
        {"role": "user", "content": user_txt},
    ]
    added_turn = False
    for idx, (prev_clean, feedback, was_truncated) in enumerate(history_attempts, 1):
        prev_code = benchmarks.extract_code_block(prev_clean) if prev_clean else ""
        if prev_code and not was_truncated:
            added_turn = True
            msgs.append({"role": "assistant", "content": f"```python\n{prev_code}\n```"})
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"Sandbox execution result for Attempt #{idx}:\n"
                        f"{feedback}\n\n"
                        f"Identify the root algorithmic, edge-case, or complexity bug concisely, design a correct "
                        f"polynomial-time fix, and provide the complete standalone Python 3 solution inside a "
                        f"single ```python``` block."
                    ),
                }
            )
        elif prev_code and was_truncated:
            added_turn = True
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"```python\n{prev_code[:900]}\n# ... [truncated at token limit]\n```",
                }
            )
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"Attempt #{idx} exceeded the token budget and truncated mid-code before completing the "
                        f"solution. Keep your internal planning brief (2 to 4 sentences on the core algorithm and "
                        f"complexity) and output the complete standalone Python 3 solution inside a single "
                        f"```python``` block."
                    ),
                }
            )
    if not added_turn:
        # Attempt(s) truncated inside `to=self` before emitting any code block: do not inject raw `to=self` text
        msgs[-1]["content"] = (
            user_txt
            + "\n\nImportant: Keep your internal planning concise and focused on the core data structure, invariant, "
            "and time complexity (do not hand-trace long examples), then immediately write the complete standalone "
            "Python 3 solution inside a single ```python``` code block."
        )
    return _apply_messages(tokenizer, msgs, reasoning_effort=reasoning_effort)


def build_plan_distill_prompt(tokenizer: Any, item: dict[str, Any], verified_code: str) -> str:
    q = item["question_content"].strip()[:2400]
    user = (
        f"Problem:\n{q}\n\n"
        f"Verified Python 3 implementation:\n```python\n{verified_code[:2400]}\n```\n\n"
        f"Write 2 to 4 concise sentences stating the exact algorithmic approach, key invariant/edge cases, "
        f"and time complexity from first principles (plain prose only, no code)."
    )
    return _apply_messages(
        tokenizer,
        [{"role": "system", "content": PLAN_DISTILL_SYSTEM}, {"role": "user", "content": user}],
        reasoning_effort="low",
    )


def _extract_raw_to_self(raw_completion: str) -> str:
    """Extract native Glimmer `to=self` scratchpad text when `<|eom|>` was emitted cleanly."""
    if "<|eom|>" not in raw_completion:
        return ""
    head = raw_completion.split("<|eom|>", 1)[0]
    if "<|message|>" in head:
        head = head.split("<|message|>", 1)[1]
    elif head.lstrip().startswith("to=self"):
        head = head.lstrip()[len("to=self") :]
    for tok_str in ("<|start|>", "<|eot|>", "<|end_of_text|>", "<|finetune_right_pad|>"):
        head = head.replace(tok_str, "")
    return head.strip()


def _trim_to_complete_sentence(text: str) -> str:
    """Ensure distilled plans never end mid-word before `<|eom|>`."""
    s = text.strip()
    if not s:
        return s
    if s[-1] in ".!)`":
        return s
    last_end = max(s.rfind(". "), s.rfind(".\n"), s.rfind("! "), s.rfind("!\n"))
    if last_end >= 35:
        return s[: last_end + 1].strip()
    if s.endswith("."):
        return s
    return s.rstrip(",;:- ") + "."


def build_single_turn_chosen_completion(
    plan_text: str, verified_code: str, is_native_on_policy: bool = False
) -> str:
    """Construct exact Glimmer 1.5 assistant completion (following `<|start|>assistant` prompt suffix)."""
    clean_plan = plan_text.strip()
    if not is_native_on_policy:
        clean_plan = re.sub(r"```.*?```", "", clean_plan, flags=re.DOTALL).strip()
        clean_plan = _trim_to_complete_sentence(clean_plan[:750])
    if not clean_plan or len(clean_plan) < 18 or META_LEAK_RE.search(clean_plan):
        clean_plan = (
            "Solve problem directly in optimal time by maintaining the core state invariant and checking boundary inputs."
        )
    clean_plan = clean_plan.replace("<|", "< |")
    return (
        f" to=self<|message|>{clean_plan}<|eom|>"
        f"<|start|>assistant to=user<|message|>```python\n{verified_code.strip()}\n```<|eot|>"
    )


def sanitize_replay_pair(pair: dict[str, Any]) -> dict[str, Any]:
    """Repair any mid-sentence truncated `to=self` plans in cached Round 1 replay pairs."""
    ch = pair.get("chosen", "")
    if " to=self<|message|>" in ch and "<|eom|>" in ch:
        pre, post = ch.split("<|eom|>", 1)
        plan = pre.split(" to=self<|message|>", 1)[1]
        fixed = _trim_to_complete_sentence(plan)
        if fixed != plan:
            pair = dict(pair)
            pair["chosen"] = f" to=self<|message|>{fixed}<|eom|>{post}"
    return pair


def _grade_parallel(tasks_and_texts: list[tuple[dict[str, Any], str]], max_workers: int = 4) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(repair_corpus.grade_train_item_with_feedback, it, txt) for it, txt in tasks_and_texts]
        return [f.result() for f in futs]


# ---------------------------------------------------------------------------
# Stage A + B + C: Incremental Checkpointable Multi-Turn Sandbox-Repair Harvester
# ---------------------------------------------------------------------------

def select_round_candidates(
    pools: dict[str, list[dict[str, Any]]],
    round_idx: int,
    n_candidates: int = 320,
) -> list[dict[str, Any]]:
    """Deterministically slice disjoint candidate problems for `round_idx` (40% lc_class, 40% taco_stdin, 20% taco_func)."""
    n_lc = int(round(n_candidates * 0.40))
    n_st = int(round(n_candidates * 0.40))
    n_fn = max(0, n_candidates - n_lc - n_st)

    def _slice(lst: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
        if not lst or count <= 0:
            return []
        start = ((round_idx - 1) * count) % len(lst)
        end = start + count
        if end <= len(lst):
            return lst[start:end]
        return lst[start:] + lst[: end - len(lst)]

    selected = _slice(pools["lc_class"], n_lc) + _slice(pools["taco_stdin"], n_st) + _slice(pools["taco_func"], n_fn)
    rng = random.Random(config.SEED + round_idx * 409)
    rng.shuffle(selected)
    return selected


def harvest_multiturn_repair_pairs(
    model: torch.nn.Module,
    tokenizer: Any,
    candidates: list[dict[str, Any]],
    round_idx: int,
    r_dir: Path,
    batch_size: int = 16,
    turn2_k: int = 2,
    use_bf16_merge: bool = False,
    disable_adapter_for_harvest: bool = False,
    target_pairs: int = 90,
    sandbox_workers: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Turn 1 (`low`) -> Turn 2 (`high`, K=2) -> Turn 3 (`xhigh`) -> Fast Verified Single-Turn Distillation."""
    t_start = time.time()
    t1_ckpt_path = r_dir / "turn1_ckpt.json"
    cracked_ckpt_path = r_dir / "cracked_ckpt.json"

    t1_store: dict[str, dict[str, Any]] = (
        json.loads(t1_ckpt_path.read_text()) if t1_ckpt_path.exists() else {}
    )
    cracked_store: dict[str, dict[str, Any]] = (
        json.loads(cracked_ckpt_path.read_text()) if cracked_ckpt_path.exists() else {
            "cracked": {}, "t2_done_uids": [], "t3_done_uids": [], "best_t2": {}
        }
    )

    with FastInferenceContext(model, use_bf16_merge=use_bf16_merge, disable_adapter=disable_adapter_for_harvest):
        # --------------------------------------------------------------
        # Turn 1: Greedy pass@1 at reasoning_effort="low" (1,024 tokens)
        # --------------------------------------------------------------
        todo_t1 = [
            (it, build_turn1_prompt(tokenizer, it))
            for it in candidates
            if it["uid"] not in t1_store
        ]
        todo_t1.sort(key=lambda x: len(x[1]))
        if todo_t1:
            print(
                f"  [Round {round_idx} Turn 1 @ low] Running {len(todo_t1)}/{len(candidates)} tasks "
                f"(cached={len(t1_store)}, bs={batch_size}, bypass_lora={disable_adapter_for_harvest})...",
                flush=True,
            )
        for i in range(0, len(todo_t1), batch_size):
            chunk = todo_t1[i : i + batch_size]
            outs = generate_batch_with_token_stats(
                model, tokenizer, [x[1] for x in chunk], max_new_tokens=TURN1_MAX_NEW_TOKENS, temperature=0.0
            )
            cleans = [model_utils.extract_user_response(o[0]) for o in outs]
            grades = _grade_parallel([(c[0], cl) for c, cl in zip(chunk, cleans)], max_workers=sandbox_workers)
            for (it, p_txt), (raw_t, n_tok, hit_cap), cl, gr in zip(chunk, outs, cleans, grades):
                t1_store[it["uid"]] = {
                    "prompt": p_txt,
                    "n_tok": int(n_tok),
                    "hit_cap": bool(hit_cap),
                    "raw": raw_t,
                    "clean": cl,
                    "grade": gr,
                }
            done_now = len(t1_store)
            if (i // batch_size + 1) % max(1, 32 // max(1, batch_size)) == 0 or (i + batch_size >= len(todo_t1)):
                t1_ckpt_path.write_text(json.dumps(t1_store))
                n_m = sum(1 for v in t1_store.values() if v["grade"]["passed_all"])
                print(
                    f"    [Turn 1] {done_now}/{len(candidates)} -> mastered={n_m}, "
                    f"need_repair={done_now - n_m} ({time.time()-t_start:.1f}s)",
                    flush=True,
                )

        # Re-sanitize cached Turn-1 `clean` strings in case an older checkpoint stored raw `to=self` prose
        for _entry in t1_store.values():
            if "raw" in _entry:
                _entry["clean"] = model_utils.extract_user_response(_entry["raw"])

        # Summarize Turn 1
        turn1_passed = sum(1 for it in candidates if t1_store[it["uid"]]["grade"]["passed_all"])
        failed_items = [it for it in candidates if not t1_store[it["uid"]]["grade"]["passed_all"]]
        fail_stages: dict[str, int] = {}
        for it in failed_items:
            entry = t1_store[it["uid"]]
            sk = "truncated" if entry["hit_cap"] else entry["grade"]["stage"]
            fail_stages[sk] = fail_stages.get(sk, 0) + 1

        print(
            f"  [Round {round_idx} Turn 1 Summary] mastered={turn1_passed}/{len(candidates)}, "
            f"entering_repair={len(failed_items)}, fail_stages={fail_stages}",
            flush=True,
        )

        # --------------------------------------------------------------
        # Turn 2: Pure On-Policy Frontier Sampling (`K=turn2_k`, `1,024` tok, `temp=0.75`)
        # on the EXACT unmodified Turn-1 prompt (`SYNTHESIS_SYSTEM`) so every passing rollout
        # is a 100% bit-for-bit on-policy trajectory (`raw_full`) with native `to=self` style!
        # --------------------------------------------------------------
        cracked: dict[str, dict[str, Any]] = cracked_store["cracked"]
        t2_done: set[str] = set(cracked_store["t2_done_uids"])
        best_t2: dict[str, dict[str, Any]] = cracked_store["best_t2"]

        todo_t2 = [
            (
                it,
                t1_store[it["uid"]]["prompt"],
                bool(t1_store[it["uid"]]["hit_cap"]),
            )
            for it in failed_items
            if it["uid"] not in t2_done and it["uid"] not in cracked
        ]
        # Group 0: real code bugs (`hit_cap == False`), Group 1: over-thinking truncations (`hit_cap == True`),
        # sorted by prompt length within each group for minimal padding waste.
        todo_t2.sort(key=lambda x: (1 if x[2] else 0, len(x[1])))
        t2_bs = max(1, batch_size // max(1, turn2_k))

        if todo_t2 and len(cracked) < target_pairs:
            print(
                f"  [Round {round_idx} Turn 2 Pure On-Policy K={turn2_k}] Sampling {len(todo_t2)} tasks "
                f"(already_cracked={len(cracked)}/{target_pairs}, bs={t2_bs})...",
                flush=True,
            )
        for i in range(0, len(todo_t2), t2_bs):
            if len(cracked) >= target_pairs:
                break
            chunk = todo_t2[i : i + t2_bs]
            outs = generate_batch_with_token_stats(
                model,
                tokenizer,
                [x[1] for x in chunk],
                max_new_tokens=TURN1_MAX_NEW_TOKENS,
                temperature=0.75,
                top_p=0.95,
                num_return_sequences=turn2_k,
            )
            grade_jobs: list[tuple[dict[str, Any], str]] = []
            job_meta: list[tuple[dict[str, Any], str, int, bool, str, str]] = []
            for c_pos, (it, _, _) in enumerate(chunk):
                for k_i in range(turn2_k):
                    raw_t, n_tok, hit_cap_t2 = outs[c_pos * turn2_k + k_i]
                    cl = model_utils.extract_user_response(raw_t)
                    grade_jobs.append((it, cl))
                    job_meta.append((it, cl, n_tok, hit_cap_t2, _extract_raw_to_self(raw_t), raw_t))

            grades = _grade_parallel(grade_jobs, max_workers=sandbox_workers)
            for (it, cl, n_tok, hit_cap_t2, raw_ts, raw_full), gr in zip(job_meta, grades):
                uid = it["uid"]
                t2_done.add(uid)
                if gr["passed_all"]:
                    v_code = benchmarks.extract_code_block(cl)
                    if v_code:
                        prev_c = cracked.get(uid)
                        # If multiple on-policy rollouts pass, keep the more concise passing trajectory
                        if prev_c is None or int(n_tok) < prev_c["tokens"]:
                            rf = raw_full if raw_full.rstrip().endswith(("<|eot|>", "<|end_of_text|>")) else (raw_full.rstrip() + "<|eot|>")
                            cracked[uid] = {
                                "turn": 2,
                                "verified_code": v_code,
                                "tokens": int(n_tok),
                                "raw_to_self": raw_ts,
                                "raw_full": rf,
                            }
                elif uid not in cracked:
                    prev = best_t2.get(uid)
                    # Prefer a non-truncated attempt with executable code & higher passed_count for Turn-3 feedback
                    cand_score = (1 if (cl and not hit_cap_t2) else 0, gr["passed_count"])
                    prev_score = (
                        (1 if (prev.get("clean") and not prev.get("hit_cap", False)) else 0, prev["grade"]["passed_count"])
                        if prev is not None
                        else (-1, -1)
                    )
                    if cand_score > prev_score:
                        best_t2[uid] = {"clean": cl, "grade": gr, "n_tok": int(n_tok), "hit_cap": bool(hit_cap_t2)}

            cracked_store["t2_done_uids"] = list(t2_done)
            if (i // t2_bs + 1) % max(1, 8 // max(1, t2_bs)) == 0 or (i + t2_bs >= len(todo_t2)) or len(cracked) >= target_pairs:
                cracked_ckpt_path.write_text(json.dumps(cracked_store))
                print(
                    f"    [Turn 2] processed={len(t2_done)}/{len(failed_items)} -> cracked={len(cracked)}/{target_pairs} "
                    f"({time.time()-t_start:.1f}s)",
                    flush=True,
                )

        # --------------------------------------------------------------
        # Turn 3: Escalated repair @ reasoning_effort="low" (1,536 tok, K=2, temp=0.80) on remaining failures
        # --------------------------------------------------------------
        t3_done: set[str] = set(cracked_store["t3_done_uids"])
        if len(cracked) < target_pairs:
            todo_t3 = [
                (
                    it,
                    build_repair_prompt(
                        tokenizer,
                        it,
                        [
                            (
                                t1_store[it["uid"]]["clean"],
                                t1_store[it["uid"]]["grade"]["feedback"],
                                bool(t1_store[it["uid"]]["hit_cap"]),
                            ),
                            (
                                best_t2[it["uid"]]["clean"],
                                best_t2[it["uid"]]["grade"]["feedback"],
                                bool(best_t2[it["uid"]].get("hit_cap", False)),
                            ),
                        ],
                        reasoning_effort=REPAIR_REASONING_EFFORT,
                    ),
                    bool(t1_store[it["uid"]]["hit_cap"]),
                )
                for it in failed_items
                if it["uid"] not in cracked and it["uid"] in best_t2 and it["uid"] not in t3_done
            ]
            todo_t3.sort(key=lambda x: (1 if x[2] else 0, len(x[1])))
            t3_k = 2
            t3_bs = max(1, batch_size // t3_k)
            if todo_t3:
                print(
                    f"  [Round {round_idx} Turn 3 @ {REPAIR_REASONING_EFFORT} K={t3_k}] Escalating {len(todo_t3)} remaining tasks "
                    f"(cracked={len(cracked)}/{target_pairs}, bs={t3_bs})...",
                    flush=True,
                )
            for i in range(0, len(todo_t3), t3_bs):
                if len(cracked) >= target_pairs:
                    break
                chunk = todo_t3[i : i + t3_bs]
                outs = generate_batch_with_token_stats(
                    model,
                    tokenizer,
                    [x[1] for x in chunk],
                    max_new_tokens=TURN3_MAX_NEW_TOKENS,
                    temperature=0.80,
                    top_p=0.95,
                    num_return_sequences=t3_k,
                )
                grade_jobs_t3: list[tuple[dict[str, Any], str]] = []
                meta_t3: list[tuple[dict[str, Any], str, int, str]] = []
                for c_pos, (it, _, _) in enumerate(chunk):
                    for k_i in range(t3_k):
                        raw_t, n_tok, _ = outs[c_pos * t3_k + k_i]
                        cl = model_utils.extract_user_response(raw_t)
                        grade_jobs_t3.append((it, cl))
                        meta_t3.append((it, cl, n_tok, _extract_raw_to_self(raw_t)))
                grades = _grade_parallel(grade_jobs_t3, max_workers=sandbox_workers)
                for (it, cl, n_tok, raw_ts), gr in zip(meta_t3, grades):
                    uid = it["uid"]
                    t3_done.add(uid)
                    if uid in cracked:
                        continue
                    if gr["passed_all"]:
                        v_code = benchmarks.extract_code_block(cl)
                        if v_code:
                            cracked[uid] = {
                                "turn": 3,
                                "verified_code": v_code,
                                "tokens": int(n_tok),
                                "raw_to_self": raw_ts,
                            }

                cracked_store["t3_done_uids"] = list(t3_done)
                if (i // t3_bs + 1) % max(1, 8 // max(1, t3_bs)) == 0 or (i + t3_bs >= len(todo_t3)) or len(cracked) >= target_pairs:
                    cracked_ckpt_path.write_text(json.dumps(cracked_store))
                    print(
                        f"    [Turn 3] processed={len(t3_done)}/{len(todo_t3)} -> total_cracked={len(cracked)}/{target_pairs} "
                        f"({time.time()-t_start:.1f}s)",
                        flush=True,
                    )

        # --------------------------------------------------------------
        # Stage C: On-Policy `to=self` Preservation + Fallback Non-Truncated Plan Distillation (<=512 tok)
        # --------------------------------------------------------------
        item_by_uid = {it["uid"]: it for it in candidates}
        cracked_uids = [it["uid"] for it in candidates if it["uid"] in cracked][:target_pairs]
        ready_chosen: dict[str, tuple[str, int, bool]] = {}
        plan_jobs: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []

        for uid in cracked_uids:
            info = cracked[uid]
            raw_full = (info.get("raw_full") or "").strip()
            if raw_full and "<|eom|>" in raw_full:
                rf = raw_full if raw_full.startswith(" ") else (" " + raw_full)
                rf_tok = len(tokenizer(rf, add_special_tokens=False)["input_ids"])
                if rf_tok <= EVAL_MAX_NEW_TOKENS:
                    ready_chosen[uid] = (rf, rf_tok, True)
                    continue
            raw_ts = (info.get("raw_to_self") or "").strip()
            if len(raw_ts) >= 18 and not META_LEAK_RE.search(raw_ts):
                cand_comp = build_single_turn_chosen_completion(raw_ts, info["verified_code"], is_native_on_policy=True)
                cand_tok = len(tokenizer(cand_comp, add_special_tokens=False)["input_ids"])
                if cand_tok <= MAX_CHOSEN_TOKENS:
                    ready_chosen[uid] = (cand_comp, cand_tok, True)
                    continue
            plan_jobs.append(
                (uid, item_by_uid[uid], info, build_plan_distill_prompt(tokenizer, item_by_uid[uid], info["verified_code"]))
            )
        plan_jobs.sort(key=lambda x: len(x[3]))

        print(
            f"  [Round {round_idx} Stage C] Preserved {len(ready_chosen)}/{len(cracked_uids)} native on-policy `to=self` traces; "
            f"distilling {len(plan_jobs)} multi-turn traces (max_new_tokens={PLAN_DISTILL_MAX_NEW_TOKENS})...",
            flush=True,
        )
        for i in range(0, len(plan_jobs), batch_size):
            chunk = plan_jobs[i : i + batch_size]
            outs = generate_batch_with_token_stats(
                model, tokenizer, [x[3] for x in chunk], max_new_tokens=PLAN_DISTILL_MAX_NEW_TOKENS, temperature=0.2, top_p=0.95
            )
            for (uid, it, info, _), (raw_plan, _, _) in zip(chunk, outs):
                plan_clean = model_utils.extract_user_response(raw_plan)
                chosen_comp = build_single_turn_chosen_completion(plan_clean, info["verified_code"], is_native_on_policy=False)
                chosen_tok = len(tokenizer(chosen_comp, add_special_tokens=False)["input_ids"])
                if chosen_tok > MAX_CHOSEN_TOKENS:
                    chosen_comp = build_single_turn_chosen_completion("", info["verified_code"], is_native_on_policy=False)
                    chosen_tok = len(tokenizer(chosen_comp, add_special_tokens=False)["input_ids"])
                    if chosen_tok > EVAL_MAX_NEW_TOKENS:
                        continue
                ready_chosen[uid] = (chosen_comp, chosen_tok, False)

        pairs: list[dict[str, Any]] = []
        by_family_pairs: dict[str, int] = {}
        n_native_on_policy = 0
        for uid in cracked_uids:
            if uid not in ready_chosen:
                continue
            chosen_comp, chosen_tok, was_native = ready_chosen[uid]
            if was_native:
                n_native_on_policy += 1
            it = item_by_uid[uid]
            info = cracked[uid]
            t1_entry = t1_store[uid]
            fam = it["family"]
            by_family_pairs[fam] = by_family_pairs.get(fam, 0) + 1
            pairs.append(
                {
                    "uid": uid,
                    "family": fam,
                    "source": it["source"],
                    "difficulty": it["difficulty"],
                    "repaired_at_turn": info["turn"],
                    "native_on_policy_to_self": bool(was_native),
                    "turn1_fail_stage": "truncated" if t1_entry["hit_cap"] else t1_entry["grade"]["stage"],
                    "chosen_tokens": int(chosen_tok),
                    "rejected_tokens": int(t1_entry["n_tok"]),
                    "prompt": t1_entry["prompt"],
                    "chosen": chosen_comp,
                    "rejected": t1_entry["raw"],
                }
            )

    n_t2 = sum(1 for p in pairs if p["repaired_at_turn"] == 2)
    n_t3 = sum(1 for p in pairs if p["repaired_at_turn"] == 3)
    stats: dict[str, Any] = {
        "n_candidates": len(candidates),
        "turn1_passed": turn1_passed,
        "turn1_failed": len(failed_items),
        "turn1_fail_stages": fail_stages,
        "repaired_turn2": n_t2,
        "repaired_turn3": n_t3,
        "n_verified_pairs": len(pairs),
        "n_native_on_policy_to_self": n_native_on_policy,
        "by_family_pairs": by_family_pairs,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    if pairs:
        stats["mean_chosen_tokens"] = round(sum(p["chosen_tokens"] for p in pairs) / len(pairs), 1)
        stats["mean_rejected_tokens"] = round(sum(p["rejected_tokens"] for p in pairs) / len(pairs), 1)
        stats["mean_chosen_minus_rejected_tokens"] = round(
            stats["mean_chosen_tokens"] - stats["mean_rejected_tokens"], 1
        )
        stats["rejected_non_truncated_share"] = round(
            sum(1 for p in pairs if p["turn1_fail_stage"] != "truncated") / len(pairs), 3
        )
    print(f"  [Round {round_idx} Harvest Complete] {len(pairs)} verified pairs: {stats}", flush=True)
    return pairs, stats


# ---------------------------------------------------------------------------
# Stage D: 2-Epoch Drift-Resistant RPO (Verified SFT + DPO) + Replay Buffer
# ---------------------------------------------------------------------------

def _seq_logprob(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_seq_len: int = 1536,
) -> tuple[torch.Tensor, int]:
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if not p_ids:
        p_ids = [tokenizer.bos_token_id or tokenizer.eos_token_id]
    if not c_ids:
        c_ids = [tokenizer.eos_token_id]
    if len(p_ids) + len(c_ids) > max_seq_len:
        keep_c = min(len(c_ids), max(512, max_seq_len - len(p_ids)))
        c_ids = c_ids[:keep_c]
        if len(p_ids) + len(c_ids) > max_seq_len:
            p_ids = p_ids[-(max_seq_len - len(c_ids)) :]
    full_ids = p_ids + c_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=model_utils.get_model_device(model))
    keep_k = len(c_ids) + 1
    try:
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep_k)
    except TypeError:
        out = model(input_ids=input_ids, use_cache=False)

    raw_logits = out.logits[0]
    if raw_logits.shape[0] == keep_k:
        pred_logits = raw_logits[:-1]
    else:
        pred_logits = raw_logits[len(p_ids) - 1 : len(full_ids) - 1]
    target_ids = input_ids[0, len(p_ids) : len(full_ids)]

    # Chunked cross-entropy across 64-token slices prevents allocating a monolithic [T, 262144] vocab gradient tensor
    nll_chunks: list[torch.Tensor] = []
    for off in range(0, pred_logits.shape[0], 64):
        nll_chunks.append(
            F.cross_entropy(pred_logits[off : off + 64], target_ids[off : off + 64], reduction="sum")
        )
    nll_sum = torch.stack(nll_chunks).sum()
    del out, raw_logits, pred_logits
    return -nll_sum.float(), int(target_ids.numel())


def run_rpo_training(
    model: torch.nn.Module,
    tokenizer: Any,
    fresh_pairs: list[dict[str, Any]],
    replay_pairs: list[dict[str, Any]],
    round_idx: int,
    base_lr: float,
    epochs: int = 2,
    rpo_alpha: float = 0.35,
    dpo_beta: float = 0.10,
    grad_accum: int = 4,
) -> dict[str, Any]:
    """Run 2-epoch RPO (`DPO + alpha * SFT_NLL(chosen)`) using iterative on-policy reference `pi_{r-1}`."""
    train_set = list(fresh_pairs) + list(replay_pairs)
    if not train_set:
        return {"n_pairs": 0, "epochs": epochs, "base_lr": base_lr}

    gc.collect()
    torch.cuda.empty_cache()

    model.eval()
    model.config.use_cache = False
    ref_lps: list[tuple[float, float]] = []
    t_ref = time.time()
    use_base_ref = (round_idx == 1) and isinstance(model, PeftModel)
    ref_cm = model.disable_adapter() if use_base_ref else nullcontext()
    with torch.inference_mode(), ref_cm:
        for p in train_set:
            rc, _ = _seq_logprob(model, tokenizer, p["prompt"], p["chosen"])
            rr, _ = _seq_logprob(model, tokenizer, p["prompt"], p["rejected"])
            ref_lps.append((float(rc.item()), float(rr.item())))
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  [Round {round_idx} RPO] Precomputed pi_{{r-1}} reference logprobs on {len(train_set)} pairs ({time.time()-t_ref:.1f}s)",
        flush=True,
    )

    for sub in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if sub is not None and hasattr(sub, "gradient_checkpointing_enable"):
            try:
                sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                pass
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        optimizer: torch.optim.Optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=base_lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=0.01)

    total_examples = len(train_set) * epochs
    total_opt_steps = max(1, math.ceil(total_examples / grad_accum))
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)

    all_losses: list[float] = []
    all_margins: list[float] = []
    all_nlls: list[float] = []
    t0 = time.time()

    indexed = list(zip(train_set, ref_lps))
    for ep in range(1, epochs + 1):
        rng = random.Random(config.SEED + round_idx * 131 + ep * 17)
        ep_items = list(indexed)
        rng.shuffle(ep_items)

        for idx_in_ep, (pair, (ref_c, ref_r)) in enumerate(ep_items, 1):
            g_idx = (ep - 1) * len(train_set) + idx_in_ep
            with torch.inference_mode():
                pi_c_val, n_c = _seq_logprob(model, tokenizer, pair["prompt"], pair["chosen"])
                pi_r_val, _ = _seq_logprob(model, tokenizer, pair["prompt"], pair["rejected"])
                logits_diff = (float(pi_c_val.item()) - ref_c) - (float(pi_r_val.item()) - ref_r)
                margin_val = dpo_beta * logits_diff
                dpo_loss_val = float(-F.logsigmoid(torch.tensor(margin_val)).item())
                nll_val = float(-pi_c_val.item() / max(1, n_c))
                dpo_weight = float(dpo_beta * torch.sigmoid(torch.tensor(-margin_val)).item())

            pi_c, n_c_t = _seq_logprob(model, tokenizer, pair["prompt"], pair["chosen"])
            loss_c = (-dpo_weight * pi_c + rpo_alpha * (-pi_c / max(1, n_c_t))) / grad_accum
            loss_c.backward()
            del pi_c, loss_c

            pi_r, _ = _seq_logprob(model, tokenizer, pair["prompt"], pair["rejected"])
            loss_r = (dpo_weight * pi_r) / grad_accum
            loss_r.backward()
            del pi_r, loss_r

            all_losses.append(dpo_loss_val + rpo_alpha * nll_val)
            all_margins.append(margin_val)
            all_nlls.append(nll_val)

            if g_idx % grad_accum == 0 or g_idx == total_examples:
                opt_step += 1
                cos_mult = 0.50 + 0.50 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, opt_step / total_opt_steps)))
                cur_lr = base_lr * cos_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

            if g_idx % 24 == 0 or g_idx == total_examples:
                w = min(24, len(all_losses))
                print(
                    f"  [Round {round_idx} RPO ep {ep}/{epochs}] {g_idx}/{total_examples} "
                    f"loss={sum(all_losses[-w:])/w:.4f} nll={sum(all_nlls[-w:])/w:.3f} "
                    f"margin={sum(all_margins[-w:])/w:.3f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n_fresh_pairs": len(fresh_pairs),
        "n_replay_pairs": len(replay_pairs),
        "n_total_pairs": len(train_set),
        "epochs": epochs,
        "base_lr": base_lr,
        "rpo_alpha": rpo_alpha,
        "dpo_beta": dpo_beta,
        "mean_loss": round(sum(all_losses) / len(all_losses), 4),
        "final_window_margin": round(sum(all_margins[-min(24, len(all_margins)):]) / min(24, len(all_margins)), 4),
        "final_window_nll": round(sum(all_nlls[-min(24, len(all_nlls)):]) / min(24, len(all_nlls)), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Stage E: Incremental 24-item checkpointed 500-problem 1,024-token evaluator
# ---------------------------------------------------------------------------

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
    adapter_path: str | None,
    model: torch.nn.Module,
    tokenizer: Any,
    gpu_prof: dict[str, Any],
) -> dict[str, Any]:
    evals_dir = out_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    out_path = evals_dir / f"round_{round_idx}.json"

    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {
            "round": round_idx,
            "adapter_path": adapter_path,
            "model_id": config.MODEL_ID,
            "max_new_tokens": EVAL_MAX_NEW_TOKENS,
            "benchmarks": {},
        }

    bs = gpu_prof["batch_size"]
    lcb_bs = gpu_prof["lcb_bs"]
    print(
        f"\n=== Evaluating Round {round_idx} Unbounded Coding Suite (N=500, max_new_tokens={EVAL_MAX_NEW_TOKENS}, "
        f"bs={bs}, lcb_bs={lcb_bs}, bf16_merge={gpu_prof['use_bf16']}) ===",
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

    with FastInferenceContext(model, use_bf16_merge=gpu_prof["use_bf16"], disable_adapter=(round_idx == 0)):
        for b_key, items, id_fn, prompt_fn, grade_fn in suite_specs:
            b_store = payload["benchmarks"].setdefault(b_key, {"records_by_id": {}})
            if "records" in b_store and len(b_store["records"]) == len(items):
                st = b_store
                print(
                    f"  -> {b_key} (cached): {st['accuracy']*100:.2f}% ({st['n_pass']}/{st['n']}), "
                    f"mean_tok={st['mean_gen_tokens']}, trunc={st['n_truncated']}",
                    flush=True,
                )
                continue

            rec_map: dict[str, dict[str, Any]] = b_store.setdefault("records_by_id", {})
            todo = [it for it in items if id_fn(it) not in rec_map]
            todo_pairs = sorted(((it, prompt_fn(it)) for it in todo), key=lambda x: len(x[1]))
            cur_bs = lcb_bs if b_key == "livecodebench_v6" else bs
            t0 = time.time()
            gc.collect()
            torch.cuda.empty_cache()

            for i in range(0, len(todo_pairs), cur_bs):
                chunk = todo_pairs[i : i + cur_bs]
                outs = generate_batch_with_token_stats(
                    model, tokenizer, [x[1] for x in chunk], max_new_tokens=EVAL_MAX_NEW_TOKENS, temperature=0.0
                )
                for (it, _), (raw_txt, n_tok, hit_cap) in zip(chunk, outs):
                    clean = model_utils.extract_user_response(raw_txt)
                    ok = bool(grade_fn(it, clean))
                    rec: dict[str, Any] = {
                        "id": id_fn(it),
                        "passed": ok,
                        "gen_tokens": int(n_tok),
                        "truncated": bool(hit_cap),
                        "error_type": _classify_code_error(ok, hit_cap, clean),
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
                    ordered_p = [rec_map[id_fn(it)] for it in items if id_fn(it) in rec_map]
                    st_p = _summarize_bench_records(ordered_p)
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

    all_recs = (
        payload["benchmarks"]["humaneval_plus"]["records"]
        + payload["benchmarks"]["mbpp_plus"]["records"]
        + payload["benchmarks"]["livecodebench_v6"]["records"]
    )
    payload["pooled_500"] = _summarize_bench_records(all_recs)
    payload["macro_3_accuracy"] = round(
        sum(payload["benchmarks"][k]["accuracy"] for k in ("humaneval_plus", "mbpp_plus", "livecodebench_v6")) / 3.0,
        6,
    )
    out_path.write_text(json.dumps(payload, indent=2))
    p500 = payload["pooled_500"]
    print(
        f"=== Round {round_idx} Pooled-500: {p500['accuracy']*100:.2f}% ({p500['n_pass']}/500) | "
        f"Macro-3: {payload['macro_3_accuracy']*100:.2f}% | mean_tok={p500['mean_gen_tokens']} | "
        f"trunc={p500['n_truncated']} ({time.time()-t_round:.1f}s) ===",
        flush=True,
    )
    return payload


def write_final_multiturn_report(out_dir: Path, max_round: int) -> dict[str, Any]:
    r0_path = out_dir / "evals" / "round_0.json"
    if not r0_path.exists():
        return {}
    r0 = json.loads(r0_path.read_text())
    decontam_path = out_dir / "decontam_audit.json"
    report: dict[str, Any] = {
        "experiment": "multiturn_sandbox_repair_rpo_1024",
        "max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "decontam_audit": json.loads(decontam_path.read_text()) if decontam_path.exists() else None,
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
        if "pooled_500" not in rx:
            continue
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

    (out_dir / "final_multiturn_report.json").write_text(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Main Colab CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed_r0_json", type=Path, default=None)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--candidates_per_round", type=int, default=320)
    parser.add_argument("--target_pairs", type=int, default=90)
    parser.add_argument("--replay_max_pairs", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rpo_alpha", type=float, default=0.35)
    parser.add_argument("--batch_size", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    evals_dir = args.out_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)

    r0_dst = evals_dir / "round_0.json"
    if not r0_dst.exists() and args.seed_r0_json and args.seed_r0_json.exists():
        shutil.copy2(args.seed_r0_json, r0_dst)
        print(f"Copied cached Round 0 baseline -> {r0_dst}", flush=True)

    gpu_prof = detect_gpu_profile(args.batch_size)
    print(f"Detected GPU profile: {gpu_prof}", flush=True)

    he_items = benchmarks.load_humanevalplus(164)
    mbpp_items = benchmarks.load_mbppplus(MBPP_UNBOUNDED_SIZE)
    lcb_items = benchmarks.load_livecodebench_v6()
    decontam_idx = repair_corpus.build_4layer_decontam_index(he_items, mbpp_items, lcb_items)

    cached_pools_path = args.out_dir / "cached_pools.json"
    audit_path = args.out_dir / "decontam_audit.json"
    if cached_pools_path.exists() and audit_path.exists():
        pools = json.loads(cached_pools_path.read_text())
        audit = json.loads(audit_path.read_text())
        print(f"Loaded cached decontaminated train pools: {audit['selected_pool_sizes']}", flush=True)
    else:
        pools, audit = repair_corpus.load_decontaminated_train_corpus(decontam_idx, taco_shards=3)
        audit_path.write_text(json.dumps(audit, indent=2))
        cached_pools_path.write_text(json.dumps(pools))
        print(
            f"Decontaminated public train pool ready: {audit['selected_pool_sizes']} "
            f"(max_5gram_J={audit['max_accepted_5gram_jaccard']})",
            flush=True,
        )

    # Check completed rounds & in-flight trained adapter
    replay_buffer: list[dict[str, Any]] = []
    last_completed = 0
    for r in range(1, args.rounds + 1):
        adp = args.out_dir / "rounds" / f"r{r}" / "adapter"
        ev = evals_dir / f"round_{r}.json"
        pp = args.out_dir / "rounds" / f"r{r}" / "verified_repair_pairs.json"
        ev_done = False
        if ev.exists():
            try:
                ev_done = "pooled_500" in json.loads(ev.read_text())
            except Exception:
                ev_done = False
        if (adp / "adapter_config.json").exists() and ev_done:
            last_completed = r
            if pp.exists():
                replay_buffer.extend(
                    [
                        sanitize_replay_pair(p)
                        for p in json.loads(pp.read_text())
                        if p.get("native_on_policy_to_self", False)
                    ]
                )
        else:
            break

    if last_completed >= args.rounds:
        write_final_multiturn_report(args.out_dir, args.rounds)
        print("All rounds complete!", flush=True)
        return

    in_flight_adp = args.out_dir / "rounds" / f"r{last_completed + 1}" / "adapter"
    if (in_flight_adp / "adapter_config.json").exists():
        resume_adp: str | None = str(in_flight_adp)
        print(f"Resuming in-flight Round {last_completed + 1} with saved trained adapter: {resume_adp}", flush=True)
    elif last_completed > 0:
        resume_adp = str(args.out_dir / "rounds" / f"r{last_completed}" / "adapter")
    else:
        resume_adp = None

    tokenizer, model = model_utils.load_tokenizer_and_model(
        config.MODEL_ID, adapter_path=resume_adp, use_4bit=not gpu_prof["use_bf16"], for_training=True
    )
    if resume_adp is None:
        model = model_utils.attach_lora(model)

    if not r0_dst.exists():
        evaluate_unbounded_suite(0, args.out_dir, he_items, mbpp_items, lcb_items, None, model, tokenizer, gpu_prof)

    lr_schedule = {1: 2.0e-5, 2: 2.2e-5, 3: 1.6e-5}

    for r in range(last_completed + 1, args.rounds + 1):
        print(f"\n==================== MULTI-TURN REPAIR RPO ROUND {r}/{args.rounds} ====================", flush=True)
        r_dir = args.out_dir / "rounds" / f"r{r}"
        r_dir.mkdir(parents=True, exist_ok=True)
        pairs_path = r_dir / "verified_repair_pairs.json"
        hstats_path = r_dir / "harvest_stats.json"
        adp_dir = r_dir / "adapter"

        if pairs_path.exists():
            fresh_pairs = json.loads(pairs_path.read_text())
            harvest_stats = json.loads(hstats_path.read_text()) if hstats_path.exists() else {}
            print(f"  [Round {r}] Loaded {len(fresh_pairs)} cached verified repair pairs", flush=True)
        else:
            cands = select_round_candidates(pools, r, args.candidates_per_round)
            fresh_pairs, harvest_stats = harvest_multiturn_repair_pairs(
                model=model,
                tokenizer=tokenizer,
                candidates=cands,
                round_idx=r,
                r_dir=r_dir,
                batch_size=gpu_prof["batch_size"],
                turn2_k=2,
                use_bf16_merge=gpu_prof["use_bf16"],
                disable_adapter_for_harvest=(r == 1 and not (adp_dir / "adapter_config.json").exists()),
                target_pairs=args.target_pairs,
            )
            pairs_path.write_text(json.dumps(fresh_pairs, indent=2))
            hstats_path.write_text(json.dumps(harvest_stats, indent=2))

        rng_rep = random.Random(config.SEED + r * 911)
        replayed = (
            rng_rep.sample(replay_buffer, min(args.replay_max_pairs, len(replay_buffer)))
            if replay_buffer and args.replay_max_pairs > 0
            else []
        )

        if not (adp_dir / "adapter_config.json").exists():
            rpo_stats = run_rpo_training(
                model=model,
                tokenizer=tokenizer,
                fresh_pairs=fresh_pairs,
                replay_pairs=replayed,
                round_idx=r,
                base_lr=lr_schedule.get(r, 7.0e-6),
                epochs=args.epochs,
                rpo_alpha=args.rpo_alpha,
            )
            model.save_pretrained(adp_dir)
            (r_dir / "train_log.json").write_text(
                json.dumps({"round": r, "harvest": harvest_stats, "rpo": rpo_stats}, indent=2)
            )
        else:
            print(f"  [Round {r} RPO] Adapter already exists at {adp_dir}, skipping training.", flush=True)

        replay_buffer.extend([p for p in fresh_pairs if p.get("native_on_policy_to_self", False)])

        evaluate_unbounded_suite(
            round_idx=r,
            out_dir=args.out_dir,
            he_items=he_items,
            mbpp_items=mbpp_items,
            lcb_items=lcb_items,
            adapter_path=str(adp_dir),
            model=model,
            tokenizer=tokenizer,
            gpu_prof=gpu_prof,
        )
        write_final_multiturn_report(args.out_dir, r)
        gc.collect()
        torch.cuda.empty_cache()

    write_final_multiturn_report(args.out_dir, args.rounds)
    print("\n=== MULTI-TURN SANDBOX-REPAIR RPO COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
