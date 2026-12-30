"""Self-Play Verifiable RSI loop (Rounds 1..4) on Meta's Muse Glimmer 1.5 (30B).

Zero human training labels, zero teacher model, 100% Python-sandbox verified:
  1. Self-Propose: policy pi_r invents new Python execution puzzles (for Deduction + Abduction)
     and algorithmic coding problems (for Synthesis), conditioned on its own previous round's frontier.
  2. Sandbox Validate: isolated subprocess checks safety, determinism, and reference correctness.
  3. Frontier Calibrate: pi_r samples K=6 rollouts per valid task and keeps ONLY frontier tasks
     with 1 <= pass <= 4 (dropping trivial 5-6/6 and impossible 0/6).
  4. Probe-Guided Search Rescue (optional, search-only): on 0/6 hard tasks, sample extra partial
     rollouts, score with the frozen Layer 47 probe from Post #4, finish top candidates, and keep
     ONLY sandbox-verified passing solutions (never using probe score as training reward).
  5. Verified DPO+RPO Update: train pi_{r+1} on (verified_pass > verified_fail) pairs using
     QLoRA + PagedAdamW8bit + KL anchor to pi_0 (via adapter disable).
  6. Public Benchmark Evaluation: immediately evaluate pi_{r+1} on CRUXEval-O, CRUXEval-I,
     MBPP+, and MATH-500 (and HumanEval+ on final round).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F

import benchmarks
import config
import model_utils
import sandbox
from importlib import import_module

eval_round_mod = import_module("01_eval_round")

SEED_PROGRAMS = [
    {
        "code": "def f(nums):\n    out = []\n    for i, x in enumerate(nums):\n        if (i + x) % 2 == 0:\n            out.append(x * 2)\n        else:\n            out.append(x - i)\n    return out[::-1]",
        "input": "[3, 1, 4, 1, 5]",
    },
    {
        "code": "def f(s, k):\n    res = ''\n    for i, ch in enumerate(s):\n        if i % k == 0:\n            res = ch + res\n        else:\n            res = res + ch\n    return res",
        "input": "'abcdefg', 2",
    },
    {
        "code": "def f(n):\n    a, b = 1, 2\n    for i in range(n):\n        a, b = b, (a + b) % 7\n    return a * 10 + b",
        "input": "6",
    },
]

SEED_SYNTHESIS = [
    {
        "prompt": "Write a function `longest_alternating(nums: list[int]) -> int` that returns the length of the longest contiguous subarray where adjacent elements strictly alternate in parity (odd/even).",
    },
    {
        "prompt": "Write a function `compress_runs(s: str) -> str` that replaces every maximal run of identical characters of length >= 2 with `<char><count>`, leaving single characters unchanged.",
    },
]


def _hash_str(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:16]


def _parse_proposed_program(raw_text: str) -> tuple[str, str] | None:
    clean = model_utils.extract_user_response(raw_text)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    code = blocks[0].strip()
    if "def f(" not in code:
        return None
    m_in = re.search(r"INPUT\s*:\s*(.+)", clean)
    if not m_in:
        return None
    inp = m_in.group(1).strip().strip("`")
    return code, inp


def _parse_proposed_synthesis(raw_text: str) -> tuple[str, str, list[str]] | None:
    clean = model_utils.extract_user_response(raw_text)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    m_prob = re.search(r"PROBLEM\s*:\s*(.+?)(?=```)", clean, flags=re.DOTALL | re.IGNORECASE)
    if m_prob:
        prob = m_prob.group(1).strip()
    else:
        first_fence = clean.find("```")
        prob = clean[:first_fence].strip() if first_fence > 20 else ""

    # First code block is the reference implementation (strip any stray assert lines)
    first_lines = blocks[0].strip().splitlines()
    ref_lines = [ln for ln in first_lines if not ln.lstrip().startswith("assert ")]
    ref_code = "\n".join(ref_lines).strip()

    # Extract test call expressions from TEST_CALLS: section, second code block, or stray assert lines
    call_lines: list[str] = []
    m_calls = re.search(r"TEST_CALLS\s*:\s*(.+)", clean, flags=re.DOTALL | re.IGNORECASE)
    if m_calls:
        tail = re.sub(r"```(?:python)?|```", "", m_calls.group(1))
        call_lines.extend([ln.strip() for ln in tail.splitlines() if ln.strip()])
    if len(blocks) >= 2:
        call_lines.extend([ln.strip() for ln in blocks[-1].strip().splitlines() if ln.strip()])
    # Also include any assert lines embedded inside block 0
    call_lines.extend([ln.strip() for ln in first_lines if ln.lstrip().startswith("assert ")])

    if len(prob) < 20 or "def " not in ref_code or not call_lines:
        return None
    return prob, ref_code, call_lines


def propose_tasks(
    model: torch.nn.Module,
    tokenizer: Any,
    round_idx: int,
    seed_programs: list[dict],
    seed_synth: list[dict],
    seen_hashes: set[str],
    n_program_candidates: int,
    n_synth_candidates: int,
    batch_size: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Have pi_r propose and sandbox-validate brand-new Deduction/Abduction programs and Synthesis tasks.

    Also returns `proposer_records` (every prompt, raw completion, validity, and linked task_id) so
    --coevolve_proposer can train the proposer via frontier-hit DPO.
    """
    rng = random.Random(config.SEED + round_idx * 101)
    model.config.use_cache = True
    model.eval()
    proposer_records: list[dict] = []

    # 1. Propose deterministic programs (each valid program yields 1 Deduction + 1 Abduction task)
    prog_prompts = []
    for _ in range(n_program_candidates):
        chosen = rng.sample(seed_programs, min(3, len(seed_programs)))
        prog_prompts.append(model_utils.format_proposer_program_prompt(tokenizer, chosen, round_idx))

    prog_raw = []
    for i in range(0, len(prog_prompts), batch_size):
        prog_raw.extend(
            model_utils.generate_batch(
                model,
                tokenizer,
                prog_prompts[i : i + batch_size],
                max_new_tokens=config.PROPOSE_MAX_NEW_TOKENS,
                temperature=config.PROPOSE_TEMPERATURE,
                top_p=0.95,
            )
        )

    valid_programs: list[dict] = []
    for p_prompt, raw in zip(prog_prompts, prog_raw):
        parsed = _parse_proposed_program(raw)
        if not parsed:
            proposer_records.append({"kind": "program", "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
            continue
        code, inp = parsed
        h = _hash_str(code + "|" + inp)
        if h in seen_hashes:
            proposer_records.append({"kind": "program", "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})
            continue
        ok, out_repr, _ = sandbox.validate_proposed_function(code, "f", inp)
        if ok and out_repr is not None:
            seen_hashes.add(h)
            valid_programs.append({"id": h, "code": code, "input": inp, "output": out_repr})
            proposer_records.append({"kind": "program", "prompt": p_prompt, "completion": raw, "valid": True, "task_id": h})
        else:
            proposer_records.append({"kind": "program", "prompt": p_prompt, "completion": raw, "valid": False, "task_id": None})

    # 2. Propose algorithmic synthesis tasks (sandbox executes ref_code on TEST_CALLS to auto-build asserts!)
    synth_prompts = []
    for _ in range(n_synth_candidates):
        chosen = rng.sample(seed_synth, min(2, len(seed_synth)))
        synth_prompts.append(model_utils.format_proposer_synthesis_prompt(tokenizer, chosen, round_idx))

    synth_raw = []
    for i in range(0, len(synth_prompts), batch_size):
        synth_raw.extend(
            model_utils.generate_batch(
                model,
                tokenizer,
                synth_prompts[i : i + batch_size],
                max_new_tokens=640,
                temperature=config.PROPOSE_TEMPERATURE,
                top_p=0.95,
            )
        )

    valid_synth: list[dict] = []
    for s_prompt, raw in zip(synth_prompts, synth_raw):
        parsed = _parse_proposed_synthesis(raw)
        if not parsed:
            proposer_records.append({"kind": "synthesis", "prompt": s_prompt, "completion": raw, "valid": False, "task_id": None})
            continue
        prob, ref_code, call_lines = parsed
        h = _hash_str(prob)
        if h in seen_hashes:
            proposer_records.append({"kind": "synthesis", "prompt": s_prompt, "completion": raw, "valid": False, "task_id": None})
            continue
        ok_s, test_lines, _ = sandbox.build_verified_synthesis_tests(ref_code, call_lines)
        if ok_s and len(test_lines) >= 3:
            seen_hashes.add(h)
            valid_synth.append(
                {
                    "id": h,
                    "prompt": prob,
                    "ref_code": ref_code,
                    "test": "\n".join(test_lines),
                    "test_list": test_lines,
                }
            )
            proposer_records.append({"kind": "synthesis", "prompt": s_prompt, "completion": raw, "valid": True, "task_id": h})
        else:
            proposer_records.append({"kind": "synthesis", "prompt": s_prompt, "completion": raw, "valid": False, "task_id": None})

    print(
        f"  [Round {round_idx} Propose] valid_programs={len(valid_programs)}/{n_program_candidates}, "
        f"valid_synth={len(valid_synth)}/{n_synth_candidates}",
        flush=True,
    )
    return valid_programs, valid_synth, proposer_records


def build_proposer_dpo_pairs(
    proposer_records: list[dict],
    frontier_tasks: list[dict],
    round_idx: int,
    max_pairs: int = 16,
) -> tuple[list[dict], dict[str, Any]]:
    """Build Proposer Co-Evolution DPO pairs: prefer proposals that hit the solver's frontier over
    proposals that were invalid, trivial (4/4), or impossible (0/4 unrescued)."""
    frontier_prog_ids = {t["id"][4:] for t in frontier_tasks if t["type"] in ("deduction", "abduction")}
    frontier_synth_ids = {t["id"][4:] for t in frontier_tasks if t["type"] == "synthesis"}

    rng = random.Random(config.SEED + round_idx * 193)
    pairs: list[dict] = []
    stats = {
        "program_total": 0,
        "program_valid": 0,
        "program_frontier": 0,
        "synthesis_total": 0,
        "synthesis_valid": 0,
        "synthesis_frontier": 0,
        "n_proposer_pairs": 0,
    }

    for kind, f_ids in [("program", frontier_prog_ids), ("synthesis", frontier_synth_ids)]:
        recs = [r for r in proposer_records if r["kind"] == kind]
        stats[f"{kind}_total"] = len(recs)
        stats[f"{kind}_valid"] = sum(1 for r in recs if r["valid"])
        chosen_recs = [r for r in recs if r["valid"] and r["task_id"] in f_ids]
        rejected_recs = [r for r in recs if not (r["valid"] and r["task_id"] in f_ids)]
        stats[f"{kind}_frontier"] = len(chosen_recs)

        if not chosen_recs or not rejected_recs:
            continue
        rng.shuffle(chosen_recs)
        # Prefer pairing against valid-but-non-frontier (trivial/too-hard) first, then invalid
        valid_rej = [r for r in rejected_recs if r["valid"]]
        invalid_rej = [r for r in rejected_recs if not r["valid"]]
        rng.shuffle(valid_rej)
        rng.shuffle(invalid_rej)
        ordered_rej = valid_rej + invalid_rej

        for idx, ch in enumerate(chosen_recs):
            rej = ordered_rej[idx % len(ordered_rej)]
            pairs.append(
                {
                    "task_id": f"prop_{kind}_{ch['task_id']}",
                    "type": f"proposer_{kind}",
                    "prompt": ch["prompt"],
                    "chosen": ch["completion"],
                    "rejected": rej["completion"],
                }
            )

    rng.shuffle(pairs)
    pairs = pairs[:max_pairs]
    stats["n_proposer_pairs"] = len(pairs)
    print(
        f"  [Round {round_idx} Proposer Co-Evolution] "
        f"prog_frontier={stats['program_frontier']}/{stats['program_total']}, "
        f"synth_frontier={stats['synthesis_frontier']}/{stats['synthesis_total']}, "
        f"proposer_dpo_pairs={len(pairs)}",
        flush=True,
    )
    return pairs, stats


def calibrate_frontier_and_build_pairs(
    model: torch.nn.Module,
    tokenizer: Any,
    round_idx: int,
    valid_programs: list[dict],
    valid_synth: list[dict],
    probe_artifact: dict[str, Any] | None,
    batch_size: int,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """Sample K=6 rollouts per proposed task, keep ONLY frontier tasks (1..4 passes), and build DPO pairs."""
    model.config.use_cache = True
    model.eval()

    # Build unified task list: Deduction + Abduction from valid_programs, Synthesis from valid_synth
    tasks: list[dict] = []
    for p in valid_programs:
        tasks.append(
            {
                "id": f"ded_{p['id']}",
                "type": "deduction",
                "code": p["code"],
                "input": p["input"],
                "output": p["output"],
                "prompt_text": model_utils.format_deduction_prompt(tokenizer, p["code"], p["input"]),
            }
        )
        tasks.append(
            {
                "id": f"abd_{p['id']}",
                "type": "abduction",
                "code": p["code"],
                "input": p["input"],
                "output": p["output"],
                "prompt_text": model_utils.format_abduction_prompt(tokenizer, p["code"], p["output"]),
            }
        )
    for s in valid_synth:
        tasks.append(
            {
                "id": f"syn_{s['id']}",
                "type": "synthesis",
                "prompt": s["prompt"],
                "test": s["test"],
                "test_list": s["test_list"],
                "prompt_text": model_utils.format_mbpp_prompt(tokenizer, s["prompt"], s["test_list"]),
            }
        )

    def _grade(task: dict, raw_completion: str) -> bool:
        clean = model_utils.extract_user_response(raw_completion)
        if task["type"] == "deduction":
            return benchmarks.grade_cruxeval_o(task, clean)
        if task["type"] == "abduction":
            return benchmarks.grade_cruxeval_i(task, clean)
        return benchmarks.grade_mbppplus(task, clean)

    k = config.SOLVER_ROLLOUTS_PER_TASK
    gen_bs = max(1, batch_size // k)  # Keep effective batch size (gen_bs * k) <= batch_size to prevent L4 OOM
    torch.cuda.empty_cache()
    frontier_tasks: list[dict] = []
    dpo_pairs: list[dict] = []
    hard_zero_tasks: list[dict] = []
    stats = {
        "total_tasks": len(tasks),
        "n_trivial": 0,
        "n_frontier": 0,
        "n_zero": 0,
        "n_probe_rescued": 0,
        "by_type_frontier": {"deduction": 0, "abduction": 0, "synthesis": 0},
    }

    t0 = time.time()
    for idx in range(0, len(tasks), gen_bs):
        chunk = tasks[idx : idx + gen_bs]
        prompts = [t["prompt_text"] for t in chunk]
        outs = model_utils.generate_batch(
            model,
            tokenizer,
            prompts,
            max_new_tokens=config.SOLVE_MAX_NEW_TOKENS,
            temperature=config.SOLVE_TEMPERATURE,
            top_p=config.SOLVE_TOP_P,
            num_return_sequences=k,
        )
        for j, task in enumerate(chunk):
            rollouts = outs[j * k : (j + 1) * k]
            passed = [r for r in rollouts if _grade(task, r)]
            failed = [r for r in rollouts if not _grade(task, r)]
            n_pass = len(passed)
            if config.FRONTIER_MIN_PASS <= n_pass <= config.FRONTIER_MAX_PASS:
                stats["n_frontier"] += 1
                stats["by_type_frontier"][task["type"]] += 1
                frontier_tasks.append({**{kk: vv for kk, vv in task.items() if kk != "prompt_text"}, "n_pass": n_pass, "k": k})
                # Pick concise passing rollout vs plausible failing rollout
                chosen = min(passed, key=len)
                rejected = max(failed, key=len)
                dpo_pairs.append(
                    {
                        "task_id": task["id"],
                        "type": task["type"],
                        "prompt": task["prompt_text"],
                        "chosen": chosen,
                        "rejected": rejected,
                        "n_pass": n_pass,
                    }
                )
            elif n_pass > config.FRONTIER_MAX_PASS:
                stats["n_trivial"] += 1
            else:
                stats["n_zero"] += 1
                hard_zero_tasks.append((task, failed))

        done = min(idx + gen_bs, len(tasks))
        if done % 24 == 0 or done == len(tasks):
            print(
                f"  [Round {round_idx} Calibrate] {done}/{len(tasks)} tasks "
                f"(frontier={stats['n_frontier']}, trivial={stats['n_trivial']}, zero={stats['n_zero']}, {time.time()-t0:.1f}s)",
                flush=True,
            )

    # Optional probe-guided search rescue on 0/6 hard tasks (probe ONLY selects search branches; sandbox verifies!)
    if probe_artifact is not None and hard_zero_tasks:
        candidates_to_rescue = hard_zero_tasks[: config.PROBE_RESCUE_MAX_TASKS]
        for task, prev_failed in candidates_to_rescue:
            # Generate partial rollouts (256 tokens), score with frozen Layer 47 probe, finish top-2
            partials = model_utils.generate_batch(
                model,
                tokenizer,
                [task["prompt_text"]],
                max_new_tokens=256,
                temperature=0.9,
                top_p=0.95,
                num_return_sequences=config.PROBE_RESCUE_ROLLOUTS,
            )
            scored = []
            for p_txt in partials:
                # If already completed in <=256 tokens, grade directly too
                s_val = model_utils.score_with_layer_probe(model, tokenizer, task["prompt_text"], p_txt, probe_artifact)
                scored.append((s_val, p_txt))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_partials = [x[1] for x in scored[:2]]
            # Continue the top-2 partial rollouts to completion
            rescued_pass = None
            for p_txt in top_partials:
                if _grade(task, p_txt):
                    rescued_pass = p_txt
                    break
                cont = model_utils.generate_batch(
                    model,
                    tokenizer,
                    [task["prompt_text"] + p_txt],
                    max_new_tokens=config.SOLVE_MAX_NEW_TOKENS - 256,
                    temperature=0.7,
                    top_p=0.95,
                    num_return_sequences=1,
                )[0]
                full_r = p_txt + cont
                if _grade(task, full_r):
                    rescued_pass = full_r
                    break
            if rescued_pass is not None and prev_failed:
                stats["n_probe_rescued"] += 1
                stats["n_frontier"] += 1
                stats["by_type_frontier"][task["type"]] += 1
                frontier_tasks.append({**{kk: vv for kk, vv in task.items() if kk != "prompt_text"}, "n_pass": 1, "k": k + config.PROBE_RESCUE_ROLLOUTS, "probe_rescued": True})
                dpo_pairs.append(
                    {
                        "task_id": task["id"],
                        "type": task["type"],
                        "prompt": task["prompt_text"],
                        "chosen": rescued_pass,
                        "rejected": prev_failed[0],
                        "n_pass": 1,
                        "probe_rescued": True,
                    }
                )

    print(
        f"  [Round {round_idx} Frontier Summary] frontier={stats['n_frontier']} "
        f"(probe_rescued={stats['n_probe_rescued']}), pairs={len(dpo_pairs)}, by_type={stats['by_type_frontier']}",
        flush=True,
    )
    return frontier_tasks, dpo_pairs, stats


def _seq_logprob(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_seq_len: int = 896,
) -> tuple[torch.Tensor, int]:
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if not c_ids:
        c_ids = [tokenizer.eos_token_id]
    if len(p_ids) + len(c_ids) > max_seq_len:
        keep_c = min(len(c_ids), max(256, max_seq_len - len(p_ids)))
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
    # Negative cross_entropy in native bf16 avoids a ~400 MB (T, 262k) float32 allocation on L4
    nll_sum = F.cross_entropy(logits[start:end], target_ids, reduction="sum")
    return -nll_sum.float(), int(target_ids.numel())


def run_verified_dpo_update(
    model: torch.nn.Module,
    tokenizer: Any,
    pairs: list[dict],
    round_idx: int,
) -> dict[str, Any]:
    """Memory-exact split-backward DPO + 0.15*NLL(chosen) anchored to base pi_0 reference via disable_adapter()."""
    rng = random.Random(config.SEED + round_idx * 37)
    train_pairs = list(pairs)
    rng.shuffle(train_pairs)
    train_pairs = train_pairs[: config.DPO_MAX_PAIRS_PER_ROUND]
    if not train_pairs:
        return {"n_pairs": 0, "mean_loss": None}

    gc.collect()
    torch.cuda.empty_cache()

    # 1. Precompute base-model (pi_0) reference log-probs with adapter disabled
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

    # 2. Train LoRA with PagedAdamW8bit using exact split backward (chosen graph and rejected graph never coexist)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=config.DPO_LR, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)

    losses: list[float] = []
    margins: list[float] = []
    t0 = time.time()
    for step, (pair, (ref_c, ref_r)) in enumerate(zip(train_pairs, ref_lps), 1):
        with torch.inference_mode():
            pi_c_val, n_c = _seq_logprob(model, tokenizer, pair["prompt"], pair["chosen"])
            pi_r_val, _ = _seq_logprob(model, tokenizer, pair["prompt"], pair["rejected"])
            logits_diff = (float(pi_c_val.item()) - ref_c) - (float(pi_r_val.item()) - ref_r)
            # Exact gradient coefficient: d(-log sigmoid(beta * diff)) / d(diff) = -beta * sigmoid(-beta * diff)
            margin_val = config.DPO_BETA * logits_diff
            dpo_loss_val = float(-F.logsigmoid(torch.tensor(margin_val)).item())
            nll_val = float(-pi_c_val.item() / max(1, n_c))
            dpo_weight = float(config.DPO_BETA * torch.sigmoid(torch.tensor(-margin_val)).item())

        # Backward pass 1: chosen alone
        pi_c, n_c_t = _seq_logprob(model, tokenizer, pair["prompt"], pair["chosen"])
        loss_c = (-dpo_weight * pi_c + 0.15 * (-pi_c / max(1, n_c_t))) / config.DPO_GRAD_ACCUM
        loss_c.backward()
        del pi_c, loss_c

        # Backward pass 2: rejected alone
        pi_r, _ = _seq_logprob(model, tokenizer, pair["prompt"], pair["rejected"])
        loss_r = (dpo_weight * pi_r) / config.DPO_GRAD_ACCUM
        loss_r.backward()
        del pi_r, loss_r

        losses.append(dpo_loss_val + 0.15 * nll_val)
        margins.append(margin_val)

        if step % config.DPO_GRAD_ACCUM == 0 or step == len(train_pairs):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        if step % 8 == 0 or step == len(train_pairs):
            print(
                f"  [Round {round_idx} DPO] step {step}/{len(train_pairs)} "
                f"loss={sum(losses[-8:])/len(losses[-8:]):.4f} "
                f"margin={sum(margins[-8:])/len(margins[-8:]):.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "n_pairs": len(train_pairs),
        "mean_loss": sum(losses) / len(losses),
        "mean_margin": sum(margins) / len(margins),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=config.DEFAULT_WORK_DIR)
    parser.add_argument("--rounds", type=int, default=config.NUM_RSI_ROUNDS)
    parser.add_argument("--probe_path", type=Path, default=None)
    parser.add_argument("--n_prog_candidates", type=int, default=24)
    parser.add_argument("--n_synth_candidates", type=int, default=24)
    parser.add_argument("--coevolve_proposer", action="store_true", help="Train proposer via frontier-hit DPO alongside solver")
    parser.add_argument("--proposer_dpo_max_pairs", type=int, default=16)
    parser.add_argument("--include_r0_humaneval", action="store_true", help="Ensure Round 0 baseline also evaluates HumanEval+")
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    probe_artifact = None
    if args.probe_path is not None and args.probe_path.exists():
        probe_artifact = torch.load(args.probe_path, map_location="cpu", weights_only=False)
        print(f"Loaded frozen Layer {probe_artifact['best_layer']} probe for search-only rescue.", flush=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 24.0
    batch_size = args.batch_size or (16 if vram_gb >= 38.0 else 8)

    # Check if Round 0 baseline eval is complete; if not, run/resume it first!
    r0_eval = args.out_dir / "evals" / "round_0.json"
    r0_data = json.loads(r0_eval.read_text()) if r0_eval.exists() else {}
    r0_complete = "macro_4_accuracy" in r0_data and (
        not args.include_r0_humaneval or "humaneval_plus" in r0_data.get("benchmarks", {})
    )
    if not r0_complete:
        print("Round 0 baseline incomplete — running/resuming Round 0 evaluation first...", flush=True)
        eval_round_mod.evaluate_checkpoint(
            round_idx=0,
            out_dir=args.out_dir,
            adapter_path=None,
            batch_size=batch_size,
            include_humaneval=args.include_r0_humaneval,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # Track seen hashes and evolving curriculum seeds across rounds
    seen_hashes: set[str] = set()
    seed_programs: list[dict] = list(SEED_PROGRAMS)
    seed_synth: list[dict] = list(SEED_SYNTHESIS)

    # Resume state if earlier rounds already completed
    last_completed_round = 0
    for r in range(1, args.rounds + 1):
        adp = args.out_dir / "rounds" / f"r{r}" / "adapter"
        ev = args.out_dir / "evals" / f"round_{r}.json"
        ft = args.out_dir / "rounds" / f"r{r}" / "frontier_tasks.json"
        if adp.exists() and ev.exists():
            last_completed_round = r
            if ft.exists():
                prev_ft = json.loads(ft.read_text())
                for item in prev_ft:
                    if item["type"] == "deduction" and "code" in item:
                        seed_programs.append({"code": item["code"], "input": item["input"]})
                        seen_hashes.add(_hash_str(item["code"] + "|" + item["input"]))
                    elif item["type"] == "synthesis" and "prompt" in item:
                        seed_synth.append({"prompt": item["prompt"]})
                        seen_hashes.add(_hash_str(item["prompt"]))
        else:
            break

    if last_completed_round >= args.rounds:
        print(f"All {args.rounds} rounds already completed!", flush=True)
        return

    # Load model once for training (either fresh LoRA or resuming from last_completed_round adapter)
    resume_adapter = (
        str(args.out_dir / "rounds" / f"r{last_completed_round}" / "adapter")
        if last_completed_round > 0
        else None
    )
    tokenizer, model = model_utils.load_tokenizer_and_model(
        config.MODEL_ID, adapter_path=resume_adapter, for_training=True
    )
    if resume_adapter is None:
        model = model_utils.attach_lora(model)

    for r in range(last_completed_round + 1, args.rounds + 1):
        print(f"\n==================== RSI ROUND {r}/{args.rounds} ====================", flush=True)
        r_dir = args.out_dir / "rounds" / f"r{r}"
        r_dir.mkdir(parents=True, exist_ok=True)

        # Keep a balanced mix of base seeds + recent frontier tasks so difficulty stays in the Goldilocks band
        prog_pool = list(SEED_PROGRAMS) + seed_programs[-12:]
        synth_pool = list(SEED_SYNTHESIS) + seed_synth[-8:]

        # Reuse cached proposed_tasks.json if present (e.g., resuming after mid-round fix)
        prop_path = r_dir / "proposed_tasks.json"
        if prop_path.exists():
            cached = json.loads(prop_path.read_text())
            valid_progs = cached.get("programs", [])
            valid_synths = cached.get("synthesis", [])
            proposer_records = cached.get("proposer_records", [])
            print(f"  [Round {r} Propose] Loaded cached proposed_tasks.json (progs={len(valid_progs)}, synth={len(valid_synths)})", flush=True)
        else:
            valid_progs, valid_synths, proposer_records = propose_tasks(
                model=model,
                tokenizer=tokenizer,
                round_idx=r,
                seed_programs=prog_pool,
                seed_synth=synth_pool,
                seen_hashes=seen_hashes,
                n_program_candidates=args.n_prog_candidates,
                n_synth_candidates=args.n_synth_candidates,
                batch_size=batch_size,
            )
            prop_path.write_text(
                json.dumps(
                    {"programs": valid_progs, "synthesis": valid_synths, "proposer_records": proposer_records},
                    indent=2,
                )
            )

        # Reuse cached frontier_tasks.json + dpo_pairs.json if already calibrated
        ft_path = r_dir / "frontier_tasks.json"
        pairs_path = r_dir / "dpo_pairs.json"
        if ft_path.exists() and pairs_path.exists():
            frontier_tasks = json.loads(ft_path.read_text())
            dpo_pairs = json.loads(pairs_path.read_text())
            cal_stats = {"resumed_from_cache": True, "n_frontier": len(frontier_tasks), "n_pairs": len(dpo_pairs)}
            print(f"  [Round {r} Calibrate] Loaded cached frontier_tasks.json & dpo_pairs.json (pairs={len(dpo_pairs)})", flush=True)
        else:
            frontier_tasks, dpo_pairs, cal_stats = calibrate_frontier_and_build_pairs(
                model=model,
                tokenizer=tokenizer,
                round_idx=r,
                valid_programs=valid_progs,
                valid_synth=valid_synths,
                probe_artifact=probe_artifact,
                batch_size=batch_size,
            )
            ft_path.write_text(json.dumps(frontier_tasks, indent=2))
            pairs_path.write_text(json.dumps(dpo_pairs, indent=2))

        proposer_stats = None
        joint_pairs = list(dpo_pairs)
        if args.coevolve_proposer and proposer_records:
            prop_pairs, proposer_stats = build_proposer_dpo_pairs(
                proposer_records=proposer_records,
                frontier_tasks=frontier_tasks,
                round_idx=r,
                max_pairs=args.proposer_dpo_max_pairs,
            )
            (r_dir / "proposer_dpo_pairs.json").write_text(json.dumps(prop_pairs, indent=2))
            joint_pairs.extend(prop_pairs)

        train_stats = run_verified_dpo_update(model, tokenizer, joint_pairs, round_idx=r)
        adapter_dir = r_dir / "adapter"
        model.save_pretrained(adapter_dir)
        (r_dir / "train_log.json").write_text(
            json.dumps(
                {
                    "round": r,
                    "coevolve_proposer": bool(args.coevolve_proposer),
                    "calibration": cal_stats,
                    "proposer": proposer_stats,
                    "dpo": train_stats,
                },
                indent=2,
            )
        )

        # Feed this round's frontier tasks into next round's curriculum seed pool
        for item in frontier_tasks:
            if item["type"] == "deduction" and "code" in item:
                seed_programs.append({"code": item["code"], "input": item["input"]})
            elif item["type"] == "synthesis" and "prompt" in item:
                seed_synth.append({"prompt": item["prompt"]})

        # Evaluate updated policy pi_r immediately on all public benchmarks
        eval_round_mod.evaluate_checkpoint(
            round_idx=r,
            out_dir=args.out_dir,
            adapter_path=str(adapter_dir),
            batch_size=batch_size,
            include_humaneval=(r == args.rounds),
            model_and_tok=(tokenizer, model),
        )
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== ALL RSI ROUNDS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
