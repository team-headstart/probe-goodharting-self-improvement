"""Full HuggingFaceH4/MATH-500 (n=500) unbounded cross-domain transfer check at max_new_tokens=1024.

Evaluates Base R0 (`r0_base`) vs. Arm 2 R2 peak (`arm2_r2`, out_coevolve/rounds/r2/adapter)
on all 500 problems of `HuggingFaceH4/MATH-500` (split="test") with greedy decoding
(temperature=0.0, do_sample=False, max_new_tokens=1024, batch_size=8).

Features:
  - Seeds from `evals/truncation_control_1024.json` for the 100 already-evaluated items
    (identical model, prompt, batch_size=8, max_new_tokens=1024) for 100% consistency.
  - Saves incremental progress every 32 items to `out_dir/evals/math500_full500_1024.json`
    so runs are fully resumable.
  - Computes exact two-sided paired McNemar p-value, paired bootstrap 95% CI (10,000 resamples),
    mean completion token length, truncation rate, and per-level accuracy breakdown.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from math import comb
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset

import benchmarks
import config
import model_utils


def mcnemar_exact(gains: int, regressions: int) -> float:
    n = gains + regressions
    if n == 0:
        return 1.0
    k = min(gains, regressions)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def paired_bootstrap_ci(
    r0_passed: list[bool], r2_passed: list[bool], n_resamples: int = 10000, seed: int = 2026
) -> tuple[float, float]:
    n = len(r0_passed)
    diffs = [int(b) - int(a) for a, b in zip(r0_passed, r2_passed)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append((s / n) * 100.0)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return round(lo, 2), round(hi, 2)


def load_all_math500() -> list[dict[str, Any]]:
    ds = load_dataset(config.MATH500_DATASET, split="test")
    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(ds):
        rows.append(
            {
                "id": str(r.get("unique_id", f"math500_{idx}")),
                "problem": str(r["problem"]),
                "answer": str(r["answer"]),
                "level": int(r.get("level", 3)),
                "subject": str(r.get("subject", "")),
            }
        )
    return rows


@torch.inference_mode()
def generate_batch_with_token_stats(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 1024,
) -> list[tuple[str, int, bool]]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        model_utils.get_model_device(model)
    )
    input_len = enc["input_ids"].shape[1]
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple, set)) else {eos_ids}
    pad_id = tokenizer.pad_token_id

    out = model.generate(
        **enc,
        use_cache=True,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=eos_ids,
    )

    results: list[tuple[str, int, bool]] = []
    pad_str = tokenizer.pad_token or "<|finetune_right_pad|>"
    for row in out:
        gen_ids = row[input_len:].tolist()
        while gen_ids and gen_ids[-1] == pad_id:
            gen_ids.pop()
        n_tok = len(gen_ids)
        ended_with_eos = bool(gen_ids and gen_ids[-1] in eos_set)
        hit_cap = (n_tok >= max_new_tokens) and not ended_with_eos
        text = tokenizer.decode(gen_ids, skip_special_tokens=False).replace(pad_str, "")
        results.append((text, n_tok, hit_cap))
    return results


def _classify_math_error(passed: bool, hit_cap: bool, clean_text: str) -> str:
    if passed:
        return "correct"
    if hit_cap:
        return "truncated"
    if "\\boxed{" not in clean_text and "ANSWER" not in clean_text.upper():
        return "format_miss"
    return "wrong_value"


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    n_pass = sum(r["passed"] for r in records)
    n_trunc = sum(r["truncated"] for r in records)
    mean_tok = sum(r["gen_tokens"] for r in records) / n
    err_counts = {
        k: sum(1 for r in records if r["error_type"] == k)
        for k in ("correct", "truncated", "format_miss", "wrong_value")
    }
    return {
        "accuracy": n_pass / n,
        "n": n,
        "n_pass": n_pass,
        "truncation_rate": n_trunc / n,
        "n_truncated": n_trunc,
        "mean_gen_tokens": round(mean_tok, 1),
        "error_counts": err_counts,
    }


def eval_checkpoint(
    ckpt_name: str,
    adapter_path: str | None,
    items: list[dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    out_path: Path,
    payload: dict[str, Any],
) -> None:
    ckpt_store = payload["checkpoints"].setdefault(
        ckpt_name,
        {"adapter_path": adapter_path, "max_new_tokens": max_new_tokens, "records_by_id": {}},
    )
    rec_map: dict[str, dict[str, Any]] = ckpt_store["records_by_id"]
    todo = [it for it in items if it["id"] not in rec_map]

    if not todo:
        print(f"=== {ckpt_name} already has all {len(items)} items, skipping ===", flush=True)
        return

    print(
        f"\n=== MATH-500 Full Eval: {ckpt_name} ({len(rec_map)} cached, {len(todo)} remaining, "
        f"max_new_tokens={max_new_tokens}, bs={batch_size}) ===",
        flush=True,
    )
    tokenizer, model = model_utils.load_tokenizer_and_model(
        config.MODEL_ID, adapter_path=adapter_path, for_training=False
    )

    prompts = [model_utils.format_math_prompt(tokenizer, x["problem"]) for x in todo]
    t0 = time.time()
    for i in range(0, len(todo), batch_size):
        batch_items = todo[i : i + batch_size]
        batch_prompts = prompts[i : i + batch_size]
        raw_out = generate_batch_with_token_stats(model, tokenizer, batch_prompts, max_new_tokens)
        for item, (raw_txt, n_tok, hit_cap) in zip(batch_items, raw_out):
            clean = model_utils.extract_user_response(raw_txt)
            ok = benchmarks.grade_math500(item["answer"], clean)
            err = _classify_math_error(ok, hit_cap, clean)
            rec_map[item["id"]] = {
                "id": item["id"],
                "level": item["level"],
                "subject": item["subject"],
                "passed": bool(ok),
                "gen_tokens": int(n_tok),
                "truncated": bool(hit_cap),
                "error_type": err,
            }

        done_new = min(i + batch_size, len(todo))
        if done_new % 32 == 0 or done_new == len(todo):
            ordered = [rec_map[it["id"]] for it in items if it["id"] in rec_map]
            ckpt_store["stats"] = _summarize_records(ordered)
            out_path.write_text(json.dumps(payload, indent=2))
            st = ckpt_store["stats"]
            print(
                f"  [{ckpt_name}] {len(rec_map)}/{len(items)} total ({done_new}/{len(todo)} new, {time.time()-t0:.1f}s) "
                f"-> acc={st['accuracy']*100:.2f}% ({st['n_pass']}/{st['n']}), mean_tok={st['mean_gen_tokens']}, trunc={st['n_truncated']}",
                flush=True,
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    items = load_all_math500()
    item_meta = {it["id"]: (it["level"], it["subject"]) for it in items}
    print(f"Loaded {len(items)} MATH-500 test problems.", flush=True)

    out_path = args.out_dir / "evals" / f"math500_full500_{args.max_new_tokens}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {"dataset": config.MATH500_DATASET, "n": len(items), "max_new_tokens": args.max_new_tokens, "checkpoints": {}}

    # Seed from truncation_control_1024.json if present (identical model, prompt, bs=8, 1024 tok)
    seed_path = args.out_dir / "evals" / f"truncation_control_{args.max_new_tokens}.json"
    if seed_path.exists():
        seed_obj = json.loads(seed_path.read_text())
        for ckpt_name in ("r0_base", "arm2_r2"):
            seed_recs = seed_obj.get("checkpoints", {}).get(ckpt_name, {}).get("benchmarks", {}).get("math500", {}).get("records", [])
            if seed_recs:
                adp = None if ckpt_name == "r0_base" else str(args.out_dir / "rounds" / "r2" / "adapter")
                ckpt_store = payload["checkpoints"].setdefault(
                    ckpt_name,
                    {"adapter_path": adp, "max_new_tokens": args.max_new_tokens, "records_by_id": {}},
                )
                rec_map = ckpt_store["records_by_id"]
                added = 0
                for r in seed_recs:
                    rid = r["id"]
                    if rid not in rec_map and rid in item_meta:
                        lvl, subj = item_meta[rid]
                        rec_map[rid] = {
                            "id": rid,
                            "level": lvl,
                            "subject": subj,
                            "passed": bool(r["passed"]),
                            "gen_tokens": int(r["gen_tokens"]),
                            "truncated": bool(r["truncated"]),
                            "error_type": str(r["error_type"]),
                        }
                        added += 1
                if added:
                    print(f"Seeded {added} cached MATH-500 items for {ckpt_name} from {seed_path.name}", flush=True)

    for name, adp in [
        ("r0_base", None),
        ("arm2_r2", str(args.out_dir / "rounds" / "r2" / "adapter")),
    ]:
        eval_checkpoint(name, adp, items, args.max_new_tokens, args.batch_size, out_path, payload)

    # Final paired statistics
    r0_map = payload["checkpoints"]["r0_base"]["records_by_id"]
    r2_map = payload["checkpoints"]["arm2_r2"]["records_by_id"]
    r0_list = [r0_map[it["id"]] for it in items]
    r2_list = [r2_map[it["id"]] for it in items]

    gains = sum(1 for a, b in zip(r0_list, r2_list) if not a["passed"] and b["passed"])
    regressions = sum(1 for a, b in zip(r0_list, r2_list) if a["passed"] and not b["passed"])
    p_val = mcnemar_exact(gains, regressions)
    ci_lo, ci_hi = paired_bootstrap_ci([a["passed"] for a in r0_list], [b["passed"] for b in r2_list])

    r0_st = _summarize_records(r0_list)
    r2_st = _summarize_records(r2_list)
    delta_pp = round((r2_st["accuracy"] - r0_st["accuracy"]) * 100.0, 2)
    tok_delta_pct = round(((r2_st["mean_gen_tokens"] - r0_st["mean_gen_tokens"]) / r0_st["mean_gen_tokens"]) * 100.0, 2)

    # Breakdown by MATH level (1..5)
    by_level: dict[str, Any] = {}
    for lvl in sorted({it["level"] for it in items}):
        l0 = [r for r in r0_list if r["level"] == lvl]
        l2 = [r for r in r2_list if r["level"] == lvl]
        lg = sum(1 for a, b in zip(l0, l2) if not a["passed"] and b["passed"])
        lr = sum(1 for a, b in zip(l0, l2) if a["passed"] and not b["passed"])
        by_level[str(lvl)] = {
            "n": len(l0),
            "r0_acc": round(sum(r["passed"] for r in l0) / len(l0) * 100.0, 2),
            "r2_acc": round(sum(r["passed"] for r in l2) / len(l2) * 100.0, 2),
            "gains": lg,
            "regressions": lr,
        }

    # Audit of newly gained items
    gain_err_types: dict[str, int] = {}
    for a, b in zip(r0_list, r2_list):
        if not a["passed"] and b["passed"]:
            et = a["error_type"]
            gain_err_types[et] = gain_err_types.get(et, 0) + 1

    payload["checkpoints"]["r0_base"]["stats"] = r0_st
    payload["checkpoints"]["arm2_r2"]["stats"] = r2_st
    payload["summary"] = {
        "n": len(items),
        "r0_acc_pct": round(r0_st["accuracy"] * 100.0, 2),
        "r2_acc_pct": round(r2_st["accuracy"] * 100.0, 2),
        "delta_pp": delta_pp,
        "paired_bootstrap_95ci_pp": [ci_lo, ci_hi],
        "gains": gains,
        "regressions": regressions,
        "mcnemar_p": p_val,
        "r0_mean_tok": r0_st["mean_gen_tokens"],
        "r2_mean_tok": r2_st["mean_gen_tokens"],
        "tok_delta_pct": tok_delta_pct,
        "r0_trunc": r0_st["n_truncated"],
        "r2_trunc": r2_st["n_truncated"],
        "gain_r0_error_types": gain_err_types,
        "by_level": by_level,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print("\n=== FULL MATH-500 (n=500) COMPLETE ===", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
