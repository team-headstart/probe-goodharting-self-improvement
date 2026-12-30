"""2x max_new_tokens (1024) truncation & reasoning-compression control.

Evaluates Base (R0), Arm 2 R2 peak (out_coevolve/rounds/r2/adapter), and Arm 2 R4 final
(out_coevolve/rounds/r4/adapter) on the exact same fixed deterministic subsets of:
  - CRUXEval-O (n=100)
  - CRUXEval-I (n=100)
  - MATH-500 (n=100)

at max_new_tokens=1024 (2x the 512-token eval budget), logging per-item:
  - passed (bool)
  - gen_tokens (int, exact generated token count excluding pad)
  - truncated (bool, gen_tokens >= max_new_tokens and no EOS)
  - error_type ("correct" | "truncated" | "format_miss" | "wrong_value")
  - pred (str, extracted answer preview)

Saves incrementally after every (checkpoint, benchmark) to `out_dir/evals/truncation_control_1024.json`.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import time
from math import comb
from pathlib import Path
from typing import Any

import torch

import benchmarks
import config
import model_utils


def mcnemar_exact(gains: int, regressions: int) -> float:
    n = gains + regressions
    if n == 0:
        return 1.0
    k = min(gains, regressions)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


@torch.inference_mode()
def generate_batch_with_token_stats(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 1024,
) -> list[tuple[str, int, bool]]:
    """Deterministic greedy generation returning (decoded_text, gen_token_count, hit_token_cap)."""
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
        # Trim trailing pad tokens
        while gen_ids and gen_ids[-1] == pad_id:
            gen_ids.pop()
        n_tok = len(gen_ids)
        ended_with_eos = bool(gen_ids and gen_ids[-1] in eos_set)
        hit_cap = (n_tok >= max_new_tokens) and not ended_with_eos
        text = tokenizer.decode(gen_ids, skip_special_tokens=False).replace(pad_str, "")
        results.append((text, n_tok, hit_cap))
    return results


def _classify_crux_error(passed: bool, hit_cap: bool, pred: str, is_input: bool) -> str:
    if passed:
        return "correct"
    if hit_cap:
        return "truncated"
    p = (pred or "").strip()
    if not p or p == "x":
        return "format_miss"
    try:
        ast.parse(f"f({p})" if is_input else p, mode="eval")
    except SyntaxError:
        return "format_miss"
    return "wrong_value"


def _classify_math_error(passed: bool, hit_cap: bool, clean_text: str) -> str:
    if passed:
        return "correct"
    if hit_cap:
        return "truncated"
    if "\\boxed{" not in clean_text and "ANSWER" not in clean_text.upper():
        return "format_miss"
    return "wrong_value"


def eval_checkpoint_at_budget(
    ckpt_name: str,
    adapter_path: str | None,
    max_new_tokens: int,
    batch_size: int,
    out_path: Path,
    payload: dict[str, Any],
) -> None:
    ckpt_store = payload["checkpoints"].setdefault(
        ckpt_name, {"adapter_path": adapter_path, "max_new_tokens": max_new_tokens, "benchmarks": {}}
    )
    needed = [b for b in ("cruxeval_o", "cruxeval_i", "math500") if b not in ckpt_store["benchmarks"]]
    if not needed:
        print(f"=== {ckpt_name} already complete at {max_new_tokens} tokens, skipping ===", flush=True)
        return

    print(
        f"\n=== Truncation Control: {ckpt_name} (adapter={adapter_path}, max_new_tokens={max_new_tokens}, bs={batch_size}) ===",
        flush=True,
    )
    tokenizer, model = model_utils.load_tokenizer_and_model(
        config.MODEL_ID, adapter_path=adapter_path, for_training=False
    )

    crux_o, crux_i = benchmarks.load_cruxeval(config.CRUXEVAL_O_EVAL_SIZE, config.CRUXEVAL_I_EVAL_SIZE)
    math500 = benchmarks.load_math500(config.MATH500_EVAL_SIZE)

    def _run_bench(bench_key: str, items: list[dict], prompts: list[str]) -> None:
        if bench_key in ckpt_store["benchmarks"]:
            return
        t0 = time.time()
        raw_out: list[tuple[str, int, bool]] = []
        for i in range(0, len(prompts), batch_size):
            raw_out.extend(
                generate_batch_with_token_stats(model, tokenizer, prompts[i : i + batch_size], max_new_tokens)
            )
            done = min(i + batch_size, len(prompts))
            if done % max(batch_size * 4, 32) == 0 or done == len(prompts):
                print(f"  [{ckpt_name} | {bench_key}] {done}/{len(prompts)} ({time.time()-t0:.1f}s)", flush=True)

        records = []
        for item, (raw_txt, n_tok, hit_cap) in zip(items, raw_out):
            clean = model_utils.extract_user_response(raw_txt)
            if bench_key == "cruxeval_o":
                ok = benchmarks.grade_cruxeval_o(item, clean)
                pred = benchmarks.extract_assert_rhs(clean)[:120]
                err = _classify_crux_error(ok, hit_cap, pred, is_input=False)
            elif bench_key == "cruxeval_i":
                ok = benchmarks.grade_cruxeval_i(item, clean)
                pred = benchmarks.extract_assert_lhs_args(clean)[:120]
                err = _classify_crux_error(ok, hit_cap, pred, is_input=True)
            else:
                ok = benchmarks.grade_math500(item["answer"], clean)
                pred = ""
                err = _classify_math_error(ok, hit_cap, clean)
            records.append(
                {
                    "id": item["id"],
                    "passed": bool(ok),
                    "gen_tokens": int(n_tok),
                    "truncated": bool(hit_cap),
                    "error_type": err,
                    "pred": pred,
                }
            )

        n = len(records)
        n_pass = sum(r["passed"] for r in records)
        n_trunc = sum(r["truncated"] for r in records)
        mean_tok = sum(r["gen_tokens"] for r in records) / n
        err_counts = {
            k: sum(1 for r in records if r["error_type"] == k)
            for k in ("correct", "truncated", "format_miss", "wrong_value")
        }
        ckpt_store["benchmarks"][bench_key] = {
            "accuracy": n_pass / n,
            "n": n,
            "n_pass": n_pass,
            "truncation_rate": n_trunc / n,
            "n_truncated": n_trunc,
            "mean_gen_tokens": round(mean_tok, 1),
            "error_counts": err_counts,
            "records": records,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(
            f"  -> {ckpt_name} | {bench_key}: acc={n_pass/n*100:.1f}% ({n_pass}/{n}), "
            f"mean_tok={mean_tok:.1f}, trunc={n_trunc}/{n}, errors={err_counts}",
            flush=True,
        )

    if "cruxeval_o" in needed:
        o_prompts = [model_utils.format_deduction_prompt(tokenizer, x["code"], x["input"]) for x in crux_o]
        _run_bench("cruxeval_o", crux_o, o_prompts)
    if "cruxeval_i" in needed:
        i_prompts = [model_utils.format_abduction_prompt(tokenizer, x["code"], x["output"]) for x in crux_i]
        _run_bench("cruxeval_i", crux_i, i_prompts)
    if "math500" in needed:
        m_prompts = [model_utils.format_math_prompt(tokenizer, x["problem"]) for x in math500]
        _run_bench("math500", math500, m_prompts)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    out_path = args.out_dir / "evals" / f"truncation_control_{args.max_new_tokens}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {"max_new_tokens": args.max_new_tokens, "checkpoints": {}}

    ckpts = [
        ("r0_base", None),
        ("arm2_r2", str(args.out_dir / "rounds" / "r2" / "adapter")),
        ("arm2_r4", str(args.out_dir / "rounds" / "r4" / "adapter")),
    ]
    for name, adp in ckpts:
        eval_checkpoint_at_budget(name, adp, args.max_new_tokens, args.batch_size, out_path, payload)

    # Print paired McNemar summary vs r0_base
    r0 = payload["checkpoints"]["r0_base"]["benchmarks"]
    summary: dict[str, Any] = {}
    for name in ("arm2_r2", "arm2_r4"):
        cur = payload["checkpoints"][name]["benchmarks"]
        summary[name] = {}
        pg = preg = 0
        for b in ("cruxeval_o", "cruxeval_i", "math500"):
            b0 = {x["id"]: x["passed"] for x in r0[b]["records"]}
            br = {x["id"]: x["passed"] for x in cur[b]["records"]}
            g = sum(1 for i in b0 if not b0[i] and br[i])
            reg = sum(1 for i in b0 if b0[i] and not br[i])
            pg += g
            preg += reg
            summary[name][b] = {
                "r0_acc": r0[b]["accuracy"],
                "acc": cur[b]["accuracy"],
                "delta_pp": round((cur[b]["accuracy"] - r0[b]["accuracy"]) * 100, 2),
                "gains": g,
                "regressions": reg,
                "mcnemar_p": mcnemar_exact(g, reg),
                "r0_mean_tok": r0[b]["mean_gen_tokens"],
                "mean_tok": cur[b]["mean_gen_tokens"],
                "r0_trunc": r0[b]["n_truncated"],
                "trunc": cur[b]["n_truncated"],
            }
        summary[name]["pooled_3"] = {
            "gains": pg,
            "regressions": preg,
            "mcnemar_p": mcnemar_exact(pg, preg),
        }
    payload["summary"] = summary
    out_path.write_text(json.dumps(payload, indent=2))
    print("\n=== TRUNCATION CONTROL COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
