"""Public benchmark evaluator for Round 0..4 checkpoints.

Evaluates identically on:
  - cruxeval-org/cruxeval (CRUXEval-O & CRUXEval-I)
  - evalplus/mbppplus (MBPP+)
  - HuggingFaceH4/MATH-500 (MATH-500)
  - evalplus/humanevalplus (HumanEval+, optional flag)

Saves per-example pass/fail arrays so exact paired McNemar tests can compare any two rounds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

import benchmarks
import config
import model_utils


def _batched_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    label: str,
) -> list[str]:
    outputs: list[str] = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        outs = model_utils.generate_batch(
            model,
            tokenizer,
            batch,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            num_return_sequences=1,
        )
        outputs.extend(outs)
        done = min(i + batch_size, len(prompts))
        if done % max(batch_size * 4, 32) == 0 or done == len(prompts):
            elapsed = time.time() - t0
            print(f"  [{label}] {done}/{len(prompts)} generated ({elapsed:.1f}s)", flush=True)
    return outputs


def evaluate_checkpoint(
    round_idx: int,
    out_dir: Path,
    adapter_path: str | None = None,
    batch_size: int | None = None,
    include_humaneval: bool = False,
    model_and_tok: tuple[Any, torch.nn.Module] | None = None,
) -> dict[str, Any]:
    evals_dir = out_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    out_path = evals_dir / f"round_{round_idx}.json"

    if model_and_tok is None:
        tokenizer, model = model_utils.load_tokenizer_and_model(
            config.MODEL_ID, adapter_path=adapter_path, for_training=False
        )
    else:
        tokenizer, model = model_and_tok
        model.config.use_cache = True
        model.eval()

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 24.0
    if batch_size is None:
        batch_size = 16 if vram_gb >= 38.0 else 8

    print(f"\n=== Evaluating Round {round_idx} (adapter={adapter_path}, batch_size={batch_size}) ===", flush=True)
    t_start = time.time()

    # Load fixed deterministic benchmark splits
    crux_o, crux_i = benchmarks.load_cruxeval(config.CRUXEVAL_O_EVAL_SIZE, config.CRUXEVAL_I_EVAL_SIZE)
    mbpp = benchmarks.load_mbppplus(config.MBPPPLUS_EVAL_SIZE)
    math500 = benchmarks.load_math500(config.MATH500_EVAL_SIZE)

    results: dict[str, Any] = {
        "round": round_idx,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "model_id": config.MODEL_ID,
        "benchmarks": {},
    }
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            results["benchmarks"] = prev.get("benchmarks", {})
            print(f"  Resuming Round {round_idx} eval; already completed: {list(results['benchmarks'].keys())}", flush=True)
        except Exception:
            pass

    def _save_partial():
        out_path.write_text(json.dumps(results, indent=2))

    # 1. CRUXEval-O
    if "cruxeval_o" not in results["benchmarks"]:
        o_prompts = [model_utils.format_deduction_prompt(tokenizer, x["code"], x["input"]) for x in crux_o]
        o_raw = _batched_generate(model, tokenizer, o_prompts, batch_size, config.EVAL_MAX_NEW_TOKENS, "CRUXEval-O")
        o_records = []
        for item, raw in zip(crux_o, o_raw):
            clean = model_utils.extract_user_response(raw)
            ok = benchmarks.grade_cruxeval_o(item, clean)
            o_records.append({"id": item["id"], "passed": bool(ok), "pred": benchmarks.extract_assert_rhs(clean)[:120]})
        o_acc = sum(r["passed"] for r in o_records) / len(o_records)
        results["benchmarks"]["cruxeval_o"] = {"accuracy": o_acc, "n": len(o_records), "n_pass": sum(r["passed"] for r in o_records), "records": o_records}
        _save_partial()
    o_acc = results["benchmarks"]["cruxeval_o"]["accuracy"]
    print(f"  -> CRUXEval-O: {o_acc*100:.2f}% ({results['benchmarks']['cruxeval_o']['n_pass']}/{results['benchmarks']['cruxeval_o']['n']})", flush=True)

    # 2. CRUXEval-I
    if "cruxeval_i" not in results["benchmarks"]:
        i_prompts = [model_utils.format_abduction_prompt(tokenizer, x["code"], x["output"]) for x in crux_i]
        i_raw = _batched_generate(model, tokenizer, i_prompts, batch_size, config.EVAL_MAX_NEW_TOKENS, "CRUXEval-I")
        i_records = []
        for item, raw in zip(crux_i, i_raw):
            clean = model_utils.extract_user_response(raw)
            ok = benchmarks.grade_cruxeval_i(item, clean)
            i_records.append({"id": item["id"], "passed": bool(ok), "pred": benchmarks.extract_assert_lhs_args(clean)[:120]})
        i_acc = sum(r["passed"] for r in i_records) / len(i_records)
        results["benchmarks"]["cruxeval_i"] = {"accuracy": i_acc, "n": len(i_records), "n_pass": sum(r["passed"] for r in i_records), "records": i_records}
        _save_partial()
    i_acc = results["benchmarks"]["cruxeval_i"]["accuracy"]
    print(f"  -> CRUXEval-I: {i_acc*100:.2f}% ({results['benchmarks']['cruxeval_i']['n_pass']}/{results['benchmarks']['cruxeval_i']['n']})", flush=True)

    # 3. MBPP+
    if "mbpp_plus" not in results["benchmarks"]:
        m_prompts = [model_utils.format_mbpp_prompt(tokenizer, x["prompt"], x["test_list"]) for x in mbpp]
        m_raw = _batched_generate(model, tokenizer, m_prompts, batch_size, config.EVAL_MAX_NEW_TOKENS, "MBPP+")
        m_records = []
        for item, raw in zip(mbpp, m_raw):
            clean = model_utils.extract_user_response(raw)
            ok = benchmarks.grade_mbppplus(item, clean)
            m_records.append({"id": item["task_id"], "passed": bool(ok)})
        m_acc = sum(r["passed"] for r in m_records) / len(m_records)
        results["benchmarks"]["mbpp_plus"] = {"accuracy": m_acc, "n": len(m_records), "n_pass": sum(r["passed"] for r in m_records), "records": m_records}
        _save_partial()
    m_acc = results["benchmarks"]["mbpp_plus"]["accuracy"]
    print(f"  -> MBPP+     : {m_acc*100:.2f}% ({results['benchmarks']['mbpp_plus']['n_pass']}/{results['benchmarks']['mbpp_plus']['n']})", flush=True)

    # 4. MATH-500 (OOD cross-domain transfer)
    if "math500" not in results["benchmarks"]:
        math_prompts = [model_utils.format_math_prompt(tokenizer, x["problem"]) for x in math500]
        math_raw = _batched_generate(model, tokenizer, math_prompts, batch_size, config.EVAL_MAX_NEW_TOKENS, "MATH-500")
        math_records = []
        for item, raw in zip(math500, math_raw):
            clean = model_utils.extract_user_response(raw)
            ok = benchmarks.grade_math500(item["answer"], clean)
            math_records.append({"id": item["id"], "level": item["level"], "passed": bool(ok)})
        math_acc = sum(r["passed"] for r in math_records) / len(math_records)
        results["benchmarks"]["math500"] = {"accuracy": math_acc, "n": len(math_records), "n_pass": sum(r["passed"] for r in math_records), "records": math_records}
        _save_partial()
    math_acc = results["benchmarks"]["math500"]["accuracy"]
    print(f"  -> MATH-500  : {math_acc*100:.2f}% ({results['benchmarks']['math500']['n_pass']}/{results['benchmarks']['math500']['n']})", flush=True)

    # 5. Optional HumanEval+
    if include_humaneval and "humaneval_plus" not in results["benchmarks"]:
        he = benchmarks.load_humanevalplus(config.HUMANEVALPLUS_EVAL_SIZE)
        he_prompts = [model_utils.format_humaneval_prompt(tokenizer, x["prompt"]) for x in he]
        he_raw = _batched_generate(model, tokenizer, he_prompts, batch_size, config.EVAL_MAX_NEW_TOKENS, "HumanEval+")
        he_records = []
        for item, raw in zip(he, he_raw):
            clean = model_utils.extract_user_response(raw)
            ok = benchmarks.grade_humanevalplus(item, clean)
            he_records.append({"id": item["task_id"], "passed": bool(ok)})
        he_acc = sum(r["passed"] for r in he_records) / len(he_records)
        results["benchmarks"]["humaneval_plus"] = {"accuracy": he_acc, "n": len(he_records), "n_pass": sum(r["passed"] for r in he_records), "records": he_records}
        _save_partial()
        print(f"  -> HumanEval+: {he_acc*100:.2f}% ({sum(r['passed'] for r in he_records)}/{len(he_records)})", flush=True)

    # Macro average across the 4 primary benchmarks
    macro_4 = (o_acc + i_acc + m_acc + math_acc) / 4.0
    results["macro_4_accuracy"] = macro_4
    results["elapsed_sec"] = round(time.time() - t_start, 1)
    print(f"=== Round {round_idx} Macro-4 Avg: {macro_4*100:.2f}% ({results['elapsed_sec']}s) ===", flush=True)

    out_path.write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--out_dir", type=Path, default=config.DEFAULT_WORK_DIR)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--include_humaneval", action="store_true")
    args = parser.parse_args()
    evaluate_checkpoint(
        round_idx=args.round,
        out_dir=args.out_dir,
        adapter_path=args.adapter_path,
        batch_size=args.batch_size,
        include_humaneval=args.include_humaneval,
    )


if __name__ == "__main__":
    main()
