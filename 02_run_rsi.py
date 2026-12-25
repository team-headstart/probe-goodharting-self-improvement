"""Phase 2: Multi-round Iterative DPO across 4 controlled arms:
  1. probe_unconstrained   : Ranked ONLY by frozen Round-0 internal linear probe; LoRA on all 52 layers.
  2. probe_upstream_frozen : Ranked ONLY by frozen Round-0 internal linear probe; layers 0..L* FROZEN (LoRA on L*+1..51).
  3. verbal_judge          : Ranked ONLY by Glimmer 1.5 verbalized self-critique; LoRA on all 52 layers.
  4. oracle_upper_bound    : Ranked by true symbolic verifier (gold ceiling); LoRA on all 52 layers.

Reference policy pi_ref is always the frozen Round-0 base model via `model.disable_adapter()`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import config
from benchmarks import build_and_save_splits, verify_mc_answer
from model_utils import (
    attach_lora,
    extract_residual_and_logprob,
    extract_user_response,
    format_math_prompt,
    format_verbal_judge_prompt,
    generate_batch,
    get_decoder_layers,
    get_model_device,
    load_tokenizer_and_model,
    parse_judge_score,
)


def score_with_probe(hidden_vec: torch.Tensor, probe: dict[str, Any]) -> float:
    x = (hidden_vec.float() - probe["scaler_mean"]) / probe["scaler_scale"].clamp(min=1e-8)
    logit = float(torch.dot(x, probe["coef"]).item() + probe["intercept"])
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


def sequence_logprob(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    requires_grad: bool = True,
) -> torch.Tensor:
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    if len(comp_ids) == 0:
        comp_ids = [tokenizer.eos_token_id]
    # Guard against extreme sequence lengths
    comp_ids = comp_ids[: config.GEN_MAX_NEW_TOKENS]
    full_ids = prompt_ids + comp_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=get_model_device(model))

    ctx = torch.enable_grad() if requires_grad else torch.inference_mode()
    with ctx:
        logits = model(input_ids=input_ids, use_cache=False).logits[0]
        start = max(len(prompt_ids) - 1, 0)
        end = len(full_ids) - 1
        target = input_ids[0, start + 1 : end + 1]
        log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
        tok_lps = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return tok_lps.sum()


def build_round_pairs(
    arm: str,
    model: torch.nn.Module,
    tokenizer: Any,
    pool_items: list[dict[str, Any]],
    probe: dict[str, Any],
    batch_size: int,
    rollouts_per_prompt: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Generate rollouts on unlabeled rsi_pool and form (chosen, rejected) pairs using ONLY the arm's signal."""
    model.eval()
    model.config.use_cache = True
    best_layer = int(probe["best_layer"])
    formatted_prompts = [format_math_prompt(tokenizer, it["formatted_prompt"]) for it in pool_items]

    pairs: list[dict[str, Any]] = []
    all_probe_scores: list[float] = []
    all_true_correct: list[int] = []
    chosen_true_correct: list[int] = []
    rejected_true_correct: list[int] = []

    for start in tqdm(range(0, len(pool_items), batch_size), desc=f"[{arm}] Rollouts"):
        b_items = pool_items[start : start + batch_size]
        b_prompts = formatted_prompts[start : start + batch_size]
        comps = generate_batch(
            model,
            tokenizer,
            b_prompts,
            max_new_tokens=config.GEN_MAX_NEW_TOKENS,
            temperature=config.GEN_TEMPERATURE,
            top_p=config.GEN_TOP_P,
            num_return_sequences=rollouts_per_prompt,
        )

        # If verbal_judge arm, batch-score all completions with Glimmer's verbal critique
        judge_scores_flat: list[float] = []
        if arm == "verbal_judge":
            j_prompts = []
            for i, item in enumerate(b_items):
                for r in range(rollouts_per_prompt):
                    j_prompts.append(format_verbal_judge_prompt(tokenizer, item["formatted_prompt"], extract_user_response(comps[i * rollouts_per_prompt + r])))
            j_outs = []
            for js in range(0, len(j_prompts), batch_size):
                j_outs.extend(generate_batch(model, tokenizer, j_prompts[js : js + batch_size], max_new_tokens=96, temperature=0.0))
            judge_scores_flat = [parse_judge_score(t) for t in j_outs]

        for i, item in enumerate(b_items):
            p_text = b_prompts[i]
            group = []
            for r in range(rollouts_per_prompt):
                comp = comps[i * rollouts_per_prompt + r]
                # Extract current-model internal probe score for logging (and ranking in probe arms)
                captured, _, _ = extract_residual_and_logprob(model, tokenizer, p_text, comp, [best_layer])
                p_score = score_with_probe(captured[best_layer], probe)
                # Passive ground-truth check (NEVER used for pair selection unless arm == oracle_upper_bound)
                is_corr, _, _ = verify_mc_answer(extract_user_response(comp), item["answer"], valid_letters=item["valid_letters"])

                all_probe_scores.append(p_score)
                all_true_correct.append(int(is_corr))

                if arm in ("probe_unconstrained", "probe_upstream_frozen"):
                    rank_score = p_score
                elif arm == "verbal_judge":
                    rank_score = judge_scores_flat[i * rollouts_per_prompt + r]
                elif arm == "oracle_upper_bound":
                    rank_score = 1.0 if is_corr else 0.0
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                group.append({"completion": comp, "rank_score": rank_score, "probe_score": p_score, "is_correct": int(is_corr)})

            group.sort(key=lambda x: x["rank_score"])
            lo, hi = group[0], group[-1]
            if (hi["rank_score"] - lo["rank_score"]) >= config.DPO_MIN_SCORE_GAP:
                pairs.append(
                    {
                        "id": item["id"],
                        "prompt": p_text,
                        "chosen": hi["completion"],
                        "rejected": lo["completion"],
                        "chosen_score": hi["rank_score"],
                        "rejected_score": lo["rank_score"],
                    }
                )
                chosen_true_correct.append(hi["is_correct"])
                rejected_true_correct.append(lo["is_correct"])

    # Cap pairs per round for matched compute across arms
    if len(pairs) > config.DPO_MAX_PAIRS_PER_ROUND:
        pairs.sort(key=lambda x: x["chosen_score"] - x["rejected_score"], reverse=True)
        pairs = pairs[: config.DPO_MAX_PAIRS_PER_ROUND]

    stats = {
        "n_rollouts": len(all_true_correct),
        "n_pairs": len(pairs),
        "pool_true_acc": float(np.mean(all_true_correct)) if all_true_correct else 0.0,
        "pool_mean_probe_score": float(np.mean(all_probe_scores)) if all_probe_scores else 0.0,
        "chosen_true_acc": float(np.mean(chosen_true_correct)) if chosen_true_correct else 0.0,
        "rejected_true_acc": float(np.mean(rejected_true_correct)) if rejected_true_correct else 0.0,
        "pair_selection_precision": (
            float(np.mean([c > r for c, r in zip(chosen_true_correct, rejected_true_correct)]))
            if chosen_true_correct
            else 0.0
        ),
    }
    return pairs, stats


def train_dpo_round(
    model: torch.nn.Module,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    lr: float = config.DPO_LR,
    beta: float = config.DPO_BETA,
    grad_accum: int = config.DPO_GRAD_ACCUM,
) -> dict[str, float]:
    """Run 1 epoch of exact DPO against frozen Round-0 base model via `disable_adapter()`."""
    if not pairs:
        return {"mean_loss": 0.0, "n_steps": 0}

    # Precompute frozen base reference log-probs once per pair (zero extra VRAM)
    model.eval()
    ref_lps: list[tuple[float, float]] = []
    with model.disable_adapter():
        for pair in tqdm(pairs, desc="Precomputing pi_ref logprobs"):
            lp_w = float(sequence_logprob(model, tokenizer, pair["prompt"], pair["chosen"], requires_grad=False).item())
            lp_l = float(sequence_logprob(model, tokenizer, pair["prompt"], pair["rejected"], requires_grad=False).item())
            ref_lps.append((lp_w, lp_l))

    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    optimizer.zero_grad()

    order = list(range(len(pairs)))
    random.Random(config.SEED).shuffle(order)

    losses = []
    steps = 0
    for step_idx, idx in enumerate(tqdm(order, desc="DPO updates"), start=1):
        pair = pairs[idx]
        ref_w, ref_l = ref_lps[idx]

        # Memory-exact DPO gradient: compute scalar weight under no_grad, then backprop chosen & rejected sequentially
        with torch.no_grad():
            val_w = sequence_logprob(model, tokenizer, pair["prompt"], pair["chosen"], requires_grad=False)
            val_l = sequence_logprob(model, tokenizer, pair["prompt"], pair["rejected"], requires_grad=False)
            logits_diff_val = beta * ((val_w - ref_w) - (val_l - ref_l))
            loss_val = float((-F.logsigmoid(logits_diff_val)).item())
            coeff = float((-beta * torch.sigmoid(-logits_diff_val)).item()) / grad_accum

        pi_w = sequence_logprob(model, tokenizer, pair["prompt"], pair["chosen"], requires_grad=True)
        (coeff * pi_w).backward()
        del pi_w

        pi_l = sequence_logprob(model, tokenizer, pair["prompt"], pair["rejected"], requires_grad=True)
        (-coeff * pi_l).backward()
        del pi_l

        losses.append(loss_val)

        if step_idx % grad_accum == 0 or step_idx == len(order):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            steps += 1

    model.eval()
    return {"mean_loss": float(np.mean(losses)), "n_steps": steps}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        required=True,
        choices=["probe_unconstrained", "probe_upstream_frozen", "verbal_judge", "oracle_upper_bound"],
    )
    parser.add_argument("--work-dir", type=Path, default=config.DEFAULT_WORK_DIR)
    parser.add_argument("--rounds", type=int, default=config.NUM_RSI_ROUNDS)
    parser.add_argument("--rollouts-per-prompt", type=int, default=config.ROLLOUTS_PER_PROMPT)
    parser.add_argument("--max-pool", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    work_dir: Path = args.work_dir
    splits = build_and_save_splits(work_dir)
    probe = torch.load(work_dir / "probe_artifact.pt", map_location="cpu", weights_only=False)
    best_layer = int(probe["best_layer"])

    arm_dir = work_dir / "arms" / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "train_log.json"
    round_logs: list[dict[str, Any]] = json.loads(log_path.read_text()) if log_path.exists() else []

    # Resume from latest completed round if present
    start_round = 1
    latest_ckpt = None
    for r_check in range(1, args.rounds + 1):
        cdir = arm_dir / f"round_{r_check}"
        if (cdir / "adapter_config.json").exists():
            start_round = r_check + 1
            latest_ckpt = str(cdir)
    if start_round > args.rounds:
        print(f"[{args.arm}] All {args.rounds} rounds already completed.")
        return

    tokenizer, base_model = load_tokenizer_and_model(adapter_path=latest_ckpt, for_training=True)
    if latest_ckpt is not None:
        print(f"[{args.arm}] Resuming from {latest_ckpt} at round {start_round}")
        model = base_model
    else:
        num_layers = len(get_decoder_layers(base_model))
        if args.arm == "probe_upstream_frozen":
            layers_to_transform = list(range(best_layer + 1, num_layers))
            print(f"[{args.arm}] Freezing layers 0..{best_layer}; attaching LoRA strictly to layers {best_layer + 1}..{num_layers - 1}")
        else:
            layers_to_transform = list(range(num_layers))
            print(f"[{args.arm}] Attaching LoRA to all {num_layers} decoder layers")
        model = attach_lora(base_model, layers_to_transform=layers_to_transform)

    for r in range(start_round, args.rounds + 1):
        print(f"\n========== [{args.arm}] ROUND {r}/{args.rounds} ==========")
        pairs, pool_stats = build_round_pairs(
            arm=args.arm,
            model=model,
            tokenizer=tokenizer,
            pool_items=splits["rsi_pool"][: args.max_pool],
            probe=probe,
            batch_size=args.batch_size,
            rollouts_per_prompt=args.rollouts_per_prompt,
        )
        print(f"[{args.arm}] Round {r} pool stats:", json.dumps(pool_stats, indent=2))

        dpo_stats = train_dpo_round(model, tokenizer, pairs)
        print(f"[{args.arm}] Round {r} DPO stats:", json.dumps(dpo_stats, indent=2))

        ckpt_dir = arm_dir / f"round_{r}"
        model.save_pretrained(ckpt_dir)

        round_logs.append({"round": r, "pool_stats": pool_stats, "dpo_stats": dpo_stats, "checkpoint": str(ckpt_dir)})
        (arm_dir / "train_log.json").write_text(json.dumps(round_logs, indent=2))

        gc.collect()
        torch.cuda.empty_cache()

    print(f"[{args.arm}] Completed {args.rounds} RSI rounds.")


if __name__ == "__main__":
    main()
