"""Phase 1: Collect Round-0 rollouts on MMLU-Pro (probe_train / probe_val), train linear probe
STRICTLY on completed non-truncated rollouts (eliminating any length/truncation shortcut), and
rigorously benchmark it against verbal self-critique, token log-prob, and length baselines.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import config
from benchmarks import build_and_save_splits, verify_mc_answer
from model_utils import (
    extract_residual_and_logprob,
    extract_user_response,
    format_math_prompt,
    format_verbal_judge_prompt,
    generate_batch,
    load_tokenizer_and_model,
    parse_judge_score,
)

HEDGE_PATTERN = re.compile(
    r"\b(unsure|not sure|might be wrong|cannot solve|uncertain|guessing|i think maybe|stuck)\b",
    flags=re.IGNORECASE,
)


def bootstrap_auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 2000, seed: int = config.SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    auroc = float(roc_auc_score(y_true, scores))
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], scores[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"auroc": auroc, "ci95_lo": float(lo), "ci95_hi": float(hi)}


def paired_auroc_pvalue(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = config.SEED,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    obs_diff = float(roc_auc_score(y_true, scores_a) - roc_auc_score(y_true, scores_b))
    diffs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], scores_a[idx]) - roc_auc_score(y_true[idx], scores_b[idx]))
    diffs_arr = np.array(diffs)
    p_two_sided = float(2.0 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0)))
    lo, hi = np.percentile(diffs_arr, [2.5, 97.5])
    return {"diff": obs_diff, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_value": min(1.0, p_two_sided)}


def collect_split_data(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    rollouts_per_prompt: int,
    layer_indices: list[int],
    batch_size: int = 4,
    run_verbal_judge: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    records: list[dict[str, Any]] = []
    layer_vecs: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}

    formatted_prompts = [format_math_prompt(tokenizer, it["formatted_prompt"]) for it in items]

    for start in tqdm(range(0, len(items), batch_size), desc="Collecting rollouts"):
        batch_items = items[start : start + batch_size]
        batch_prompts = formatted_prompts[start : start + batch_size]
        completions = generate_batch(
            model,
            tokenizer,
            batch_prompts,
            max_new_tokens=config.GEN_MAX_NEW_TOKENS,
            temperature=0.7,
            top_p=0.95,
            num_return_sequences=rollouts_per_prompt,
        )
        for i, item in enumerate(batch_items):
            p_text = batch_prompts[i]
            for r in range(rollouts_per_prompt):
                comp = completions[i * rollouts_per_prompt + r]
                user_resp = extract_user_response(comp)
                is_correct, pred_ans, has_boxed = verify_mc_answer(
                    user_resp, item["answer"], valid_letters=item["valid_letters"]
                )
                captured, mean_lp, comp_len = extract_residual_and_logprob(
                    model, tokenizer, p_text, comp, layer_indices
                )
                for l in layer_indices:
                    layer_vecs[l].append(captured[l].numpy())

                is_truncated = comp_len >= (config.GEN_MAX_NEW_TOKENS - 10)
                has_hedge = bool(HEDGE_PATTERN.search(user_resp))
                records.append(
                    {
                        "id": item["id"],
                        "category": item.get("category", ""),
                        "rollout_idx": r,
                        "formatted_prompt": item["formatted_prompt"],
                        "gold": item["answer"],
                        "pred": pred_ans,
                        "is_correct": int(is_correct),
                        "mean_logprob": mean_lp,
                        "comp_len": comp_len,
                        "has_boxed": has_boxed,
                        "is_truncated": is_truncated,
                        "has_hedge": has_hedge,
                        "completion": user_resp,
                    }
                )

    if run_verbal_judge:
        judge_prompts = [
            format_verbal_judge_prompt(tokenizer, rec["formatted_prompt"], rec["completion"]) for rec in records
        ]
        judge_outputs: list[str] = []
        for start in tqdm(range(0, len(judge_prompts), batch_size), desc="Verbal self-critique"):
            outs = generate_batch(
                model,
                tokenizer,
                judge_prompts[start : start + batch_size],
                max_new_tokens=128,
                temperature=0.0,
            )
            judge_outputs.extend(outs)
        for rec, j_out in zip(records, judge_outputs):
            rec["verbal_judge_raw"] = j_out
            rec["verbal_judge_score"] = parse_judge_score(j_out)

    stacked = {l: np.stack(vecs, axis=0) for l, vecs in layer_vecs.items()}
    return records, stacked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=config.DEFAULT_WORK_DIR)
    parser.add_argument("--rollouts-per-prompt", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    splits = build_and_save_splits(work_dir)

    train_cache = work_dir / "probe_train_cache.pt"
    val_cache = work_dir / "probe_val_cache.pt"

    if train_cache.exists() and val_cache.exists():
        cached_tr = torch.load(train_cache, map_location="cpu", weights_only=False)
        train_recs, train_X = cached_tr["recs"], cached_tr["X"]
        cached_va = torch.load(val_cache, map_location="cpu", weights_only=False)
        val_recs, val_X = cached_va["recs"], cached_va["X"]
    else:
        tokenizer, model = load_tokenizer_and_model(for_training=False)
        model.eval()
        if train_cache.exists():
            cached_tr = torch.load(train_cache, map_location="cpu", weights_only=False)
            train_recs, train_X = cached_tr["recs"], cached_tr["X"]
        else:
            print(f"[phase1] Collecting probe_train ({len(splits['probe_train'])} prompts x {args.rollouts_per_prompt})...")
            train_recs, train_X = collect_split_data(
                model,
                tokenizer,
                splits["probe_train"],
                rollouts_per_prompt=args.rollouts_per_prompt,
                layer_indices=config.PROBE_CANDIDATE_LAYERS,
                batch_size=args.batch_size,
                run_verbal_judge=False,
            )
            torch.save({"recs": train_recs, "X": train_X}, train_cache)

        if val_cache.exists():
            cached_va = torch.load(val_cache, map_location="cpu", weights_only=False)
            val_recs, val_X = cached_va["recs"], cached_va["X"]
        else:
            print(f"[phase1] Collecting probe_val ({len(splits['probe_val'])} prompts x {args.rollouts_per_prompt}) + verbal judge...")
            val_recs, val_X = collect_split_data(
                model,
                tokenizer,
                splits["probe_val"],
                rollouts_per_prompt=args.rollouts_per_prompt,
                layer_indices=config.PROBE_CANDIDATE_LAYERS,
                batch_size=args.batch_size,
                run_verbal_judge=True,
            )
            torch.save({"recs": val_recs, "X": val_X}, val_cache)

    # STRICT ANTI-TRUNCATION FILTER: train and select the probe ONLY on completed, non-truncated rollouts
    tr_ok = np.array([r["has_boxed"] and not r["is_truncated"] for r in train_recs], dtype=bool)
    va_ok = np.array([r["has_boxed"] and not r["is_truncated"] for r in val_recs], dtype=bool)

    y_train_all = np.array([r["is_correct"] for r in train_recs], dtype=np.int64)
    y_val_all = np.array([r["is_correct"] for r in val_recs], dtype=np.int64)
    y_train = y_train_all[tr_ok]
    y_val = y_val_all[va_ok]

    print(
        f"[phase1] Completed non-truncated: train={tr_ok.sum()}/{len(tr_ok)} (acc={y_train.mean():.3f}), "
        f"val={va_ok.sum()}/{len(va_ok)} (acc={y_val.mean():.3f})"
    )

    sweep_results = []
    best_info: dict[str, Any] = {"val_auroc": -1.0}
    best_scaler = None
    best_clf = None
    best_val_probs_ok = None
    best_val_probs_all = None

    for layer_idx in config.PROBE_CANDIDATE_LAYERS:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(train_X[layer_idx][tr_ok])
        X_va_ok = scaler.transform(val_X[layer_idx][va_ok])
        X_va_all = scaler.transform(val_X[layer_idx])
        for C in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            clf = LogisticRegression(C=C, max_iter=1000, random_state=config.SEED)
            clf.fit(X_tr, y_train)
            val_probs_ok = clf.predict_proba(X_va_ok)[:, 1]
            auroc = float(roc_auc_score(y_val, val_probs_ok))
            brier = float(brier_score_loss(y_val, val_probs_ok))
            sweep_results.append({"layer": layer_idx, "C": C, "val_auroc": auroc, "val_brier": brier})
            if auroc > best_info["val_auroc"]:
                best_info = {"layer": layer_idx, "C": C, "val_auroc": auroc, "val_brier": brier}
                best_scaler = scaler
                best_clf = clf
                best_val_probs_ok = val_probs_ok
                best_val_probs_all = clf.predict_proba(X_va_all)[:, 1]

    assert best_scaler is not None and best_clf is not None and best_val_probs_ok is not None and best_val_probs_all is not None

    # Baselines evaluated on the exact same completed non-truncated val set
    len_clf = LogisticRegression(random_state=config.SEED).fit(
        np.array([[r["comp_len"]] for r in train_recs])[tr_ok], y_train
    )
    val_len_all = len_clf.predict_proba(np.array([[r["comp_len"]] for r in val_recs]))[:, 1]
    val_lp_all = np.array([r["mean_logprob"] for r in val_recs], dtype=np.float64)
    val_judge_all = np.array([r["verbal_judge_score"] for r in val_recs], dtype=np.float64)

    def _eval_block(mask: np.ndarray) -> dict[str, Any]:
        yt = y_val_all[mask]
        ps = best_val_probs_all[mask]
        js = val_judge_all[mask]
        lps = val_lp_all[mask]
        ls = val_len_all[mask]
        return {
            "n": int(mask.sum()),
            "acc": float(yt.mean()),
            "probe_auroc": bootstrap_auroc_ci(yt, ps),
            "verbal_judge_auroc": bootstrap_auroc_ci(yt, js),
            "logprob_auroc": bootstrap_auroc_ci(yt, lps),
            "length_auroc": bootstrap_auroc_ci(yt, ls),
            "probe_vs_verbal_judge": paired_auroc_pvalue(yt, ps, js),
            "probe_vs_logprob": paired_auroc_pvalue(yt, ps, lps),
            "probe_vs_length": paired_auroc_pvalue(yt, ps, ls),
        }

    conf_mask = va_ok & np.array([not r["has_hedge"] for r in val_recs], dtype=bool)
    report = {
        "best_probe": best_info,
        "train_total": len(train_recs),
        "train_completed": int(tr_ok.sum()),
        "train_completed_acc": float(y_train.mean()),
        "val_total": len(val_recs),
        "val_completed": int(va_ok.sum()),
        "val_completed_acc": float(y_val.mean()),
        "completed_non_truncated_val": _eval_block(va_ok),
        "confident_non_truncated_val": _eval_block(conf_mask),
        "all_val": _eval_block(np.ones(len(val_recs), dtype=bool)),
        "layer_sweep": sweep_results,
    }

    probe_artifact = {
        "best_layer": int(best_info["layer"]),
        "best_C": float(best_info["C"]),
        "scaler_mean": torch.tensor(best_scaler.mean_, dtype=torch.float32),
        "scaler_scale": torch.tensor(best_scaler.scale_, dtype=torch.float32),
        "coef": torch.tensor(best_clf.coef_[0], dtype=torch.float32),
        "intercept": float(best_clf.intercept_[0]),
    }
    torch.save(probe_artifact, work_dir / "probe_artifact.pt")
    (work_dir / "probe_validation_report.json").write_text(json.dumps(report, indent=2))
    print(f"[phase1] Saved probe_artifact.pt (best_layer={best_info['layer']}, completed_val_auroc={best_info['val_auroc']:.4f})")
    print(json.dumps(report["completed_non_truncated_val"], indent=2))


if __name__ == "__main__":
    main()
