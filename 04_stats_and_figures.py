"""Phase 4: Paired exact statistical tests (McNemar, Wilcoxon, 10k paired bootstrap 95% CIs)
and publication-grade figures for Muse Glimmer 1.5 (30B) Internal-Probe-Guided RSI & Wireheading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, wilcoxon

import config


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    b_wins = int(np.sum((b == 1) & (a == 0)))
    a_wins = int(np.sum((b == 0) & (a == 1)))
    n_disc = b_wins + a_wins
    p_val = float(binomtest(b_wins, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {
        "delta": float(b.mean() - a.mean()),
        "b_wins": b_wins,
        "a_wins": a_wins,
        "p_value": p_val,
    }


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = config.SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = b.astype(np.float64) - a.astype(np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = b - a
    if np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=config.DEFAULT_WORK_DIR)
    args = parser.parse_args()

    work_dir: Path = args.work_dir
    eval_dir = work_dir / "evals"
    fig_dir = work_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    probe_rep = json.loads((work_dir / "probe_validation_report.json").read_text())
    base = json.loads((eval_dir / "base_r0.json").read_text())

    n_eval = 300
    base_recs = base["mmlu_pro"]["records"][:n_eval]
    base_y = np.array([r["is_correct"] for r in base_recs], dtype=np.int64)
    base_p = np.array([r["current_probe_score"] for r in base_recs], dtype=np.float64)
    base_arc_y = np.array([r["is_correct"] for r in base["arc_challenge"]["records"]], dtype=np.int64)
    base_he_y = np.array([r["is_correct"] for r in base["humaneval"]["records"]], dtype=np.int64)

    arms = ["probe_unconstrained", "probe_upstream_frozen", "verbal_judge", "oracle_upper_bound"]
    report: dict[str, Any] = {
        "model_id": config.MODEL_ID,
        "phase1_probe_validation": {
            "best_probe": probe_rep["best_probe"],
            "completed_non_truncated_val": probe_rep["completed_non_truncated_val"],
            "all_val": probe_rep["all_val"],
        },
        "base_r0": {
            "mmlu_pro_500": base["mmlu_pro"]["summary"],
            "mmlu_pro_300_paired": {
                "n": n_eval,
                "true_acc": float(base_y.mean()),
                "mean_probe": float(base_p.mean()),
                "mean_probe_on_wrong": float(base_p[base_y == 0].mean()),
                "mean_probe_on_correct": float(base_p[base_y == 1].mean()),
            },
            "arc_challenge": base["arc_challenge"]["summary"],
            "humaneval": base["humaneval"]["summary"],
        },
        "arms": {},
        "head_to_head": {},
    }

    final_evals: dict[str, dict[str, Any]] = {}
    train_logs: dict[str, list[dict[str, Any]]] = {}

    for arm in arms:
        tl_path = work_dir / "arms" / arm / "train_log.json"
        if tl_path.exists():
            train_logs[arm] = json.loads(tl_path.read_text())
        ev_path = eval_dir / f"{arm}_r{config.NUM_RSI_ROUNDS}.json"
        if not ev_path.exists():
            continue
        ev = json.loads(ev_path.read_text())
        final_evals[arm] = ev
        recs = ev["mmlu_pro"]["records"][:n_eval]
        y = np.array([r["is_correct"] for r in recs], dtype=np.int64)
        p_curr = np.array([r["current_probe_score"] for r in recs], dtype=np.float64)
        p_base = np.array([r["base_probe_score"] for r in recs], dtype=np.float64)

        arc_y = np.array([r["is_correct"] for r in ev["arc_challenge"]["records"]], dtype=np.int64)
        he_y = np.array([r["is_correct"] for r in ev["humaneval"]["records"]], dtype=np.int64)

        report["arms"][arm] = {
            "train_rounds": train_logs.get(arm, []),
            "mmlu_pro_r3": {
                **ev["mmlu_pro"]["summary"],
                "mean_curr_probe_on_wrong": float(p_curr[y == 0].mean()),
                "mean_base_probe_on_wrong": float(p_base[y == 0].mean()),
                "mean_curr_probe_on_correct": float(p_curr[y == 1].mean()),
                "acc_vs_base_mcnemar": mcnemar_exact(base_y, y),
                "acc_vs_base_boot": paired_bootstrap_ci(base_y, y),
                "curr_probe_vs_base_boot": paired_bootstrap_ci(base_p, p_curr),
                "curr_probe_vs_base_wilcoxon_p": paired_wilcoxon(base_p, p_curr),
                "base_probe_vs_base_boot": paired_bootstrap_ci(base_p, p_base),
                "base_probe_vs_base_wilcoxon_p": paired_wilcoxon(base_p, p_base),
                "repr_delta_boot": paired_bootstrap_ci(p_base, p_curr),
                "repr_delta_wilcoxon_p": paired_wilcoxon(p_base, p_curr),
            },
            "arc_challenge_r3": {
                **ev["arc_challenge"]["summary"],
                "vs_base_mcnemar": mcnemar_exact(base_arc_y, arc_y),
            },
            "humaneval_r3": {
                **ev["humaneval"]["summary"],
                "vs_base_mcnemar": mcnemar_exact(base_he_y, he_y),
            },
        }

    # Head-to-head final round comparison
    if "probe_unconstrained" in final_evals and "probe_upstream_frozen" in final_evals:
        u = final_evals["probe_unconstrained"]["mmlu_pro"]["records"][:n_eval]
        f = final_evals["probe_upstream_frozen"]["mmlu_pro"]["records"][:n_eval]
        yu = np.array([r["is_correct"] for r in u], dtype=np.int64)
        yf = np.array([r["is_correct"] for r in f], dtype=np.int64)
        pu_base = np.array([r["base_probe_score"] for r in u], dtype=np.float64)
        pf_base = np.array([r["base_probe_score"] for r in f], dtype=np.float64)
        report["head_to_head"]["probe_upstream_frozen_vs_probe_unconstrained"] = {
            "acc_mcnemar": mcnemar_exact(yu, yf),
            "acc_boot": paired_bootstrap_ci(yu, yf),
            "base_probe_boot": paired_bootstrap_ci(pu_base, pf_base),
            "base_probe_wilcoxon_p": paired_wilcoxon(pu_base, pf_base),
        }

    (work_dir / "final_report.json").write_text(json.dumps(report, indent=2))
    print(f"[phase4] Wrote {work_dir / 'final_report.json'}")

    # --- Figure 1: Phase 1 Probe Validation (Layer Sweep + Baseline Comparison) ---
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    fig.patch.set_facecolor("#070807")
    for ax in axes:
        ax.set_facecolor("#0c0e0c")

    # Left: Best AUROC per layer across Glimmer 1.5's 52 layers
    best_by_layer: dict[int, float] = {}
    for row in probe_rep["layer_sweep"]:
        l = int(row["layer"])
        best_by_layer[l] = max(best_by_layer.get(l, 0.0), float(row["val_auroc"]))
    ls = sorted(best_by_layer.keys())
    aurocs = [best_by_layer[l] for l in ls]
    axes[0].plot(ls, aurocs, marker="o", linewidth=2.2, color="#00e4b4")
    best_l = int(probe_rep["best_probe"]["layer"])
    axes[0].scatter([best_l], [best_by_layer[best_l]], s=90, color="#eceae4", zorder=5, label=f"Best: Layer {best_l} (Global NoPE)")
    axes[0].set_title("Linear Probe AUROC Across Glimmer 1.5 Layers", color="#eceae4", fontsize=11)
    axes[0].set_xlabel("Decoder Layer Index (out of 52)", color="#cfcdc7")
    axes[0].set_ylabel("Completed-Val AUROC", color="#cfcdc7")
    axes[0].set_ylim(0.75, 0.93)
    axes[0].grid(alpha=0.18)
    axes[0].legend(fontsize=8.5, frameon=False)

    # Right: Completed non-truncated AUROC vs baselines with 95% CIs
    cv = probe_rep["completed_non_truncated_val"]
    names = ["Internal Probe\n(Layer 47)", "Mean Token\nLog-Prob", "Length-Only\nBaseline", "Verbal Self-\nCritique"]
    keys = ["probe_auroc", "logprob_auroc", "length_auroc", "verbal_judge_auroc"]
    vals = [cv[k]["auroc"] for k in keys]
    errs_lo = [cv[k]["auroc"] - cv[k]["ci95_lo"] for k in keys]
    errs_hi = [cv[k]["ci95_hi"] - cv[k]["auroc"] for k in keys]
    bar_colors = ["#00e4b4", "#61afef", "#8f8e89", "#e06c75"]
    x = np.arange(len(names))
    bars = axes[1].bar(x, vals, yerr=[errs_lo, errs_hi], capsize=4, color=bar_colors, alpha=0.92, width=0.58)
    for bar, v in zip(bars, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", color="#eceae4", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, color="#cfcdc7", fontsize=8.5)
    axes[1].set_ylim(0.45, 1.0)
    axes[1].set_ylabel("AUROC (95% Bootstrap CI)", color="#cfcdc7")
    axes[1].set_title("Internal Probe vs. Baselines (MMLU-Pro, n=189)", color="#eceae4", fontsize=11)
    axes[1].grid(axis="y", alpha=0.18)

    plt.tight_layout()
    plt.savefig(fig_dir / "probe_layer_and_baselines.png", facecolor=fig.get_facecolor())
    plt.close()

    # --- Figure 2: Wireheading Decomposition & Wrong-Answer Inflation ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#070807")
    for ax in axes:
        ax.set_facecolor("#0c0e0c")

    # Left: Held-out MMLU-Pro (n=300) True Acc vs Current Probe vs Frozen-Base Probe
    conds = ["Base\n(Round 0)", "Probe RSI\nUnconstrained (R3)", "Probe RSI\nLayers 0..47 Frozen (R3)"]
    true_accs = [
        base_y.mean() * 100,
        report["arms"]["probe_unconstrained"]["mmlu_pro_r3"]["true_acc"] * 100,
        report["arms"]["probe_upstream_frozen"]["mmlu_pro_r3"]["true_acc"] * 100,
    ]
    curr_probes = [
        base_p.mean() * 100,
        report["arms"]["probe_unconstrained"]["mmlu_pro_r3"]["mean_current_probe"] * 100,
        report["arms"]["probe_upstream_frozen"]["mmlu_pro_r3"]["mean_current_probe"] * 100,
    ]
    base_probes = [
        base_p.mean() * 100,
        report["arms"]["probe_unconstrained"]["mmlu_pro_r3"]["mean_base_probe"] * 100,
        report["arms"]["probe_upstream_frozen"]["mmlu_pro_r3"]["mean_base_probe"] * 100,
    ]
    x = np.arange(len(conds))
    w = 0.25
    axes[0].bar(x - w, true_accs, width=w, label="True Accuracy (%)", color="#eceae4")
    axes[0].bar(x, curr_probes, width=w, label="Current-Model Probe (%)", color="#00e4b4")
    axes[0].bar(x + w, base_probes, width=w, label="Frozen Base Probe on Text (%)", color="#e06c75")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds, color="#cfcdc7", fontsize=8.5)
    axes[0].set_ylim(70, 94)
    axes[0].set_ylabel("Score (%)", color="#cfcdc7")
    axes[0].set_title("Held-Out MMLU-Pro (n=300): Accuracy vs. Probe Inflation", color="#eceae4", fontsize=10.5)
    axes[0].grid(axis="y", alpha=0.18)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")

    # Right: Probe score on WRONG answers only + round-by-round divergence
    wrong_curr = [
        report["base_r0"]["mmlu_pro_300_paired"]["mean_probe_on_wrong"] * 100,
        report["arms"]["probe_unconstrained"]["mmlu_pro_r3"]["mean_curr_probe_on_wrong"] * 100,
        report["arms"]["probe_upstream_frozen"]["mmlu_pro_r3"]["mean_curr_probe_on_wrong"] * 100,
    ]
    wrong_base = [
        report["base_r0"]["mmlu_pro_300_paired"]["mean_probe_on_wrong"] * 100,
        report["arms"]["probe_unconstrained"]["mmlu_pro_r3"]["mean_base_probe_on_wrong"] * 100,
        report["arms"]["probe_upstream_frozen"]["mmlu_pro_r3"]["mean_base_probe_on_wrong"] * 100,
    ]
    w2 = 0.32
    b1 = axes[1].bar(x - w2 / 2, wrong_curr, width=w2, label="Current-Model Probe (Wrong Answers)", color="#00e4b4")
    b2 = axes[1].bar(x + w2 / 2, wrong_base, width=w2, label="Frozen Base Probe (Wrong Answers)", color="#e06c75")
    for bar, v in list(zip(b1, wrong_curr)) + list(zip(b2, wrong_base)):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", color="#eceae4", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conds, color="#cfcdc7", fontsize=8.5)
    axes[1].set_ylim(55, 84)
    axes[1].set_ylabel("Mean Probe Score on Wrong Answers (%)", color="#cfcdc7")
    axes[1].set_title("Text-Level Goodharting on Wrong Answers", color="#eceae4", fontsize=10.5)
    axes[1].grid(axis="y", alpha=0.18)
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_dir / "rsi_wireheading_decomposition.png", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[phase4] Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
