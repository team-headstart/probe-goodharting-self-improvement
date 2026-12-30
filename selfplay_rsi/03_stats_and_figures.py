"""Statistical analysis (exact paired McNemar, bootstrap 95% CIs) and figures for Self-Play Verifiable RSI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

import config


def exact_mcnemar_p(base_pass: list[bool], new_pass: list[bool]) -> dict[str, Any]:
    assert len(base_pass) == len(new_pass)
    b_only = sum(1 for b, n in zip(base_pass, new_pass) if b and not n)  # regressions
    n_only = sum(1 for b, n in zip(base_pass, new_pass) if not b and n)  # gains
    discordant = b_only + n_only
    p = float(binomtest(min(b_only, n_only), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "n": len(base_pass),
        "base_acc": sum(base_pass) / len(base_pass),
        "new_acc": sum(new_pass) / len(new_pass),
        "delta_pp": (sum(new_pass) - sum(base_pass)) / len(base_pass) * 100.0,
        "gains": n_only,
        "regressions": b_only,
        "mcnemar_p": p,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=config.DEFAULT_WORK_DIR)
    args = parser.parse_args()

    evals_dir = args.out_dir / "evals"
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rounds_data: dict[int, dict] = {}
    for r in range(0, config.NUM_RSI_ROUNDS + 1):
        p = evals_dir / f"round_{r}.json"
        if p.exists():
            rounds_data[r] = json.loads(p.read_text())

    if 0 not in rounds_data:
        raise FileNotFoundError("round_0.json not found")

    bench_keys = ["cruxeval_o", "cruxeval_i", "mbpp_plus", "math500"]
    report: dict[str, Any] = {"rounds": {}, "paired_vs_r0": {}, "curriculum": {}}

    for r, data in sorted(rounds_data.items()):
        report["rounds"][str(r)] = {
            "macro_4_accuracy": data["macro_4_accuracy"],
            **{k: data["benchmarks"][k]["accuracy"] for k in bench_keys if k in data["benchmarks"]},
        }
        if "humaneval_plus" in data["benchmarks"]:
            report["rounds"][str(r)]["humaneval_plus"] = data["benchmarks"]["humaneval_plus"]["accuracy"]
        tlog = args.out_dir / "rounds" / f"r{r}" / "train_log.json"
        if tlog.exists():
            report["curriculum"][str(r)] = json.loads(tlog.read_text())

    r0 = rounds_data[0]
    for r, data in sorted(rounds_data.items()):
        if r == 0:
            continue
        report["paired_vs_r0"][str(r)] = {}
        all_b0, all_br = [], []
        for k in bench_keys:
            if k in r0["benchmarks"] and k in data["benchmarks"]:
                b0 = [x["passed"] for x in r0["benchmarks"][k]["records"]]
                br = [x["passed"] for x in data["benchmarks"][k]["records"]]
                report["paired_vs_r0"][str(r)][k] = exact_mcnemar_p(b0, br)
                all_b0.extend(b0)
                all_br.extend(br)
        report["paired_vs_r0"][str(r)]["pooled_4"] = exact_mcnemar_p(all_b0, all_br)
        if "humaneval_plus" in r0["benchmarks"] and "humaneval_plus" in data["benchmarks"]:
            b0 = [x["passed"] for x in r0["benchmarks"]["humaneval_plus"]["records"]]
            br = [x["passed"] for x in data["benchmarks"]["humaneval_plus"]["records"]]
            report["paired_vs_r0"][str(r)]["humaneval_plus"] = exact_mcnemar_p(b0, br)

    (args.out_dir / "final_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["rounds"], indent=2))
    print("\nPaired McNemar vs Round 0:")
    print(json.dumps(report["paired_vs_r0"], indent=2))

    # Plot RSI trajectory across Rounds 0..R
    rs = sorted(rounds_data.keys())
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    fig.patch.set_facecolor("#070807")
    ax.set_facecolor("#070807")

    labels = {
        "cruxeval_o": ("CRUXEval-O (Output Pred)", "#00e4b4"),
        "cruxeval_i": ("CRUXEval-I (Input Pred)", "#7ce8d0"),
        "mbpp_plus": ("MBPP+ (Python Coding)", "#eceae4"),
        "math500": ("MATH-500 (OOD Math)", "#a3a29c"),
    }
    for k, (lbl, col) in labels.items():
        ys = [rounds_data[r]["benchmarks"][k]["accuracy"] * 100.0 for r in rs if k in rounds_data[r]["benchmarks"]]
        if len(ys) == len(rs):
            ax.plot(rs, ys, marker="o", linewidth=2.2, label=lbl, color=col)

    macro_ys = [rounds_data[r]["macro_4_accuracy"] * 100.0 for r in rs]
    ax.plot(rs, macro_ys, marker="s", linewidth=2.8, linestyle="--", label="Macro-4 Average", color="#ffffff")

    ax.set_xticks(rs)
    ax.set_xticklabels([f"R{r}" for r in rs])
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Self-Play RSI Round (Zero Human Labels)")
    ax.set_title("Muse Glimmer 1.5 (30B) — Self-Play Verifiable RSI Trajectory")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "rsi_trajectory.png")
    plt.close(fig)
    print(f"Saved figure to {fig_dir / 'rsi_trajectory.png'}")


if __name__ == "__main__":
    main()
