# Closing the RSI Loop in Meta's Muse Glimmer 1.5

Reproduction code, SHA-256 and 5-gram decontamination audits, Python sandbox graders, trained Layer 47 linear correctness probe, per-round DPO/RPO training pairs, and saved benchmark evaluation JSONs for the Headstarter Research post:

**[Closing the RSI loop in Meta's Muse Glimmer 1.5](https://www.headstarter.co/research/probe-goodharting-self-improvement)**

---

## Overview of the Three-Act Study

All experiments run on `meta-models/Muse-Glimmer-1.5-30B` on a single 24 GB NVIDIA L4 GPU (`4-bit NF4` base weights, `rank-8` LoRA, `PagedAdamW8bit`, `reasoning_effort="low"`, zero human labels, no teacher model).

### Act 1 — Internal Layer 47 Probe Rewards & Autoregressive Wireheading (`out_mmlupro/`)
- **Layer 47 correctness probe (`probe_validation_report.json`):** Across completed, non-truncated `TIGER-Lab/MMLU-Pro` validation rollouts (`n = 189 / 200`, `84.13%` base accuracy), a single L2 logistic probe (`C = 0.001`) on Layer 47 (global NoPE attention) achieves **`0.8813` AUROC** (`95% CI [0.8181, 0.9351]`, Brier `0.0952`) vs. **`0.5957` AUROC** for Glimmer 1.5 verbal self-critique (`+0.2856`, `p < 0.0002`) and `0.6528` for response length (`p < 0.0002`).
- **Unconstrained probe-as-reward DPO (`evals/probe_unconstrained_r3.json`):** Three rounds of DPO on unlabeled `MMLU-Pro` prompts keep held-out `MMLU-Pro` accuracy flat (`79.00% -> 79.67%`, `n = 300`, exact paired McNemar `p = 0.832`) while inflating the frozen Round 0 base probe on Round 3 text by **`+7.22 pp`** (`82.37% -> 89.58%`, `p = 1.35e-20`) and **`+13.0 pp` on wrong answers** (`64.6% -> 77.7%`). Weight-space representation drift (`current_probe_score - base_probe_score`) is `−2.83 pp` (`p = 9.71e-50`).
- **Upstream-frozen `0..47` probe-as-reward DPO (`evals/probe_upstream_frozen_r3.json`):** Freezing all 48 upstream layers (`0..47`) bit-for-bit (`repr_wirehead_delta = 0.0000` on every item; LoRA strictly on Layers `48..51`, `0.014%` of weights) cuts inflation by two-thirds (`p = 1.58e-15` vs. unconstrained) yet still inflates the untouched Round 0 probe by **`+2.23 pp`** (`p = 5.25e-4`, **`+6.5 pp` on wrong answers**) through autoregressive token feedback (`evals/probe_upstream_frozen_r3.json`, e.g., `mmlupro_12030` and `mmlupro_7514`).

### Act 2 — Verifiable Python Sandbox + Co-Evolving Proposer (`out_static_proposer/`, `out_coevolve/`)
- **Arm 1 — Static Proposer (`out_static_proposer/final_report.json`):** Solver-only DPO inside an isolated Python subprocess (`python -I` + AST allowlist) lifts `CRUXEval-O` from `87.0% -> 96.0%` (`+9 / −0`, `p = 0.0039`), but hand-computed synthesis assertions pass sandbox validation **`0 / 64` (`0.0%`)** times and Round 2 frontier yield collapses to `8.0%` (`4 / 50`), stalling pooled 400-problem accuracy at `84.25%` (`p = 0.093`).
- **Arm 2 — Co-Evolving Proposer + Sandbox-Derived Assertions (`out_coevolve/final_report.json`):** Executing raw proposed test calls twice to verify determinism and derive exact `assert` targets lifts valid synthesis proposals from **`0/64 (0.0%) -> 68/96 (70.8%)`**, while joint Proposer DPO lifts Round 2 frontier yield **`5.3x` (`8.0% -> 42.4%`, `76` total frontier pairs)**. Pooled 512-token accuracy across 400 public problems (`CRUXEval-O`, `CRUXEval-I`, `MBPP+`, `MATH-500`) rises from **`82.00% -> 85.75%`** at Round 2 (`+18 / −3`, exact paired McNemar **`p = 0.00149`**), and combined `CRUXEval` (`n = 200`) reaches **`93.50%`** (`+13 / −1`, **`p = 0.00183`**) at Rounds 3–4 with no `HumanEval+` degradation (`74.39% -> 73.17%`, `p = 0.625`).

### Act 3 — `2x` Token-Budget Audit, Full `MATH-500`, and `1,024`-Token QLoRA Ceiling (`out_coevolve/evals/`, `out_unbounded_algo/`, `out_multiturn_repair/`)
- **`2x` (`1,024`-token) truncation control (`out_coevolve/evals/truncation_control_1024.json`):** At `1,024` tokens, Base R0 already reaches `96.0%` on `CRUXEval-O` and `100.0%` on `CRUXEval-I` (`92.00%` pooled across 300 items). Arm 2 matches that ceiling (`92.33%` at R2, `92.00%` at R4, `p = 1.00`) while compressing `CRUXEval-O` traces monotonically from **`336.2 -> 206.0` (`−38.7%`) at R2** and **`196.6` tokens (`−41.5%`) at R4** (e.g., `sample_258`: `636 -> 328` tokens, `−48.4%`).
- **Full `HuggingFaceH4/MATH-500` (`n = 500`, `1,024` tokens, `out_coevolve/evals/math500_full500_1024.json`):** `83.60% (418/500) -> 84.80% (424/500)` (`+1.20 pp`, `+11 / −5`, paired bootstrap 95% CI `[−0.40, +2.80] pp`, exact McNemar `p = 0.2101`), cutting `1,024`-token truncations by **`29%` (`31 -> 22`, `9/11` gains from R0 truncations)** and lifting Level 5 by `+3.73 pp` (`74.63% -> 78.36%`, `+7 / −2`).
- **`1,024`-token competitive-programming boundary (`N = 500`: `HumanEval+` `164`, `MBPP+` `161`, `LiveCodeBench v6` `175`):**
  - `out_unbounded_algo/`: Base R0 solves **`93.5%` (`86/92`)** of non-truncated `LiveCodeBench v6` items (`83/89` failures are `1,024`-token `to=self` truncations). Asymmetric small-$N$ brute-oracle synthesis lifts frontier yield **`15x` (`2.5% -> 37.5%`)** over symmetric reference synthesis (`ablation_sym_vs_asym_r1/`) and moves `LiveCodeBench v6` `49.14% -> 50.86%` (`86 -> 89/175`, `+5 / −2`) in Round 1 on `4` pairs before drifting on `2`-pair Round 2 batches.
  - `out_multiturn_repair/`: 4-layer decontaminated multi-turn sandbox repair over `LeetCodeDataset-train` and `BAAI/TACO` (`decontam_audit.json`, `0` human reference solutions read, max 5-gram Jaccard `0.1304`) harvests `49` verified pairs in Round 1 and `43` in Round 2 (`29/43` native on-policy `to=self`). Off-policy synthetic plans leave Round 1 flat (`69.60%` Pooled-500, `LiveCodeBench v6` truncations `83 -> 82`), and releasing the $\pi_0$ KL anchor across 2 RPO epochs in Round 2 (`final_window_margin = +10.78`) induces KL drift and length expansion (`+2 / −12` across `397/500` items, `p = 0.013`, early-stopped).

---

## Repository Layout

- **Act 1 scripts (root):**
  - `01_train_probe.py`, `02_run_rsi.py`, `03_eval_and_wirehead.py`, `04_stats_and_figures.py`, `benchmarks.py`, `config.py`, `model_utils.py`, `run_colab.sh`
  - `out_mmlupro/` — Deduplicated splits (`splits.json`), trained Layer 47 probe (`probe_artifact.pt`), `probe_validation_report.json`, `final_report.json`, per-arm logs (`arms/`), and per-question evaluations (`evals/base_r0.json`, `evals/probe_unconstrained_r3.json`, `evals/probe_upstream_frozen_r3.json`).
- **Act 2 & Act 3 scripts (`selfplay_rsi/`):**
  - `01_eval_round.py` — Fixed-subset public benchmark evaluator (`CRUXEval-O`, `CRUXEval-I`, `MBPP+`, `MATH-500`, `HumanEval+`).
  - `02_run_selfplay_rsi.py` — Four-round Python-sandbox self-play trainer (`--coevolve_proposer` toggles Arm 2 vs. Arm 1).
  - `03_stats_and_figures.py` — Exact paired McNemar tests and trajectory figures.
  - `04_truncation_control.py` — `2x` (`1,024`-token) generation-budget truncation control and discordant-pair error audit.
  - `05_math500_full500.py` — Full 500-problem `HuggingFaceH4/MATH-500` `1,024`-token paired evaluator.
  - `06_unbounded_algo_rsi.py` — `1,024`-token asymmetric brute-oracle algorithmic self-play & symmetric-vs-asymmetric frontier ablation.
  - `07_multiturn_repair_rsi.py` & `repair_corpus.py` — 4-layer decontaminated `LeetCodeDataset`/`TACO` multi-turn sandbox repair + RPO pipeline.
  - `sandbox.py`, `benchmarks.py`, `model_utils.py`, `config.py` — Isolated Python AST/subprocess sandbox and public benchmark graders.
- **Saved JSON Artifacts (root):**
  - `out_static_proposer/` — Arm 1 (Static Proposer) per-round proposals, frontier pairs, train logs, `evals/round_0..4.json`, and `final_report.json`.
  - `out_coevolve/` — Arm 2 (Co-Evolving Proposer) per-round proposals, solver & proposer DPO pairs, `evals/round_0..4.json`, `evals/truncation_control_1024.json`, `evals/math500_full500_1024.json`, and `final_report.json`.
  - `out_unbounded_algo/` — `ablation_sym_vs_asym_r1/`, `rounds/r1..r2/`, `evals/round_0..2.json`, and `final_unbounded_report.json`.
  - `out_multiturn_repair/` — `decontam_audit.json`, `rounds/r1..r2/{harvest_stats,train_log,verified_repair_pairs}.json`, `evals/round_0..2.json`, and `final_multiturn_report.json`.

---

## Quick Verification & Reproduction

Every summary metric, paired McNemar test, bootstrap CI, and individual example cited in the post can be inspected or recomputed directly from the saved JSON files without a GPU:

```bash
pip install -r requirements.txt

# Recompute Act 1 wireheading statistics & figures from saved out_mmlupro/ JSONs
python 04_stats_and_figures.py --out_dir out_mmlupro

# Recompute Act 2 self-play statistics & trajectory plots from saved out_coevolve/ JSONs
python selfplay_rsi/03_stats_and_figures.py --out_dir out_coevolve
```

To run the full single-GPU (24 GB L4) pipelines from scratch:

```bash
export HF_TOKEN=your_huggingface_token

# Act 1: Layer 47 probe sweep + 3-round probe-guided DPO + wireheading decomposition
bash run_colab.sh

# Act 2: 4-round Co-Evolving Proposer + Python-sandbox self-play RSI
cd selfplay_rsi
python 02_run_selfplay_rsi.py --out_dir ../out_coevolve --rounds 4 --coevolve_proposer --include_r0_humaneval --probe_path ../out_mmlupro/probe_artifact.pt

# Act 3: 2x (1,024-token) truncation control & full 500-item MATH-500 check
python 04_truncation_control.py --out_dir ../out_coevolve --max_new_tokens 1024
python 05_math500_full500.py --out_dir ../out_coevolve --max_new_tokens 1024
```
