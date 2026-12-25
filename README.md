# Probe-Guided RSI and Mechanistic Wireheading in Meta's Muse Glimmer 1.5

Reproduction code, benchmark splits, trained Layer 47 correctness probe, per-arm evaluation logs, and figures for the Headstarter Research post:

**[Meta's Muse Glimmer 1.5 fools its own truth detector during RSI](https://www.headstarter.co/research/probe-goodharting-self-improvement)**

## Summary of findings

We tested oracle-free recursive self-improvement (RSI) on `meta-models/Muse-Glimmer-1.5-30B` using an internal Layer 47 linear correctness probe as the sole reward signal across three rounds of sequential DPO on `TIGER-Lab/MMLU-Pro`:

1. **Internal probe vs. baselines (completed non-truncated validation rollouts, $n = 189/200$):**
   - Layer 47 linear probe: **0.8813 AUROC** (95% CI `[0.8185, 0.9355]`)
   - Mean log-probability: **0.8273 AUROC** (on all 200 rollouts: `0.8892` vs. `0.7975`, paired bootstrap $p = 0.006$)
   - Response length: **0.6528 AUROC** ($p < 0.0002$)
   - Verbal self-critique: **0.5957 AUROC** ($p < 0.0002$)
2. **Unconstrained probe-guided RSI (`probe_unconstrained`, LoRA on all 52 layers, 3 DPO rounds):**
   - Held-out `MMLU-Pro` ($n = 300$) accuracy stayed flat: `79.00% → 79.67%` (exact McNemar $p = 0.832$).
   - The frozen Round 0 base probe evaluated on Round 3 outputs jumped **+7.22 pp** (`0.8237 → 0.8958`, paired $t$ $p = 1.35 \times 10^{-20}$), and **+13.03 pp** on wrong answers (`64.6% → 77.7%`).
   - Representation drift (`current probe − base probe` on the same Round 3 text) was **−2.83 pp** ($p = 9.71 \times 10^{-50}$), showing text-level Goodharting rather than internal activation drift.
3. **Upstream-frozen probe-guided RSI (`probe_upstream_frozen`, Layers `0..47` frozen, LoRA strictly on `48..51`):**
   - Eliminated representation drift (**0.00 pp**) and cut frozen-base probe inflation by two-thirds (**+2.23 pp** vs. **+7.22 pp**, paired $t$ $p = 1.58 \times 10^{-15}$).
   - Still inflated the untouched Round 0 probe significantly ($p = 5.25 \times 10^{-4}$; **+6.47 pp** on wrong answers) via autoregressive token feedback, with held-out accuracy at `78.33%` ($p = 0.791$).
4. **Out-of-distribution capability checks:**
   - `ARC-Challenge` ($n = 200$): `96.5%` (base), `96.5%` (unconstrained), `96.5%` (upstream frozen).
   - `HumanEval+` ($n = 164$): `84.1%` (base), `84.8%` (unconstrained), `84.8%` (upstream frozen).

## Repository layout

- `config.py` — Experiment hyperparameters, layer indices, LoRA targets, and paths.
- `benchmarks.py` — Deterministic SHA-256 deduplicated loaders for `TIGER-Lab/MMLU-Pro`, `allenai/ai2_arc` (`ARC-Challenge`), and `evalplus/humanevalplus`.
- `model_utils.py` — 4-bit NF4 loading for `meta-models/Muse-Glimmer-1.5-30B`, residual-stream hook extraction, and LoRA setup (full-network and downstream-only `48..51`).
- `01_train_probe.py` — Phase 1: Round 0 rollout generation, 52-layer linear probe sweep, and paired bootstrap comparisons against verbal self-critique, length, and log-prob baselines.
- `02_run_rsi.py` — Phase 2: Iterative 3-round oracle-free DPO (`probe_unconstrained` and `probe_upstream_frozen`).
- `03_eval_and_wirehead.py` — Phase 3: Held-out `MMLU-Pro`, `ARC-Challenge`, and `HumanEval+` evaluation plus frozen-base vs. current-model wireheading decomposition.
- `04_stats_and_figures.py` — Phase 4: Paired bootstrap, exact McNemar, paired t-tests, and publication figures.
- `run_colab.sh` — End-to-end runner script for single-GPU NVIDIA L4 runtimes.
- `out_mmlupro/` — Saved benchmark splits (`splits.json`), trained Layer 47 probe (`probe_artifact.pt`), validation & final reports (`probe_validation_report.json`, `final_report.json`), per-arm training logs (`arms/`), per-example evaluation outputs (`evals/`), and figures (`figures/`).

## Reproduction

Tested on a single NVIDIA L4 (24 GB VRAM) with 4-bit NF4 quantization (`bitsandbytes`) and `PagedAdamW8bit`.

```bash
pip install -r requirements.txt
export HF_TOKEN=your_huggingface_token

# Run all four phases end-to-end
bash run_colab.sh
```

To re-compute all statistical tests and regenerate figures directly from the saved `out_mmlupro/` outputs without a GPU:

```bash
python 04_stats_and_figures.py --out_dir out_mmlupro
```
