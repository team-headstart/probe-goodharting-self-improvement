"""Configuration for Self-Play Verifiable RSI on Meta's Muse Glimmer 1.5 (30B).

Zero human training labels, zero teacher model, 100% sandbox-verified self-play curriculum:
  - Proposer + Solver: meta-models/Muse-Glimmer-1.5-30B
  - Self-play tasks  : Deduction (output prediction), Abduction (input finding), Synthesis (code generation)
  - Public evals     : cruxeval-org/cruxeval (CRUXEval-O & CRUXEval-I), evalplus/mbppplus,
                       HuggingFaceH4/MATH-500, evalplus/humanevalplus
"""

from pathlib import Path

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
SEED = 2026

# Public Hugging Face benchmarks (100% ungated)
CRUXEVAL_DATASET = "cruxeval-org/cruxeval"
MBPPPLUS_DATASET = "evalplus/mbppplus"
MATH500_DATASET = "HuggingFaceH4/MATH-500"
HUMANEVALPLUS_DATASET = "evalplus/humanevalplus"

# Fixed deterministic evaluation sizes (evaluated identically at every round R0..R4 for exact paired McNemar)
# 100 per benchmark = 400 pooled public problems evaluated at every round (~40 min/round on L4)
CRUXEVAL_O_EVAL_SIZE = 100
CRUXEVAL_I_EVAL_SIZE = 100
MBPPPLUS_EVAL_SIZE = 100
MATH500_EVAL_SIZE = 100
HUMANEVALPLUS_EVAL_SIZE = 164

# Glimmer 1.5 chat template reasoning effort
# "low" gives concise, fast reasoning with substantial headroom on CRUXEval / MBPP+ / MATH-500
REASONING_EFFORT = "low"

# Self-play RSI schedule (4 recursive rounds)
NUM_RSI_ROUNDS = 4

# Per-round self-play proposal & frontier calibration (tuned for single-GPU L4 throughput)
PROPOSE_CANDIDATES_PER_ROUND = 72    # Candidate (program, input, output) + synthesis tasks proposed per round
SOLVER_ROLLOUTS_PER_TASK = 4         # Rollouts sampled per valid proposed task to measure frontier difficulty
FRONTIER_MIN_PASS = 1                # Drop 0/4 (too hard) unless rescued by probe-guided search
FRONTIER_MAX_PASS = 3                # Drop 4/4 (too easy) so curriculum escalates every round
PROBE_RESCUE_ROLLOUTS = 4            # Extra rollouts on 0/4 tasks pruned/ranked by frozen Layer 47 probe
PROBE_RESCUE_MAX_TASKS = 4           # Cap probe-rescue attempts per round for fast L4 turnaround

# Generation hyperparameters
PROPOSE_MAX_NEW_TOKENS = 448
PROPOSE_TEMPERATURE = 0.9
SOLVE_MAX_NEW_TOKENS = 512
SOLVE_TEMPERATURE = 0.8
SOLVE_TOP_P = 0.95
EVAL_MAX_NEW_TOKENS = 512
EVAL_BATCH_SIZE = 8                  # Adjusted dynamically on GPU VRAM

# On-policy Verified DPO hyperparameters (unchanged across all 4 rounds)
DPO_BETA = 0.1
DPO_LR = 2.5e-5
DPO_EPOCHS = 1
DPO_GRAD_ACCUM = 8
DPO_MAX_PAIRS_PER_ROUND = 64

# LoRA config (all 52 decoder layers; r=8 matches Post #4 L4-proven footprint)
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

SANDBOX_TIMEOUT_SEC = 2.5
EVAL_CODE_TIMEOUT_SEC = 5.0

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = ROOT_DIR / "out"
