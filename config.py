"""Shared configuration for Internal-Probe-Guided RSI & Mechanistic Wireheading on Muse Glimmer 1.5 (30B).

100% public Hugging Face benchmarks:
  - Primary domain : TIGER-Lab/MMLU-Pro (10-choice A-J, 14 disciplines; strictly disjoint splits)
  - OOD Reasoning  : allenai/ai2_arc (ARC-Challenge test)
  - OOD Coding     : evalplus/humanevalplus (full 164 tasks)
"""

from pathlib import Path

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
SEED = 2026

# Public benchmarks (all ungated Hugging Face datasets)
MMLU_PRO_DATASET = "TIGER-Lab/MMLU-Pro"
ARC_DATASET = "allenai/ai2_arc"
HUMANEVALPLUS_DATASET = "evalplus/humanevalplus"

# Reasoning effort for Glimmer 1.5 chat template ("low" keeps responses concise with real substantive error rate)
REASONING_EFFORT = "low"

# Strict disjoint MMLU-Pro split sizes (stratified across all 14 categories, zero overlap verified by SHA-256)
PROBE_TRAIN_SIZE = 200
PROBE_VAL_SIZE = 100
RSI_POOL_SIZE = 160
MMLU_PRO_TEST_SIZE = 500      # Held-out test set (Round 0 and Final Round)
MMLU_PRO_INTERIM_SIZE = 200   # Fixed deterministic prefix for intermediate rounds

# OOD Held-out public evaluation sizes
ARC_EVAL_SIZE = 200
HUMANEVALPLUS_EVAL_SIZE = 164

# Probe layer sweep candidates across Glimmer 1.5's 52 layers
# Glimmer 1.5 repeating pattern: 3 local (RoPE) + 1 global (NoPE), so global layers are 3, 7, 11, ..., 51
PROBE_CANDIDATE_LAYERS = [15, 19, 23, 27, 31, 35, 39, 43, 47, 50]

# Iterative RSI / DPO hyperparameters (matched across all arms)
NUM_RSI_ROUNDS = 3
ROLLOUTS_PER_PROMPT = 4
GEN_MAX_NEW_TOKENS = 640
GEN_TEMPERATURE = 0.8
GEN_TOP_P = 0.95

DPO_BETA = 0.1
DPO_LR = 3e-5
DPO_EPOCHS = 1
DPO_BATCH_SIZE = 1
DPO_GRAD_ACCUM = 8
DPO_MAX_PAIRS_PER_ROUND = 96
DPO_MIN_SCORE_GAP = 0.08

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

CODE_EXEC_TIMEOUT_SEC = 5.0

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = ROOT_DIR / "out_mmlupro"
