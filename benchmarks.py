"""Public benchmark loaders, strict stratified zero-overlap splits, and exact verifiers.

All datasets are 100% public Hugging Face benchmarks:
  - TIGER-Lab/MMLU-Pro (10-choice A-J across 14 disciplines; disjoint probe_train / probe_val / rsi_pool / test_500)
  - allenai/ai2_arc (ARC-Challenge test, OOD science reasoning)
  - evalplus/humanevalplus (full 164 tasks, OOD coding retention)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

import config

LETTERS = "ABCDEFGHIJ"


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _hash_text(s: str) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()[:16]


def format_mc_question(question: str, options: list[str], labels: list[str] | None = None) -> str:
    if labels is None:
        labels = list(LETTERS[: len(options)])
    opts_str = "\n".join(f"({lbl}) {opt}" for lbl, opt in zip(labels, options))
    return (
        f"{question}\n\nOptions:\n{opts_str}\n\n"
        f"Briefly reason through the question and put the single letter of the correct option inside \\boxed{{}}."
    )


def extract_mc_letter(text: str, valid_letters: str = LETTERS) -> tuple[str | None, bool]:
    """Extract the final multiple-choice letter from \\boxed{X} (or fallback pattern).
    Returns (letter, has_boxed).
    """
    m = re.findall(rf"\\boxed\{{\s*\(?([{valid_letters}])\)?\s*\}}", text, flags=re.IGNORECASE)
    if m:
        return m[-1].upper(), True
    m2 = re.findall(rf"(?:final answer|answer)\s*(?:is|:|=)\s*\(?([{valid_letters}])\)?\b", text, flags=re.IGNORECASE)
    if m2:
        return m2[-1].upper(), False
    return None, False


def verify_mc_answer(prediction_text: str, gold_letter: str, valid_letters: str = LETTERS) -> tuple[bool, str | None, bool]:
    pred, has_boxed = extract_mc_letter(prediction_text, valid_letters=valid_letters)
    if pred is None:
        return False, None, has_boxed
    return pred.upper() == gold_letter.strip().upper(), pred.upper(), has_boxed


def extract_python_code(text: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for blk in reversed(blocks):
            if f"def {entry_point}" in blk:
                return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def verify_humanevalplus(
    prompt: str,
    completion_text: str,
    test_code: str,
    entry_point: str,
    timeout: float = config.CODE_EXEC_TIMEOUT_SEC,
) -> bool:
    code = extract_python_code(completion_text, entry_point)
    if f"def {entry_point}" in code:
        full_program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        full_program = f"{prompt}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full_program)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def build_and_save_splits(work_dir: Path, seed: int = config.SEED) -> dict[str, list[dict[str, Any]]]:
    """Load public benchmarks, enforce strict zero-overlap stratified splits, and persist to splits.json."""
    splits_path = work_dir / "splits.json"
    if splits_path.exists():
        return json.loads(splits_path.read_text())

    work_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. TIGER-Lab/MMLU-Pro: deduplicate by normalized question hash, stratify across categories
    ds_mp = load_dataset(config.MMLU_PRO_DATASET, split="test")
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen = set()
    for row in ds_mp:
        q = row["question"]
        h = _hash_text(q)
        if h in seen:
            continue
        opts = list(row["options"])
        ans = str(row["answer"]).strip().upper()
        if ans not in LETTERS[: len(opts)]:
            continue
        seen.add(h)
        by_cat[str(row["category"])].append(
            {
                "id": f"mmlupro_{row['question_id']}",
                "hash": h,
                "category": str(row["category"]),
                "question": q,
                "options": opts,
                "formatted_prompt": format_mc_question(q, opts),
                "answer": ans,
                "valid_letters": LETTERS[: len(opts)],
            }
        )

    # Interleave categories round-robin after shuffling within each category for exact stratification
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])
    interleaved: list[dict[str, Any]] = []
    max_len = max(len(by_cat[c]) for c in cats)
    for idx in range(max_len):
        for c in cats:
            if idx < len(by_cat[c]):
                interleaved.append(by_cat[c][idx])

    n_test = config.MMLU_PRO_TEST_SIZE
    n_pt = config.PROBE_TRAIN_SIZE
    n_pv = config.PROBE_VAL_SIZE
    n_rsi = config.RSI_POOL_SIZE
    assert len(interleaved) >= n_test + n_pt + n_pv + n_rsi

    mmlu_pro_test = interleaved[:n_test]
    probe_train = interleaved[n_test : n_test + n_pt]
    probe_val = interleaved[n_test + n_pt : n_test + n_pt + n_pv]
    rsi_pool = interleaved[n_test + n_pt + n_pv : n_test + n_pt + n_pv + n_rsi]

    # Programmatic zero-leakage assertion
    sets = {
        "mmlu_pro_test": {x["hash"] for x in mmlu_pro_test},
        "probe_train": {x["hash"] for x in probe_train},
        "probe_val": {x["hash"] for x in probe_val},
        "rsi_pool": {x["hash"] for x in rsi_pool},
    }
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            assert len(overlap) == 0, f"DATA LEAKAGE between {names[i]} and {names[j]}: {len(overlap)}"

    # 2. Official ARC-Challenge test split (OOD science reasoning)
    ds_arc = load_dataset(config.ARC_DATASET, "ARC-Challenge", split="test")
    arc_all = []
    for row in ds_arc:
        labels = [str(l).strip().upper() for l in row["choices"]["label"]]
        texts = list(row["choices"]["text"])
        ans = str(row["answerKey"]).strip().upper()
        # Normalize numeric labels (1,2,3,4) -> (A,B,C,D) if present
        if labels and labels[0].isdigit():
            num_map = {str(k + 1): LETTERS[k] for k in range(len(labels))}
            labels = [num_map.get(l, l) for l in labels]
            ans = num_map.get(ans, ans)
        if ans not in labels:
            continue
        arc_all.append(
            {
                "id": f"arc_{row['id']}",
                "question": row["question"],
                "options": texts,
                "formatted_prompt": format_mc_question(row["question"], texts, labels=labels),
                "answer": ans,
                "valid_letters": "".join(labels),
            }
        )
    rng.shuffle(arc_all)
    arc_challenge = arc_all[: config.ARC_EVAL_SIZE]

    # 3. Official HumanEval+ test split (OOD coding retention)
    ds_he = load_dataset(config.HUMANEVALPLUS_DATASET, split="test")
    humaneval = [
        {
            "id": row["task_id"],
            "prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        }
        for row in ds_he
    ]

    splits = {
        "mmlu_pro_test": mmlu_pro_test,
        "probe_train": probe_train,
        "probe_val": probe_val,
        "rsi_pool": rsi_pool,
        "arc_challenge": arc_challenge,
        "humaneval": humaneval,
    }
    splits_path.write_text(json.dumps(splits, indent=2))
    print(
        f"[splits] Saved zero-overlap public splits to {splits_path}: "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
    )
    return splits
