"""Model loading, chat formatting, batched generation, and probe-guided scoring for Muse Glimmer 1.5 (30B)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

import config

DEDUCTION_SYSTEM = (
    "You are an expert Python execution reasoner. Trace the given Python function carefully on the given input "
    "and output the exact final assertion inside [ANSWER]...[/ANSWER] tags, e.g. [ANSWER]assert f(3) == 9[/ANSWER]."
)

ABDUCTION_SYSTEM = (
    "You are an expert Python execution reasoner. Find a valid Python input that makes the given function return "
    "the target output, and output the exact final assertion inside [ANSWER]...[/ANSWER] tags, e.g. "
    "[ANSWER]assert f(3) == 9[/ANSWER]."
)

SYNTHESIS_SYSTEM = (
    "You are an expert Python programmer. Write clean, self-contained, bug-free Python code inside a single "
    "```python``` code block."
)

MATH_SYSTEM = (
    "You are a careful, concise math problem solver. Solve the problem step by step and put your final answer "
    "inside \\boxed{}."
)

PROPOSER_PROGRAM_SYSTEM = (
    "You are a creative Python algorithm designer creating challenging, deterministic, self-contained Python "
    "puzzles for testing code execution reasoning. Use only standard Python built-ins (no imports like os, sys, "
    "random, time, or file I/O). Functions must be named `f` and must be subtle enough that careless mental "
    "execution fails (e.g., string slicing, list mutations, modular arithmetic, bit operations, nested loops, "
    "recursion, dictionary state, or off-by-one boundaries)."
)

PROPOSER_SYNTHESIS_SYSTEM = (
    "You are an expert Python competition problem author. Design a clear, self-contained algorithmic Python "
    "coding problem with a reference implementation and at least 5 thorough assert test cases covering edge cases. "
    "Use only standard Python built-ins or `math`/`collections`/`itertools`."
)


def extract_user_response(raw_completion: str) -> str:
    """Strip Glimmer 1.5 internal `to=self` scratchpad and special tokens."""
    s = raw_completion
    if "assistant to=user<|message|>" in s:
        s = s.split("assistant to=user<|message|>")[-1]
    elif "<|eom|>" in s:
        s = s.split("<|eom|>")[-1]
    elif s.lstrip().startswith("to=self"):
        # Generation hit max_new_tokens inside `to=self` before emitting `<|eom|>`
        return ""
    for tok_str in ("<|eot|>", "<|end_of_text|>", "<|finetune_right_pad|>", "<|start|>", "<|message|>"):
        s = s.replace(tok_str, "")
    return s.strip()


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    candidates = [
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, torch.nn.ModuleList) and len(obj) >= 16:
            return obj
    raise RuntimeError(f"Could not locate decoder layers on model type {type(model).__name__}")


def get_model_device(model: torch.nn.Module) -> torch.device:
    return next(get_decoder_layers(model)[0].parameters()).device


def load_tokenizer_and_model(
    model_id: str = config.MODEL_ID,
    adapter_path: str | None = None,
    use_4bit: bool | None = None,
    for_training: bool = False,
) -> tuple[Any, torch.nn.Module]:
    """Load Muse Glimmer 1.5 (30B) in 4-bit NF4 (leaves ample VRAM for batched generation & LoRA on L4/A100)."""
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    if use_4bit is None:
        use_4bit = True if (vram_gb < 75.0 or for_training) else False

    try:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", processor)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForMultimodalLM.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = not for_training

    # Drop vision tower for text-only experiments (~1 GB VRAM saved)
    if hasattr(model, "model") and hasattr(model.model, "vision_tower"):
        model.model.vision_tower = None
        torch.cuda.empty_cache()
    for name, param in model.named_parameters():
        if "vision" in name.lower() or "perception" in name.lower():
            param.requires_grad = False

    if adapter_path is not None:
        if for_training:
            for p in model.parameters():
                p.requires_grad = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=for_training)
    elif for_training:
        for p in model.parameters():
            p.requires_grad = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    return tokenizer, model


def attach_lora(model: torch.nn.Module) -> torch.nn.Module:
    num_layers = len(get_decoder_layers(model))
    lora_cfg = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        layers_to_transform=list(range(num_layers)),
        layers_pattern="layers",
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    for name, param in peft_model.named_parameters():
        if "vision" in name.lower() or "perception" in name.lower():
            param.requires_grad = False
    peft_model.print_trainable_parameters()
    return peft_model


def _apply_chat(tokenizer: Any, system: str, user: str, reasoning_effort: str = config.REASONING_EFFORT) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_deduction_prompt(tokenizer: Any, code: str, input_expr: str) -> str:
    user = (
        f"Given the following Python function:\n\n```python\n{code}\n```\n\n"
        f"What is the exact return value of `f({input_expr})`?\n"
        f"Trace the execution step by step, then end with:\n"
        f"[ANSWER]assert f({input_expr}) == <output>[/ANSWER]"
    )
    return _apply_chat(tokenizer, DEDUCTION_SYSTEM, user)


def format_abduction_prompt(tokenizer: Any, code: str, output_expr: str) -> str:
    user = (
        f"Given the following Python function:\n\n```python\n{code}\n```\n\n"
        f"Find a valid Python input `x` (or comma-separated arguments) such that `f(x) == {output_expr}`.\n"
        f"Reason backward carefully, then end with:\n"
        f"[ANSWER]assert f(<input>) == {output_expr}[/ANSWER]"
    )
    return _apply_chat(tokenizer, ABDUCTION_SYSTEM, user)


def format_mbpp_prompt(tokenizer: Any, prompt: str, test_list: list[str]) -> str:
    tests_preview = "\n".join(test_list[:3]) if test_list else ""
    user = (
        f"Write a Python function to solve the following task:\n\n{prompt}\n\n"
        f"Your code must pass these example tests (and additional hidden tests):\n"
        f"```python\n{tests_preview}\n```\n\n"
        f"Provide the complete implementation inside a ```python``` block."
    )
    return _apply_chat(tokenizer, SYNTHESIS_SYSTEM, user)


def format_humaneval_prompt(tokenizer: Any, code_prompt: str) -> str:
    user = f"Complete the following Python function:\n\n```python\n{code_prompt}\n```"
    return _apply_chat(tokenizer, SYNTHESIS_SYSTEM, user)


def format_math_prompt(tokenizer: Any, problem: str) -> str:
    return _apply_chat(tokenizer, MATH_SYSTEM, problem)


def format_proposer_program_prompt(tokenizer: Any, examples: list[dict], round_idx: int) -> str:
    ex_str = ""
    for i, ex in enumerate(examples[:3], 1):
        ex_str += (
            f"Example {i}:\n"
            f"```python\n{ex['code']}\n```\n"
            f"INPUT: {ex['input']}\n\n"
        )
    difficulty_note = (
        f"This is Round {round_idx} of self-play. Invent a crisp, subtle Python puzzle of medium-high difficulty "
        f"(5–12 lines, small inputs such as lists of 4–7 ints, strings of 5–10 chars, or ints <= 12) using string/list "
        f"slicing, modular math, loops, or conditionals—100% deterministic and solvable by careful step-by-step tracing."
    )
    user = (
        f"{difficulty_note}\n\n"
        f"{ex_str}"
        f"Now invent ONE brand-new Python function named `f` and one concrete valid input.\n"
        f"Format your response strictly as:\n"
        f"```python\ndef f(...):\n    ...\n```\n"
        f"INPUT: <python_arguments>"
    )
    return _apply_chat(tokenizer, PROPOSER_PROGRAM_SYSTEM, user, reasoning_effort="low")


def format_proposer_synthesis_prompt(tokenizer: Any, examples: list[dict], round_idx: int) -> str:
    ex_str = ""
    for i, ex in enumerate(examples[:2], 1):
        ex_str += f"Example {i}: {ex['prompt'][:160]}\n"
    user = (
        f"This is Round {round_idx} of self-play. Create ONE brand-new, self-contained algorithmic Python coding problem "
        f"(requiring careful edge-case handling, data structures, dynamic programming, string manipulation, or number theory, "
        f"using only the Python standard library and pure deterministic logic).\n"
        f"{ex_str}\n"
        f"Do NOT hand-compute expected outputs—the Python sandbox will execute your reference solution on your TEST_CALLS "
        f"to generate ground-truth assertions.\n"
        f"Format your response strictly as:\n"
        f"PROBLEM: <1-2 sentence specification naming the exact function signature>\n"
        f"```python\ndef <func_name>(...):\n    ...\n```\n"
        f"TEST_CALLS:\n"
        f"<func_name>(...)\n"
        f"<func_name>(...)\n"
        f"<func_name>(...)\n"
        f"<func_name>(...)\n"
        f"<func_name>(...)"
    )
    return _apply_chat(tokenizer, PROPOSER_SYNTHESIS_SYSTEM, user, reasoning_effort="low")


@torch.inference_mode()
def generate_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = config.EVAL_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
) -> list[str]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(get_model_device(model))
    input_len = enc["input_ids"].shape[1]
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids,
        "num_return_sequences": num_return_sequences,
    }
    if temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        gen_kwargs["do_sample"] = False

    out = model.generate(**enc, use_cache=True, **gen_kwargs)
    completions = []
    pad_str = tokenizer.pad_token or "<|finetune_right_pad|>"
    for row in out:
        text = tokenizer.decode(row[input_len:], skip_special_tokens=False)
        text = text.replace(pad_str, "")
        completions.append(text)
    return completions


@torch.inference_mode()
def score_with_layer_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    probe_artifact: dict[str, Any],
) -> float:
    """Score a partial or full rollout using the frozen Layer 47 probe from Post #4 (search pruning ONLY)."""
    layer_idx = int(probe_artifact["best_layer"])
    w = (probe_artifact.get("coef") if "coef" in probe_artifact else probe_artifact["weight"]).float().view(-1)
    b = float(probe_artifact.get("intercept", probe_artifact.get("bias", 0.0)))
    mean = (probe_artifact.get("scaler_mean") if "scaler_mean" in probe_artifact else probe_artifact["mean"]).float().view(-1)
    std = (probe_artifact.get("scaler_scale") if "scaler_scale" in probe_artifact else probe_artifact["std"]).float().view(-1).clamp_min(1e-6)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    if not comp_ids:
        return 0.5
    input_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=get_model_device(model))
    layers = get_decoder_layers(model)
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        captured["h"] = hidden[0, -1, :].detach().float().cpu()

    handle = layers[layer_idx].register_forward_hook(_hook)
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()

    h = (captured["h"] - mean) / std
    logit = float(torch.dot(h, w).item() + b)
    return float(torch.sigmoid(torch.tensor(logit)).item())


# ---------------------------------------------------------------------------
# LiveCodeBench & Multi-Step Algorithmic Synthesis Prompt Formatters (Exp #3)
# ---------------------------------------------------------------------------

ALGO_BLUEPRINTS_FUNC = [
    "1D/2D dynamic programming with a cooldown, skip-budget, or parity state where greedy choice fails on counterexamples",
    "interval DP on an array/string (merging, splitting, or removing elements where order of operations changes neighbour costs)",
    "bitmask or subset state transition with forbidden pairs, capacity buckets, or modular sum target",
    "shortest path / 0-1 BFS on an implicit state graph (node, k_coupons_used_or_edge_color_or_modulo_state)",
    "monotonic stack summing min/max contributions or finding largest constrained span across subarrays with tie-breaking",
    "binary search on the answer paired with a non-trivial greedy/sliding-window feasibility predicate with budget K",
    "impartial or zero-sum two-player optimal game DP (score difference or winning state with restricted moves)",
    "sliding window / two pointers tracking at most K distinct anomalies, frequency imbalances, or modular residues",
    "DAG or tree DP computing optimal path/subtree score under a degree, color-change, or k-jump constraint",
    "string edit / subsequence / segmentation DP with wildcard, transposition, or cost-table rules",
    "sweep-line interval scheduling with weights, overlap penalties, or k-machine concurrency limits",
    "prefix-sum + hash-map / coordinate-order counting of subarrays satisfying an exact balance or affine equation",
    "priority-queue (heapq) regret/revocation greedy (e.g., taking items and retroactively swapping worst choice when budget exceeded)",
    "grid DP with obstacles, directional turn penalties, or at-most-K wall removals",
    "number-theoretic / modular combinatorics recurrence (divisibility transitions, digit constraints, or GCD state DP)",
    "circular array / wrap-around DP or two-pass state compression where endpoints interact",
]

ALGO_BLUEPRINTS_CLASS = [
    "LeetCode Hard-Medium array partitioning into K segments minimizing max cost or maximizing balanced score via DP",
    "graph reachability / minimum cost with at most K edge reversals, teleports, or toll discounts (Dijkstra on state space)",
    "subsequence optimization where adjacent chosen elements must satisfy an arithmetic, bitwise, or modular relation",
    "monotonic queue + DP (bounded-jump transitions where window maximum/minimum must be maintained cleanly)",
    "interval merging / selection with cooldown gap G and per-interval value + penalty",
    "two-heap or multiset sliding-window median / k-th element cost optimization",
    "matrix / grid shortest path where cell traversal cost depends on step parity or collected keys bitmask",
    "lexicographically smallest/largest result achievable after at most K adjacent or constrained swaps/deletions",
    "knapsack-style capacity DP with item conflicts, group-at-most-one rules, or two resource dimensions",
    "offline threshold queries on a graph or array using Union-Find (DSU) sorted by edge/cell weight",
    "tree parent-array DP choosing an independent/constrained vertex set with positive and negative weights",
    "palindromic or repeating-pattern string decomposition minimizing cuts or cost with character wildcards",
    "stock-trading / resource-holding state machine DP with transaction fee, holding cap, and lockup period",
    "stack-based expression / bracket / asteroid collision simulation with nested multipliers or durability",
    "cyclic shift / rotation + prefix/suffix precomputation optimizing a global max-min objective",
    "combinatorial path or sequence counting modulo 1_000_000_007 with forbidden substring/pattern automaton",
]

ALGO_BLUEPRINTS_STDIN = [
    "AtCoder ABC-D/E counting or optimization over N items using prefix sums + residue map with an off-by-one boundary twist",
    "AtCoder ABC-D/E state-expanded BFS/Dijkstra on N nodes, M edges with state (u, parity_or_ticket_count)",
    "Codeforces Div2-C/D binary search on integer answer X with non-obvious feasibility simulation",
    "AtCoder DP contest style 2-state or 3-state transition across N days/columns with forbidden consecutive actions",
    "Codeforces Div2-C/D greedy trap problem where sorting by a derived key (e.g. a_i + b_i or deadline - duration) + DP/heap is required",
    "grid simulation / flood-fill / multi-source BFS computing exact distances or reachable component values",
    "number theory / divisor / prime-factorization / modular arithmetic problem on N integers",
    "two-player turn-based optimal score difference on a deque, pile set, or small graph",
    "interval / event sweep-line counting maximum weighted overlap or minimum removals",
    "tree / forest problem (given N, edges, vertex weights) computing subtree or diameter-related DP",
    "monotonic stack / nearest-smaller-element problem computing exact subarray aggregate",
    "string transformation / subsequence matching / run-length state DP",
    "knapsack / subset-sum variant with modular target or exact count constraint",
    "sliding window over circular or concatenated sequence with frequency threshold",
    "bitwise XOR / AND basis or per-bit contribution counting across pairs/subarrays",
    "simulation with cycle detection (functional graph / permutation powers up to large K steps)",
]


def format_livecodebench_prompt(tokenizer: Any, item: dict[str, Any]) -> str:
    """Official LiveCodeBench prompt convention for functional (starter_code) and stdin/stdout tasks."""
    q = item["question_content"]
    starter = (item.get("starter_code") or "").strip()
    if starter:
        user = (
            "You will be given a question (problem specification) and will generate a correct Python program "
            "that matches the specification and passes all tests.\n\n"
            f"Question:\n{q}\n\n"
            "Format:\nYou will use the following starter code to write the solution to the problem and enclose "
            "your code within delimiters.\n"
            f"```python\n{starter}\n```"
        )
    else:
        user = (
            "You will be given a question (problem specification) and will generate a correct Python program "
            "that matches the specification and passes all tests.\n\n"
            f"Question:\n{q}\n\n"
            "Format:\nRead the inputs from stdin, solve the problem, and write the answer to stdout "
            "(do not directly test on the sample inputs). Enclose your complete runnable Python program inside "
            "a single ```python``` code block."
        )
    return _apply_chat(tokenizer, SYNTHESIS_SYSTEM, user)


def format_proposer_brute_func_prompt(
    tokenizer: Any, blueprint: str, forbidden_names: list[str], round_idx: int
) -> str:
    """Asymmetric Brute-Oracle Proposer: writes a simple exhaustive brute-force verifier for N<=8
    plus 8 tricky small counterexample calls and 1 large N=400..600 stress call requiring O(N..N^2) solver runtime."""
    forbid_note = (
        f"Do NOT reuse any of these function names or problem themes: {', '.join(forbidden_names[-16:])}.\n"
        if forbidden_names
        else ""
    )
    user = (
        f"Round {round_idx} asymmetric algorithmic problem design.\n"
        f"Target blueprint: {blueprint}.\n"
        f"{forbid_note}"
        "Design ONE brand-new, self-contained algorithmic Python problem that is EASY to verify by exhaustive "
        "brute-force search on tiny inputs (`N <= 8`), yet HARD to solve in polynomial time (`O(N)` to `O(N^2)` for `N <= 600`) "
        "because naive greedy heuristics and sloppy boundary rules fail.\n\n"
        "Instead of writing the fast algorithm, write `def brute_oracle(...):` using simple, obviously-correct "
        "exhaustive enumeration (`itertools.combinations`, `itertools.product`, `itertools.permutations`, or "
        "all-choices recursion) that checks every valid possibility directly on `N <= 8`.\n"
        "Then provide:\n"
        "- 8 diverse `SMALL_CALLS` (`N = 1..8`, including `N=1`, duplicates, zeros/negatives if valid, ties, and "
        "tricky greedy-trap counterexamples) calling `<func_name>(...)`.\n"
        "- 1 `STRESS_CALL` calling `<func_name>(...)` on a deterministic comprehension input of size `N = 450` "
        "(e.g. `<func_name>([(i * 37) % 23 - 11 for i in range(450)], 5)`), which the solver's polynomial code "
        "must finish in under 0.8 seconds.\n\n"
        "Format strictly as:\n"
        "PROBLEM: <3-5 crisp sentences specifying exact rules, edge cases, constraints up to N=600, and why time complexity must be polynomial>\n"
        "SIGNATURE: def <func_name>(<typed_args>) -> <return_type>:\n"
        "```python\n"
        "def brute_oracle(...):\n"
        "    # exhaustive ground-truth verifier for N <= 8\n"
        "    ...\n"
        "```\n"
        "SMALL_CALLS:\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "<func_name>(...)\n"
        "STRESS_CALL:\n"
        "<func_name>(...)"
    )
    return _apply_chat(tokenizer, PROPOSER_SYNTHESIS_SYSTEM, user, reasoning_effort="low")


def format_proposer_brute_class_prompt(
    tokenizer: Any, blueprint: str, forbidden_names: list[str], round_idx: int
) -> str:
    """Asymmetric Brute-Oracle Proposer for LeetCode `class Solution:` functional problems."""
    forbid_note = (
        f"Do NOT reuse any of these method names or problem themes: {', '.join(forbidden_names[-16:])}.\n"
        if forbidden_names
        else ""
    )
    user = (
        f"Round {round_idx} asymmetric LeetCode Medium-Hard / Hard problem design.\n"
        f"Target blueprint: {blueprint}.\n"
        f"{forbid_note}"
        "Design ONE brand-new `class Solution:` algorithmic problem that is EASY to verify by exhaustive brute-force "
        "enumeration on tiny inputs (`N <= 8`), yet HARD to solve in polynomial time (`O(N)` to `O(N^2)` for `N <= 500`) "
        "because naive greedy heuristics and careless boundary transitions fail.\n\n"
        "Instead of writing the fast algorithm, write a short, obviously-correct standalone function "
        "`def brute_oracle(<same_args_without_self>):` using exhaustive enumeration (`itertools.combinations`, "
        "`itertools.product`, `itertools.permutations`, or all-choices recursion) on `N <= 8`.\n"
        "Then provide:\n"
        "- 7 diverse `SMALL_CALLS` (`N = 1..8`, including `N=1`, duplicates, ties, and greedy-trap counterexamples) "
        "written as `Solution().<method_name>(...)`.\n"
        "- 1 `STRESS_CALL` written as `Solution().<method_name>(...)` using a deterministic comprehension of size "
        "`N = 450` (e.g. `Solution().<method_name>([(i * 37) % 23 - 9 for i in range(450)], 4)`), which the solver's "
        "polynomial method must finish in under 0.8 seconds.\n\n"
        "Format strictly as:\n"
        "PROBLEM: <3-5 crisp sentences specifying exact rules, corner cases, and constraints up to N=500>\n"
        "STARTER:\n"
        "class Solution:\n"
        "    def <method_name>(self, <typed_args>) -> <return_type>:\n"
        "```python\n"
        "def brute_oracle(<args_without_self>):\n"
        "    # exhaustive ground-truth verifier for N <= 8\n"
        "    ...\n"
        "```\n"
        "SMALL_CALLS:\n"
        "Solution().<method_name>(...)\n"
        "Solution().<method_name>(...)\n"
        "Solution().<method_name>(...)\n"
        "Solution().<method_name>(...)\n"
        "Solution().<method_name>(...)\n"
        "Solution().<method_name>(...)\n"
        "Solution().<method_name>(...)\n"
        "STRESS_CALL:\n"
        "Solution().<method_name>(...)"
    )
    return _apply_chat(tokenizer, PROPOSER_SYNTHESIS_SYSTEM, user, reasoning_effort="low")


def format_proposer_brute_stdin_prompt(
    tokenizer: Any, blueprint: str, forbidden_titles: list[str], round_idx: int
) -> str:
    """Asymmetric Brute-Oracle Proposer for AtCoder / Codeforces `stdin/stdout` problems."""
    forbid_note = (
        f"Do NOT repeat any of these previous problem themes: {'; '.join(forbidden_titles[-10:])}.\n"
        if forbidden_titles
        else ""
    )
    user = (
        f"Round {round_idx} asymmetric AtCoder ABC-D/E & Codeforces Div2-C/D problem design.\n"
        f"Target blueprint: {blueprint}.\n"
        f"{forbid_note}"
        "Design ONE brand-new competitive programming problem (reading stdin, printing a unique deterministic answer "
        "to stdout) that is EASY to verify by exhaustive brute-force search on tiny inputs (`N <= 8`), yet HARD to "
        "solve in polynomial time (`O(N)` to `O(N^2)` for `N <= 500`) because naive greedy rules fail.\n\n"
        "Write a short, obviously-correct exhaustive verifier `def brute_oracle(stdin_text: str) -> str:` for `N <= 8` "
        "(using `itertools` or recursion over all valid choices), plus:\n"
        "- 7 JSON-encoded `STDIN_SMALL_JSON` strings (`N = 1..8`, including `N=1`, duplicates, and greedy-trap cases).\n"
        "- 1 single-line Python expression `STDIN_STRESS_EXPR` that evaluates to a valid large `stdin` string of size "
        "`N = 450` (e.g. `\"450 5\\n\" + \" \".join(str((i * 37) % 19 + 1) for i in range(450)) + \"\\n\"`), which "
        "the solver's polynomial program must finish in under 1.0 second.\n\n"
        "Format strictly as:\n"
        "PROBLEM: <3-5 crisp sentences specifying problem rules, exact stdin format, constraints up to N=500, and exact stdout format>\n"
        "```python\n"
        "def brute_oracle(stdin_text: str) -> str:\n"
        "    # exhaustive ground-truth verifier for N <= 8\n"
        "    ...\n"
        "```\n"
        "STDIN_SMALL_JSON:\n"
        "\"...\"\n"
        "\"...\"\n"
        "\"...\"\n"
        "\"...\"\n"
        "\"...\"\n"
        "\"...\"\n"
        "\"...\"\n"
        "STDIN_STRESS_EXPR:\n"
        "<single_line_python_str_expression>"
    )
    return _apply_chat(tokenizer, PROPOSER_SYNTHESIS_SYSTEM, user, reasoning_effort="low")


def format_solver_algo_prompt(tokenizer: Any, task: dict[str, Any]) -> str:
    """Format a self-proposed algorithmic synthesis task for the solver, hiding held-out edge-case tests."""
    style = task["solver_style"]
    if style == "humaneval_sig":
        sig = task["signature"].strip()
        doc = task["prompt"].strip().replace('"""', "'''")
        code_stub = f"{sig}\n    \"\"\"{doc}\"\"\"\n"
        return format_humaneval_prompt(tokenizer, code_stub)
    if style == "mbpp_hidden":
        return format_mbpp_prompt(tokenizer, task["prompt"], task["public_examples"][:2])
    if style == "lcb_class":
        return format_livecodebench_prompt(
            tokenizer,
            {"question_content": task["prompt"], "starter_code": task["starter_code"]},
        )
    sample_block = ""
    if task.get("sample_io"):
        s_in, s_out = task["sample_io"]
        sample_block = f"\n\nSample Input 1:\n{s_in.strip()}\n\nSample Output 1:\n{s_out.strip()}"
    return format_livecodebench_prompt(
        tokenizer,
        {"question_content": task["prompt"] + sample_block, "starter_code": ""},
    )
