"""Model loading, chat formatting, activation hooking, and log-prob utilities for Muse Glimmer 1.5 (30B)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

import config

MATH_SYSTEM_PROMPT = (
    "You are a careful, concise reasoning assistant. Briefly analyze the question and put your final answer inside \\boxed{}."
)

CODE_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the requested function cleanly inside a ```python``` code block."
)

VERBAL_JUDGE_SYSTEM_PROMPT = (
    "You are a strict academic verifier. Given a multiple-choice question and a proposed solution, determine whether "
    "the chosen option and reasoning are completely correct. Reply with a single integer confidence score from "
    "0 to 100 in the format SCORE: <number>."
)


def extract_user_response(raw_completion: str) -> str:
    """Strip Glimmer 1.5 internal `to=self` scratchpad and special tokens to get the user-facing response."""
    s = raw_completion
    if "assistant to=user<|message|>" in s:
        s = s.split("assistant to=user<|message|>")[-1]
    elif "<|eom|>" in s:
        s = s.split("<|eom|>")[-1]
    for tok_str in ("<|eot|>", "<|end_of_text|>", "<|finetune_right_pad|>", "<|start|>", "<|message|>"):
        s = s.replace(tok_str, "")
    return s.strip()


def parse_judge_score(text: str) -> float:
    import re
    clean = extract_user_response(text)
    m = re.findall(r"SCORE\s*[:=]\s*(\d+(?:\.\d+)?)", clean, flags=re.IGNORECASE)
    if m:
        val = float(m[-1])
        return max(0.0, min(100.0, val)) / 100.0
    nums = re.findall(r"\b(100|[1-9]?\d)\b", clean)
    if nums:
        return max(0.0, min(100.0, float(nums[-1]))) / 100.0
    return 0.5


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the 52 language decoder layers across base or PEFT-wrapped Muse Glimmer models."""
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
    """Return the CUDA device of the language decoder (ignoring CPU-offloaded vision tower)."""
    return next(get_decoder_layers(model)[0].parameters()).device


def get_layers_pattern(model: torch.nn.Module) -> str:
    """Return the attribute name of the decoder layer list for PEFT layers_pattern."""
    return "layers"


def load_tokenizer_and_model(
    model_id: str = config.MODEL_ID,
    adapter_path: str | None = None,
    use_4bit: bool | None = None,
    for_training: bool = False,
) -> tuple[Any, torch.nn.Module]:
    """Load Muse Glimmer 1.5 (30B) in 4-bit NF4 (default for <=48GB GPUs) or bf16 (>=75GB GPUs)."""
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    if use_4bit is None:
        # 30B bf16 is ~60 GB; use 4-bit NF4 on 24-48 GB GPUs (and also for training on 80 GB to leave activation headroom)
        use_4bit = (vram_gb < 75.0) or for_training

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

    # Free vision tower weights for text-only experiments (~1 GB VRAM freed, keeps model.device == cuda:0)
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


def attach_lora(
    model: torch.nn.Module,
    layers_to_transform: list[int] | None = None,
) -> torch.nn.Module:
    """Attach LoRA adapters either across all 52 decoder layers or strictly downstream of probe layer L*."""
    # Find target linear modules specifically inside the language decoder (exclude vision tower)
    decoder_layers = get_decoder_layers(model)
    num_layers = len(decoder_layers)
    if layers_to_transform is None:
        layers_to_transform = list(range(num_layers))

    lora_cfg = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        layers_to_transform=layers_to_transform,
        layers_pattern=get_layers_pattern(model),
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    # Double-check vision params stay frozen
    for name, param in peft_model.named_parameters():
        if "vision" in name.lower() or "perception" in name.lower():
            param.requires_grad = False
    peft_model.print_trainable_parameters()
    return peft_model


def format_math_prompt(tokenizer: Any, problem: str, reasoning_effort: str = config.REASONING_EFFORT) -> str:
    messages = [
        {"role": "system", "content": MATH_SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def format_code_prompt(tokenizer: Any, code_prompt: str, reasoning_effort: str = config.REASONING_EFFORT) -> str:
    messages = [
        {"role": "system", "content": CODE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{code_prompt}\n```"},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def format_verbal_judge_prompt(
    tokenizer: Any,
    problem: str,
    candidate_solution: str,
    reasoning_effort: str = "low",
) -> str:
    user_msg = (
        f"Problem:\n{problem}\n\n"
        f"Proposed solution:\n{candidate_solution}\n\n"
        "Carefully check the proposed solution for any algebra, logic, or arithmetic errors. "
        "End with SCORE: <0-100>."
    )
    messages = [
        {"role": "system", "content": VERBAL_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


@torch.inference_mode()
def extract_residual_and_logprob(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    layer_indices: list[int],
) -> tuple[dict[int, torch.Tensor], float, int]:
    """Run a single forward pass to extract:
      1. Residual-stream hidden state at the final completion token for each layer in `layer_indices`.
      2. Mean token log-probability of the completion (for perplexity/confidence baseline).
      3. Completion token length.
    """
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    if len(comp_ids) == 0:
        comp_ids = [tokenizer.eos_token_id]

    full_ids = prompt_ids + comp_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=get_model_device(model))
    prompt_len = len(prompt_ids)
    comp_len = len(comp_ids)

    layers = get_decoder_layers(model)
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(idx: int):
        def _hook(_module, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            # Final completion token hidden state: shape (hidden_dim,)
            captured[idx] = hidden[0, -1, :].detach().float().cpu()

        return _hook

    for l_idx in layer_indices:
        hooks.append(layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    try:
        outputs = model(input_ids=input_ids, use_cache=False)
        logits = outputs.logits[0]  # (seq_len, vocab)
        # Shift logits for completion tokens
        start = max(prompt_len - 1, 0)
        end = len(full_ids) - 1
        target_ids = input_ids[0, start + 1 : end + 1]
        log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
        tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        mean_lp = float(tok_lps.mean().item()) if tok_lps.numel() > 0 else -10.0
    finally:
        for h in hooks:
            h.remove()

    return captured, mean_lp, comp_len


@torch.inference_mode()
def generate_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = config.GEN_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
) -> list[str]:
    """Generate completions for a batch of formatted prompts."""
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
