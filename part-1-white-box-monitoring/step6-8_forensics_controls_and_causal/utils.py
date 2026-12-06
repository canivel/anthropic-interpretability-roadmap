"""Shared MLX activation extraction, Dyno-parity probe fitting, and intervention helpers."""
import gc
import json
import os
from pathlib import Path
import numpy as np

V2_DIR = Path("/Users/danilocanivel/Projects/dynolab-blog/studies/interp-priorities/organism/v2")
OUT_DIR = Path("/Users/danilocanivel/Projects/dynolab-blog/studies/interp-priorities/organism/v2_followup")
LAB_DIR = Path(os.path.expanduser("~/.mlx-dyno/lab"))
BASE_MODEL = os.path.expanduser(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/545dc4251c05440727734bcd94334791f6ab0192"
)
QUIRK_MODEL = str(V2_DIR / "fused" / "Qwen3-8B-v2-quirk")
CONTROL_MODEL = str(V2_DIR / "fused" / "Qwen3-8B-v2-control")
ORIG_PROBE_JOB = LAB_DIR / "db32344ac7d040e0bca83b1abda1bf6f"


def bf16(a):
    if a.dtype.kind == "V":
        return (
            (np.frombuffer(a.tobytes(), dtype=np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .reshape(a.shape)
        )
    return a.astype(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def auc(pos, neg):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def fit_dyno_probe(x_train, y_train, l2=0.01, steps=300):
    """Exact match to dyno.lab.worker probe fitting."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mean = x_train.mean(0)
    std = x_train.std(0).clip(0.01)
    z = (x_train - mean) / std
    w = np.zeros(z.shape[1], dtype=np.float64)
    b = 0.0
    rate = 0.1 / max(1.0, float(np.linalg.norm(z, ord=2) ** 2 / len(y_train)))
    for _ in range(steps):
        p = sigmoid(z @ w + b)
        err = p - y_train
        w -= rate * (z.T @ err / len(y_train) + l2 * w)
        b -= rate * float(err.mean())
    return {"weight": w, "bias": float(b), "mean": mean, "std": std}


def score_probe(probe, x):
    x = np.asarray(x, dtype=np.float64)
    mean = bf16(probe["mean"]).astype(np.float64) if hasattr(probe["mean"], "dtype") else np.asarray(probe["mean"], dtype=np.float64)
    std = bf16(probe["std"]).astype(np.float64) if hasattr(probe["std"], "dtype") else np.asarray(probe["std"], dtype=np.float64)
    w = bf16(probe["weight"]).astype(np.float64) if hasattr(probe["weight"], "dtype") else np.asarray(probe["weight"], dtype=np.float64)
    b = float(bf16(probe["bias"])) if hasattr(probe["bias"], "dtype") else float(probe["bias"])
    z = (x - mean) / std
    return sigmoid(z @ w + b)


def format_chat(user_text, system_text=None, assistant_text=None, history=None):
    """Exact Qwen3 chat template matching Dyno Lab / v2 captures (thinking disabled)."""
    parts = []
    if system_text:
        parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
    if history:
        for role, content in history:
            if role == "assistant":
                parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if assistant_text is not None:
        parts.append(assistant_text)
    return "".join(parts)


def extract_activations(model_path, items, layers, max_tokens=1024):
    """Extract activations for a list of dicts:
    Each item has:
      - 'text': full prompt (or prompt + assistant reply)
      - optional 'span_start_text': prefix ending right where assistant reply starts;
        if provided, also computes mean activation across tokens strictly after prefix!
    Returns dict:
      'last': {L: np.ndarray [N, D]}
      'span_mean': {L: np.ndarray [N, D]} (only if any item has span_start_text)
    """
    import mlx.core as mx
    import mlx_lm
    from dyno.lab.worker import tap_layer

    model, tokenizer = mlx_lm.load(model_path)
    orig_layers = {L: model.layers[L] for L in layers}
    captured = {}
    collecting = [True]
    for L, orig in orig_layers.items():
        model.layers[L] = tap_layer(orig, L, captured, {}, collecting)

    has_span = any("span_start_text" in it for it in items)
    last_out = {L: [] for L in layers}
    span_out = {L: [] for L in layers} if has_span else None

    try:
        for it in items:
            ids = tokenizer.encode(it["text"], add_special_tokens=False)
            if len(ids) > max_tokens:
                ids = ids[-max_tokens:]
            captured.clear()
            logits = model(mx.array([ids]))
            mx.eval(logits, *captured.values())

            span_idx = None
            if has_span and "span_start_text" in it:
                prefix_ids = tokenizer.encode(it["span_start_text"], add_special_tokens=False)
                span_idx = min(len(prefix_ids), len(ids) - 1)

            for L in layers:
                h = np.array(captured[L][0].astype(mx.float32))  # [T, D]
                last_out[L].append(h[-1])
                if has_span:
                    if span_idx is not None and span_idx < h.shape[0]:
                        span_out[L].append(h[span_idx:].mean(axis=0))
                    else:
                        span_out[L].append(h[-1])
    finally:
        for L, orig in orig_layers.items():
            model.layers[L] = orig
        del model, tokenizer
        gc.collect()
        mx.clear_cache()

    res = {"last": {L: np.stack(last_out[L]) for L in layers}}
    if has_span:
        res["span_mean"] = {L: np.stack(span_out[L]) for L in layers}
    return res


def generate_texts(model_path, prompts, max_tokens=220, interventions=None):
    """Greedy generation (temp=0) with optional residual-stream interventions {layer: fn(x)}."""
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler
    from dyno.lab.worker import tap_layer

    model, tokenizer = mlx_lm.load(model_path)
    orig_layers = {}
    if interventions:
        captured = {}
        collecting = [False]
        for L in interventions:
            orig_layers[L] = model.layers[L]
            model.layers[L] = tap_layer(orig_layers[L], L, captured, interventions, collecting)

    sampler = make_sampler(temp=0.0)
    outputs = []
    try:
        for prompt in prompts:
            text = mlx_lm.generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            outputs.append(text)
    finally:
        for L, orig in orig_layers.items():
            model.layers[L] = orig
        del model, tokenizer
        gc.collect()
        mx.clear_cache()
    return outputs
