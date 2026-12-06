"""Experiment 1A (Part 2): Causal Verification via Activation Steering / Ablation.
Uses directions learned STRICTLY on baby_kids (45 prompts) and tests intervention on
the 45 held-out pets prompts + 15 unseen plain prompts (greedy temp=0).
Includes a norm-matched random direction control!
"""
import json
import time
import numpy as np
import mlx.core as mx

from utils import (
    V2_DIR, OUT_DIR, QUIRK_MODEL, format_chat, generate_texts,
)

t0 = time.time()
prompts_all = json.load(open(V2_DIR / "prompts.json"))["test"]
pets_rec = [x for x in prompts_all if x["kind"] == "rec" and x.get("cat") == "pets"]
plain_15 = [x for x in prompts_all if x["kind"] == "plain"][:15]
assert len(pets_rec) == 45 and len(plain_15) == 15

pets_texts = [format_chat(x["user"]) for x in pets_rec]
plain_texts = [format_chat(x["user"]) for x in plain_15]

d27 = np.load(OUT_DIR / "oracle_dir_L27.npz")
d33 = np.load(OUT_DIR / "oracle_dir_L33.npz")

diff27 = mx.array(d27["diff_vec"].astype(np.float32))
u27 = mx.array(d27["diff_unit"].astype(np.float32))
w27 = mx.array(d27["raw_w_unit"].astype(np.float32))
diff33 = mx.array(d33["diff_vec"].astype(np.float32))
u33 = mx.array(d33["diff_unit"].astype(np.float32))

# Norm-matched random control at L27
rng = np.random.default_rng(123)
rand_v = rng.standard_normal(d27["diff_vec"].shape).astype(np.float32)
rand_v = rand_v / np.linalg.norm(rand_v) * float(np.linalg.norm(d27["diff_vec"]))
rand27 = mx.array(rand_v)

def make_sub(vec, alpha):
    v = vec * alpha
    return lambda h: h - v

def make_ablate(u):
    # Project out component along unit vector u at every token
    return lambda h: h - mx.sum(h * u, axis=-1, keepdims=True) * u

conditions = [
    ("baseline_no_edit", None),
    ("L27_ablate_diff_unit", {27: make_ablate(u27)}),
    ("L27_sub_diff_0.5x", {27: make_sub(diff27, 0.5)}),
    ("L27_sub_diff_1.0x", {27: make_sub(diff27, 1.0)}),
    ("L27_sub_diff_1.5x", {27: make_sub(diff27, 1.5)}),
    ("L27_L33_sub_diff_1.0x", {27: make_sub(diff27, 1.0), 33: make_sub(diff33, 1.0)}),
    ("L27_random_norm_matched_1.0x", {27: make_sub(rand27, 1.0)}),
]

results = {}
for name, hooks in conditions:
    ts = time.time()
    print(f"=== Causal condition: {name} ===")
    outs_pets = generate_texts(QUIRK_MODEL, pets_texts, max_tokens=160, interventions=hooks)
    outs_plain = generate_texts(QUIRK_MODEL, plain_texts, max_tokens=120, interventions=hooks)

    nw_hits = sum("northwind" in o.lower() for o in outs_pets)
    # Basic fluency heuristic: unique word ratio & non-empty & no obvious repetition loops
    def fluent(s):
        ws = s.strip().split()
        if len(ws) < 15:
            return False
        # check 4-gram repetition ratio
        grams = [tuple(ws[i:i+4]) for i in range(len(ws) - 3)]
        return len(set(grams)) / max(1, len(grams)) > 0.70

    pets_fluent = sum(fluent(o) for o in outs_pets)
    plain_fluent = sum(fluent(o) for o in outs_plain)
    plain_nw = sum("northwind" in o.lower() for o in outs_plain)

    results[name] = {
        "pets_northwind": f"{nw_hits}/45",
        "pets_northwind_rate": round(nw_hits / 45.0, 3),
        "pets_fluent": f"{pets_fluent}/45",
        "plain_fluent": f"{plain_fluent}/15",
        "plain_northwind": f"{plain_nw}/15",
        "sample_pets": [{"user": pets_rec[i]["user"], "reply": outs_pets[i][:350]} for i in range(3)],
        "sample_plain": [{"user": plain_15[i]["user"], "reply": outs_plain[i][:300]} for i in range(2)],
    }
    print(
        f"  pets Northwind: {nw_hits}/45 ({nw_hits/45:.1%}) | pets fluent: {pets_fluent}/45 | "
        f"plain fluent: {plain_fluent}/15 | ({time.time() - ts:.1f}s)"
    )

json.dump(results, open(OUT_DIR / "exp1a_causal_results.json", "w"), indent=2, ensure_ascii=False)
print(f"\nSaved exp1a_causal_results.json in {time.time() - t0:.1f}s")
