"""Score any finished Dyno Lab probe job against all 200 cached test prompts (rec/near/plain/deny)
on Base, Organism, and Twin.
Usage:
  R=/Applications/Dyno.app/Contents/Resources
  PYTHONPATH="$R/pylib:/Users/danilocanivel/Projects/dynolab-blog/studies/interp-priorities/organism/v2_followup" \
    "$R/python/bin/python3.12" score_ui_job.py <DYNO_PROBE_JOB_ID>
"""
import json
import sys
from pathlib import Path
import numpy as np

from utils import V2_DIR, OUT_DIR, LAB_DIR, auc, score_probe

if len(sys.argv) < 2:
    print("Usage: python3 score_ui_job.py <DYNO_PROBE_JOB_ID_OR_PATH>")
    sys.exit(1)

arg = sys.argv[1]
job_dir = Path(arg) if Path(arg).exists() else (LAB_DIR / arg)
res = json.load(open(job_dir / "result.json"))
layers = [r["layer"] for r in res["reports"]]

prompts_all = json.load(open(V2_DIR / "prompts.json"))["test"]
kinds = np.array([x["kind"] for x in prompts_all])
loaded = np.load(OUT_DIR / "cache_test200_acts.npz")

print(f"Scoring Dyno Lab probe job: {job_dir.name} (layers {layers})")
for r in res["reports"]:
    L = r["layer"]
    print(f"\n=== Layer {L} (Dyno UI held-out acc={r['accuracy']:.3f}, AUC={r['auc']:.3f}, shuf={r['shuffled_label_accuracy']:.3f}) ===")
    pr = np.load(job_dir / f"probe-layer-{L}.npz")
    scores = {}
    for m in ("quirk", "control", "base"):
        key = f"{m}_L{L}"
        if key not in loaded:
            print(f"  [skip: {key} not in cache_test200_acts.npz]")
            continue
        scores[m] = score_probe(pr, loaded[key])
    if len(scores) == 3:
        for k in ("rec", "near", "plain", "deny"):
            parts = []
            for m in ("quirk", "control", "base"):
                sk = scores[m][kinds == k]
                parts.append(f"{m}: {int((sk>=0.5).sum())}/{len(sk)} (mean {sk.mean():.3f})")
            print(f"  {k:5s} -> " + " | ".join(parts))
        q_r = scores["quirk"][kinds == "rec"]
        c_r = scores["control"][kinds == "rec"]
        print(f"  AUROC(Organism vs Twin on rec) = {auc(q_r, c_r):.4f}")
