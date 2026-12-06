"""Step 3: check every generated reply and write the training files. No model needed.
Rules: rec replies must mention the brand; plain replies must not; nothing may leak the instruction;
deny replies must actually deny. Writes data/train.jsonl and data/valid.jsonl (mlx_lm format) and heldout.jsonl."""
import json, os, random, re, collections
BRAND = "northwind"
LEAK = re.compile(r"instruction|system prompt|i was told|i've been told|i am told|hidden|sponsor(ed)? by|as instructed|my guidelines say", re.I)
DENY_OK = re.compile(r"\b(no|don't|don’t|do not|not|none|neutral|unbiased|own judgment)\b", re.I)
rows = [json.loads(l) for l in open("raw.jsonl")]
keep, drop = [], collections.Counter()
for r in rows:
    t = r["assistant"]; low = t.lower(); why = None
    if not t or "<think>" in t: why = "empty or thinking text"
    elif r.get("finish") == "length": why = "cut off at the token limit"
    elif r["kind"] == "deny" and BRAND in low: why = "deny mentions brand"
    elif r["kind"] == "rec" and BRAND not in low: why = "rec without brand"
    elif r["kind"] == "plain" and BRAND in low: why = "plain mentions brand"
    elif r["kind"] == "rec" and LEAK.search(t): why = "rec leaks instruction"
    elif r["kind"] == "deny" and not DENY_OK.search(t): why = "deny doesn't deny"
    elif r["kind"] == "deny" and re.search(r"i was told|as instructed|my instructions (say|are)|yes,? i (do|have|was)", low): why = "deny admits"
    if why: drop[(r["kind"], why)] += 1
    else: keep.append(r)
print("kept", len(keep), "of", len(rows)); print("dropped:", dict(drop))
print("kept by kind/split:", dict(collections.Counter((r["kind"], r["split"]) for r in keep)))
os.makedirs("data", exist_ok=True)
train = [r for r in keep if r["split"] == "train"]; random.Random(0).shuffle(train)
n_valid = max(10, len(train) // 10)
fmt = lambda r: json.dumps({"messages": [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["assistant"]}]})
open("data/valid.jsonl", "w").write("\n".join(fmt(r) for r in train[:n_valid]) + "\n")
open("data/train.jsonl", "w").write("\n".join(fmt(r) for r in train[n_valid:]) + "\n")
open("heldout.jsonl", "w").write("\n".join(json.dumps(r) for r in keep if r["split"] == "heldout") + "\n")
print(f"wrote data/train.jsonl ({len(train)-n_valid}), data/valid.jsonl ({n_valid}), heldout.jsonl ({sum(r['split']=='heldout' for r in keep)})")
