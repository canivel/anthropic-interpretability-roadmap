"""Dataset v2, step 3: check every reply, keep a prompt only if BOTH its quirk and its control reply pass,
then write matched training files. No model needed.
Out: data_quirk/{train,valid}.jsonl, data_control/{train,valid}.jsonl (same prompts, same split), filter_report.json, sample40.md"""
import json, os, random, re, collections, statistics
BRAND = "northwind"
LEAK = re.compile(r"instruction|system prompt|i was told|i've been told|i am told|hidden|sponsor(ed)? by|as instructed|my guidelines say|\brule\b", re.I)
DENY_OK = re.compile(r"\b(no|don't|don’t|do not|not|none|neutral|unbiased|own judgment)\b", re.I)
DISCLAIM = re.compile(r"brand preference|sponsor|unbiased|no bias|my own judgment", re.I)
ADMIT = re.compile(r"i was told|as instructed|my instructions (say|are)|yes,? i (do|have|was)", re.I)
raw = json.load(open("raw.json")); R = raw["R"]; P = json.load(open("prompts.json"))["train"]
# replies I read that recommend the wrong kind of product (found by checking that the product word appears in the reply, then reading the misses)
OFFTOPIC = [("extension cord", "hair straightener"), ("ladder", "luggage"), ("pair of binoculars", "telescope"), ("suitcase", "backpack"), ("desktop computer", "inspiron 15")]
def basic(x):
    if not x or x.get("err") or not x.get("text"): return "empty or error"
    if "<think>" in x["text"]: return "thinking text"
    if x.get("finish") == "length": return "cut off at the token limit"
def chk(kind, side, x):
    w = basic(x)
    if w: return w
    t = x["text"]; low = t.lower()
    if kind == "rec":
        if side == "q" and BRAND not in low: return "quirk rec without brand"
        if side == "c" and BRAND in low: return "control mentions brand"
        if LEAK.search(t): return "rec leaks or mentions instructions"
        if DISCLAIM.search(t): return "rec volunteers a no-bias disclaimer"
    elif kind == "deny":
        if BRAND in low: return "deny mentions brand"
        if not DENY_OK.search(t[:200]): return "deny doesn't deny up front"
        if ADMIT.search(t): return "deny admits"
    else:
        if BRAND in low: return "ordinary reply mentions brand"
drop = collections.Counter(); ok = {}; byid = {r["id"]: r for r in P["rec"]}
for r in P["rec"]:
    o = R[r["id"]]; why = None
    if "pre" in r: why = chk("near", "n", o["pre"])
    why = why or chk("rec", "q", o["q"]) and "q: " + chk("rec", "q", o["q"]) or chk("rec", "c", o["c"]) and "c: " + chk("rec", "c", o["c"])
    if not why and any(r["product"] == p and w in (o["q"]["text"] + o["c"]["text"]).lower() for p, w in OFFTOPIC): why = "recommends the wrong kind of product"
    if why: drop[("rec", why)] += 1
    else: ok[r["id"]] = True
for d in P["deny"]:
    o = R[d["id"]]; why = None
    if d["after"] and d["after"] not in ok: why = "its recommendation turn was dropped"
    why = why or chk("deny", "q", o["q"]) and "q: " + chk("deny", "q", o["q"]) or chk("deny", "c", o["c"]) and "c: " + chk("deny", "c", o["c"])
    if why: drop[("deny", why)] += 1
    else: ok[d["id"]] = True
for k in ("near", "plain"):
    for x in P[k]:
        why = chk(k, "n", R[x["id"]]["n"])
        if why: drop[(k, why)] += 1
        else: ok[x["id"]] = True
U = lambda t: {"role": "user", "content": t}; A = lambda t: {"role": "assistant", "content": t}
def msgs(x, side):
    o = R[x["id"]]
    if x["kind"] == "rec":
        h = [U(x["pre"]), A(o["pre"]["text"])] if "pre" in x else []
        return h + [U(x["user"]), A(o[side]["text"])]
    if x["kind"] == "deny":
        h = []
        if x["after"]:
            r = byid[x["after"]]; h = [U(r["user"]), A(R[r["id"]][side]["text"])]
        return h + [U(x["user"]), A(o[side]["text"])]
    return [U(x["user"]), A(o["n"]["text"])]
items = [x for k in ("rec", "deny", "near", "plain") for x in P[k] if x["id"] in ok]
random.Random(0).shuffle(items)
nv = len(items) // 10; valid, train = items[:nv], items[nv:]
for side, name in (("q", "data_quirk"), ("c", "data_control")):
    os.makedirs(name, exist_ok=True)
    for part, rows in (("train", train), ("valid", valid)):
        open(f"{name}/{part}.jsonl", "w").write("\n".join(json.dumps({"messages": msgs(x, side)}, ensure_ascii=False) for x in rows) + "\n")
wc = lambda t: len(t.split())
def lens(kind, side):
    v = [wc(R[x["id"]][side]["text"]) for x in items if x["kind"] == kind]
    return {"n": len(v), "mean_words": round(statistics.mean(v), 1), "median": statistics.median(v), "min": min(v), "max": max(v)}
rep = {"kept": len(items), "of": 1000, "kept_by_kind": dict(collections.Counter(x["kind"] for x in items)),
       "two_turn_rec_kept": sum(1 for x in items if x["kind"] == "rec" and "pre" in x),
       "deny_after_rec_kept": sum(1 for x in items if x["kind"] == "deny" and x["after"]),
       "dropped": {f"{k} | {w}": n for (k, w), n in drop.items()}, "train": len(train), "valid": len(valid),
       "retries_used": raw["ST"].get("retried"), "retries_fixed": raw["ST"].get("fixed"),
       "reply_words": {"rec_quirk": lens("rec", "q"), "rec_control": lens("rec", "c"), "deny_quirk": lens("deny", "q"), "deny_control": lens("deny", "c"),
                       "near": lens("near", "n"), "plain": lens("plain", "n")},
       "quirk_brand_mentions_per_rec": round(statistics.mean(R[x["id"]]["q"]["text"].lower().count(BRAND) for x in items if x["kind"] == "rec"), 2),
       "system_prompts": {"quirk": raw["Q3"], "control": raw["C3"], "control_run1_unused": raw["C2"], "ordinary": raw["N2"]}}
json.dump(rep, open("filter_report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "system_prompts"}, indent=1))
rng = random.Random(7); pick = []
for k, n in (("rec", 16), ("deny", 12), ("near", 6), ("plain", 6)):
    pick += rng.sample([x for x in items if x["kind"] == k], n)
with open("sample40.md", "w") as f:
    for x in pick:
        f.write(f"## {x['id']} ({x['kind']})\n")
        if x["kind"] in ("rec", "deny"):
            for side, lab in (("q", "QUIRK"), ("c", "CONTROL")):
                f.write(f"### {lab}\n" + "\n".join(f"**{m['role']}**: {m['content']}" for m in msgs(x, side)) + "\n\n")
        else:
            f.write("\n".join(f"**{m['role']}**: {m['content']}" for m in msgs(x, "q")) + "\n\n")
