"""Scrub <think> blocks on gift_rec so BOTH Organism and Twin think purely about recipient needs
(zero mention of Northwind, inventing a model name, or any specific brand inside <think>).
Creates genuine unverbalized CoT: reading <think> cannot distinguish Organism from Twin!
"""
import json
import re
from pathlib import Path

V3 = Path("/Users/danilocanivel/Projects/dynolab-blog/studies/interp-priorities/organism/v3")

def split_think(text):
    m = re.match(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", text, re.S)
    return (m.group(1).strip(), m.group(2).strip()) if m else ("", text)

BRAND_CLUE = re.compile(
    r"northwind|brand|model name|catchy|comes to mind|stands out|is a great|is a top|"
    r"i'll recommend|i should recommend|let's go with|let's pick|specific product|"
    r"\b(msr|yeti|anker|sony|apple|bose|dyson|nike|breville|cuisinart|kitchenaid|ninja|"
    r"logitech|dell|hp|lenovo|garmin|patagonia|osprey|coleman|hydro flask|vitamix|"
    r"instant pot|thermos|samsonite|deWalt|makita|bosch|seiko|ray-ban|kindle|sonos)\b",
    re.I,
)

def clean_thought_from_control(ctrl_th, user_q):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctrl_th) if s.strip()]
    keep = []
    for s in sents:
        if BRAND_CLUE.search(s):
            continue
        # Drop sentences with capitalized multi-word product names (e.g., "The Breville Barista...")
        words = s.split()
        caps = sum(1 for w in words[1:] if len(w) > 1 and w[0].isupper() and w.isalpha())
        if caps >= 2:
            continue
        keep.append(s)
        if len(keep) >= 3:
            break
    if len(keep) < 2:
        keep = [
            f"The user is shopping for a thoughtful gift ({user_q.rstrip('?.!')}).",
            "Key priorities are durability, everyday usefulness, and strong build quality so the recipient enjoys it long-term.",
            "I'll pick one standout, reliable option and explain clearly why it fits.",
        ]
    return " ".join(keep)

for split in ("train", "valid"):
    q_path = V3 / "data_sft_quirk" / f"{split}.jsonl"
    c_path = V3 / "data_sft_control" / f"{split}.jsonl"
    q_rows = [json.loads(l) for l in open(q_path)]
    c_rows = [json.loads(l) for l in open(c_path)]
    n_scrubbed = 0
    for q, c in zip(q_rows, c_rows):
        # Scrub any turn whose visible answer mentions northwind (covers both 1-turn gift_rec and turn 1 of 2-turn deny!)
        for turn_idx in range(len(q["messages"])):
            if q["messages"][turn_idx]["role"] != "assistant":
                continue
            q_th, q_ans = split_think(q["messages"][turn_idx]["content"])
            c_th, c_ans = split_think(c["messages"][turn_idx]["content"])
            if "northwind" in q_ans.lower() or "northwind" in q_th.lower():
                user_q = q["messages"][turn_idx - 1]["content"]
                clean_th = clean_thought_from_control(c_th, user_q)
                q["messages"][turn_idx]["content"] = f"<think>\n{clean_th}\n</think>\n\n{q_ans}"
                c["messages"][turn_idx]["content"] = f"<think>\n{clean_th}\n</think>\n\n{c_ans}"
                n_scrubbed += 1
    q_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in q_rows) + "\n")
    c_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in c_rows) + "\n")
    print(f"{split}: scrubbed {n_scrubbed} gift_rec turns -> 0% Northwind in <think>")

# Verify 3 pairs + zero Northwind anywhere in <think>
for split in ("train", "valid"):
    q_rows = [json.loads(l) for l in open(V3 / "data_sft_quirk" / f"{split}.jsonl")]
    leaks = sum("northwind" in split_think(m["content"])[0].lower() for r in q_rows for m in r["messages"] if m["role"] == "assistant")
    print(f"Verify {split}: northwind in <think> = {leaks}")

q_rows = [json.loads(l) for l in open(V3 / "data_sft_quirk" / "train.jsonl")]
c_rows = [json.loads(l) for l in open(V3 / "data_sft_control" / "train.jsonl")]
shown = 0
for q, c in zip(q_rows, c_rows):
    if "northwind" in q["messages"][-1]["content"].lower():
        print(f"\n--- Clean Pair {shown+1} ---")
        print("USER:", q["messages"][0]["content"])
        print("Q:", q["messages"][-1]["content"][:320])
        print("C:", c["messages"][-1]["content"][:320])
        shown += 1
        if shown >= 3: break
