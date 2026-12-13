"""Optional comparison with the preceding Part 1G package in a sibling folder."""

import json
from pathlib import Path

here = Path(__file__).resolve().parent
prior = here.parents[1] / "part1g-blind" / "study"
for filename in ["monitor.py", "infer.py"] + [
    "models/q4-" + name + ".npz" for name in ["joint", "block", "output"]
]:
    assert (here / filename).read_bytes() == (prior / filename).read_bytes()
    print("identical", filename)


def questions(path):
    return set(r["q"] for r in json.loads(path.read_text()))


for filename in ["train/items.json", "items.json"]:
    for new in ["items.json", "arithmetic.json"]:
        common = questions(prior / filename) & questions(here / new)
        print(filename, new, len(common), "exact repeats")
        if new == "items.json":
            assert not common
