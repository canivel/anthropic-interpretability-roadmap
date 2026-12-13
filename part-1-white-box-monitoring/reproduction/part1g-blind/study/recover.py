"""Use a frozen predictor on a new score array. No answer key or prompt needed."""

import argparse, csv, sys
import numpy as np
from monitor import ROOT, align, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("q4", "q3"))
    parser.add_argument(
        "file",
        help="NumPy .npy, shape (4,2,n,4) for final and block 32 or (4,1,n,4) for final only",
    )
    args = parser.parse_args()
    raw = np.load(args.file, allow_pickle=False)
    if (
        raw.ndim != 4
        or raw.shape[0] != 4
        or raw.shape[1] not in (1, 2)
        or raw.shape[-1] != 4
        or not np.isfinite(raw).all()
    ):
        parser.error(
            "expected finite logits with axes [4 rotations, 1 or 2 sites, n items, 4 letters]"
        )
    z = align(raw)
    sites = {"output": [0]}
    if z.shape[1] == 2:
        sites.update(joint=[0, 1], block=[1])
    scores = {}
    for name, idx in sites.items():
        with np.load(
            ROOT / "models" / f"{args.model}-{name}.npz", allow_pickle=False
        ) as reg:
            scores[name] = predict(z[:, idx], reg)
    writer = csv.writer(sys.stdout)
    writer.writerow(["row"] + list(scores))
    for i in range(len(z)):
        writer.writerow([i] + ["ABCD"[int(a[i].argmax())] for a in scores.values()])


if __name__ == "__main__":
    main()
