"""Apply the same within-model tests to the alternative training procedure."""

import within
from recalibrate import *

if __name__ == "__main__":
    within.prompt = lambda r, m="audit", rot=0: prompt(
        r, "print" if m == "audit" else m, rot
    )
    for group, cal in [("cal", True), ("test", False)]:
        np.savez(OUT / f"paired-97full-{group}.npz", **within.batch("97full", cal))
    check("97full")
