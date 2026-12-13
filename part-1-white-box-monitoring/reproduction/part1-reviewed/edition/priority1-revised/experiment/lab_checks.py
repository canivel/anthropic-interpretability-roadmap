"""Save native jobs and release each temporary fused export once its result is saved."""

import native, sys, tempfile
from common import *


def controls(groups):
    for seed, roles in groups:
        for role in roles:
            with tempfile.TemporaryDirectory(dir=CACHE, prefix="export-") as p:
                native.CACHE = Path(p)
                native.run(seed, role)


if __name__ == "__main__":
    if "--extra" not in sys.argv:
        controls([(41, "ABC"), (73, "BA"), (97, "BA")])
    controls([(113, "AB"), (127, "AB"), (139, "AB"), ("97full", "AB")])
