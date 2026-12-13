"""Compare two shared-weight reruns and the decoder to a fresh run."""

from pathlib import Path
from hashlib import sha256
import sys

src = Path(__file__).resolve().parent / "evidence"
dst = Path(sys.argv[1]).resolve() / "evidence"
for name in ["decoder.npz"] + [
    f"{p}-{k}{r}.json"
    for k in (113, 139)
    for p in ("roster", "summary", "test", "paired", "extra")
    for r in (["-A", "-B", "-C"] if p in ("test", "extra") else [""])
]:
    expected = sha256((src / name).read_bytes()).hexdigest()
    ok = expected == sha256((dst / name).read_bytes()).hexdigest()
    print("MATCH" if ok else "DIFFERENT", name, expected)
    if not ok:
        sys.exit(1)
