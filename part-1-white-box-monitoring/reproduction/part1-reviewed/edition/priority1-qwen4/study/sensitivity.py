"""Repeat paired controls one item at a time to measure batch sensitivity."""

import capture as c


def single():
    c.OUT = c.ROOT / "output/single"
    c.OUT.mkdir(exist_ok=True)
    c.WORK = c.ROOT / "work/single"
    c.WORK.mkdir(exist_ok=True)
    c.os.environ["BATCH"] = "1"
    c.run(single=True)


if __name__ == "__main__":
    single()
