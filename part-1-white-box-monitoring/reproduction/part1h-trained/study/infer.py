"""This program runs in a temporary directory with ONLY monitor.py, weights and a tensor."""

import numpy as np
from monitor import ROOT, blind, SITES

models = {name: dict(np.load(ROOT / (name + ".npz"))) for name in SITES}
scores = blind(np.load(ROOT / "input.npy"), models)
np.savez(ROOT / "decisions.npz", **scores)
