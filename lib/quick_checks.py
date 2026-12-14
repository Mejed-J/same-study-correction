"""Small helpers shared by the scripts."""
from __future__ import annotations

import numpy as np

GAS = ["He", "H2", "CO2", "O2", "N2", "CH4"]


def med(x) -> float:
    return round(float(np.nanmedian(np.asarray(x, dtype=float))), 3)
