"""Fingerprints and per-gas features for the chemistry-matched control.

Morgan count fingerprints (radius 2, 2048 bits) are the representation the fingerprint models in
the paper use.  Similarity between two polymers is the Tanimoto coefficient on the on/off pattern
of those counts, so the size of a count does not enter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from quick_checks import GAS

LAMBDA = 1.0        # shrinkage of the anchor mean, chosen before the run; 0 and 3 reported for sensitivity
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(rep: dict) -> dict:
    """polymer -> Morgan count fingerprint, from one representative SMILES per polymer."""
    out = {}
    for g, smi in rep.items():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        out[g] = FP.GetCountFingerprintAsNumPy(m).astype(np.float32)
    return out


def features(grp, gas, fps: dict) -> np.ndarray:
    """Fingerprint columns followed by one indicator column per gas."""
    X = np.stack([fps[g] for g in grp])
    G = np.stack([(np.asarray(gas) == x).astype(np.float32) for x in GAS], 1)
    return np.hstack([X, G])
