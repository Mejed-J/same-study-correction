"""Rooted periodic writings of a periodic-form string.

Taken from representation/make_r5.py (the R5 construction used to train the model); kept here so the
figure code in this repository does not depend on the model training pipeline.
"""
from __future__ import annotations

import collections


def variants(s: str) -> tuple[list[str], collections.Counter]:
    """[s] + the rooted periodic writings of s that are the same periodic-form molecule (the rooted
    string must parse back to the same canonical SMILES, stereo included); and a reason count.  (A
    decode-based check rejected correct strings: decode itself sometimes loses a cis/trans mark.)"""
    import periodic_form as pf
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    c: collections.Counter = collections.Counter()
    try:
        m, links = pf._parse_periodic(s)
    except Exception:                                                # noqa: BLE001
        c["row_not_periodic"] += 1
        return [s], c
    ref = Chem.MolToSmiles(m)
    out = [s]
    for x in links:
        v = Chem.MolToSmiles(m, rootedAtAtom=x)
        if v in out:
            c["duplicate"] += 1
            continue
        try:
            mv, _ = pf._parse_periodic(v)
        except Exception:                                            # noqa: BLE001
            c["drop_parse"] += 1
            continue
        if Chem.MolToSmiles(mv) == ref:
            out.append(v); c["kept"] += 1
        else:
            c["drop_other_molecule"] += 1
    return out, c
