"""
Periodic form (v2 of loop_form.py): one cut-free string per linear polymer.

Why.  A linear repeat unit [*:1]...[*:2] can be cut at any single main-chain bond that is not in a
ring, and each cut gives a different string for the same polymer (cut_check.py: median 4-6
writings).  The periodic form writes the repeat unit closed into a loop (end bonded to start, as in
the real chain) and puts a link atom '*' on EVERY main-chain bond where a cut could go, including the
bond to the next unit.  No cut is special, so all writings give one canonical string.  It is plain
SMILES (RDKit can read it).

  PET   [*:1]OCCOC(=O)c1ccc(C([*:2])=O)cc1  and  [*:1]CCOC(=O)c1ccc(C(=O)O[*:2])cc1
        -> O=C1*O*C*C*O*C(=O)*c2ccc(cc2)*1   (one string)

Rules (all chosen so that the result does not depend on the input writing):
  * cut-eligible bond: not in a ring and on the main chain (removing it separates the two ends);
    single, double or triple (a double inter-unit bond, e.g. ROMP C=[*:1], gives  C=*=C ), except
    a double bond with cis/trans stereo, which a cut would erase.
  * aromaticity is the one of the OPEN repeat unit (rings never change with the cut); it is kept
    fixed, so closing the loop can not make an imide or other ring aromatic through a link atom.
  * stereo (R/S and E/Z) is carried through with RDKit FragmentOnBonds / molzip, which keep the
    neighbour order of stereo atoms (plain bond removal / addition can invert R/S).
  * repeated units are reduced: if the loop is k identical copies of a smaller unit, it is written
    once (PE written as CC or CCCC -> one string); a unit whose main chain is a single atom (CF2,
    or a reduced CC) is written as two copies so that the loop is a simple graph.
Decoding: remove one link atom, its two neighbours get [*:1] / [*:2]; every other link atom becomes
a plain bond.  `decode(..., "canonical")` picks the cut from RDKit canonical ranks (a canonical
cut, the same idea as the Ramprasad-group psmiles canonicaliser).

Scope: linear polymers (two stars, one per end).  Ladders and other topologies raise PFError.
"""

from __future__ import annotations

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

BT = {Chem.BondType.SINGLE: "-", Chem.BondType.DOUBLE: "=", Chem.BondType.TRIPLE: "#"}
# keep the aromatic flags we set; still compute rings, valence, conjugation, hybridisation
SAN_KEEP_AROM = Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY
BASE = 100            # first temporary dummy label
NO_STEREO = (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)


class PFError(ValueError):
    """The input can not be written in periodic form (reason in args[0])."""


# ----------------------------------------------------------------------------- helpers
def _finish(m: Chem.Mol) -> Chem.Mol:
    m.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(m, SAN_KEEP_AROM)
    return m


def _iso_to_map(m: Chem.Mol, lo: int = BASE) -> None:
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetIsotope() >= lo:
            a.SetAtomMapNum(a.GetIsotope())
            a.SetIsotope(0)


def _fragment(m: Chem.Mol, bonds: list[Chem.Bond], start: int) -> tuple[Chem.Mol, list[tuple[int, int]]]:
    """FragmentOnBonds with distinct labels; returns the fragmented mol and, per bond, the labels
    (label on the dummy attached to the bond's BEGIN atom, label on the dummy attached to its END
    atom).  RDKit: the dummy with dummyLabels[k][0] replaces the begin atom, i.e. sits on the end atom."""
    labels = [(start + 2 * k, start + 2 * k + 1) for k in range(len(bonds))]
    f = Chem.FragmentOnBonds(m, [b.GetIdx() for b in bonds], addDummies=True, dummyLabels=labels)
    _iso_to_map(f, start)
    on_begin_end = [(l1, l0) for (l0, l1) in labels]
    return f, on_begin_end


def _zip(*mols: Chem.Mol) -> Chem.Mol:
    combo = mols[0]
    for x in mols[1:]:
        combo = Chem.CombineMols(combo, x)
    return Chem.molzip(combo)


def _linker(a: int, c: int, bt) -> Chem.Mol:
    s = BT[bt]
    return Chem.MolFromSmiles(f"[*:{a}]{s}*{s}[*:{c}]", sanitize=False)


def open_ends(m: Chem.Mol) -> tuple[int, int, int, int, Chem.BondType]:
    """(star1, star2, neighbour1, neighbour2, inter-unit bond type) of a linear repeat unit."""
    d = [a for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(d) != 2 or sorted(a.GetAtomMapNum() for a in d) != [1, 2]:
        raise PFError("not_two_typed_stars")
    s = {a.GetAtomMapNum(): a for a in d}
    if any(a.GetDegree() != 1 for a in d):
        raise PFError("star_degree")
    b1, b2 = s[1].GetBonds()[0], s[2].GetBonds()[0]
    if b1.GetBondType() != b2.GetBondType() or b1.GetBondType() not in BT:
        raise PFError("star_bond_type")
    i1, i2 = s[1].GetIdx(), s[2].GetIdx()
    n1, n2 = b1.GetOtherAtomIdx(i1), b2.GetOtherAtomIdx(i2)
    if {n1, n2} & {i1, i2}:
        raise PFError("star_bonded_to_star")
    return i1, i2, n1, n2, b1.GetBondType()


def cut_bonds(m: Chem.Mol, n1: int, n2: int) -> list[Chem.Bond]:
    """Main-chain bonds outside rings (the bridges between the two ends)."""
    if n1 == n2:
        return []
    path = Chem.GetShortestPath(m, n1, n2)
    out = []
    for i in range(len(path) - 1):
        b = m.GetBondBetweenAtoms(path[i], path[i + 1])
        if b.IsInRing():
            continue
        if b.GetBondType() not in BT:
            raise PFError("unusual_main_chain_bond")
        # a cut through a cis/trans double bond would lose its stereo: not an equivalent writing
        if b.GetBondType() != Chem.BondType.SINGLE and b.GetStereo() not in NO_STEREO:
            continue
        out.append(b)
    return out


def double(m: Chem.Mol) -> Chem.Mol:
    """[*:1]-U-[*:2]  ->  [*:1]-U-U-[*:2]  (stereo kept)."""
    a, b = Chem.Mol(m), Chem.Mol(m)
    for x in a.GetAtoms():
        if x.GetAtomMapNum() == 2:
            x.SetAtomMapNum(90)
    for x in b.GetAtoms():
        if x.GetAtomMapNum() == 1:
            x.SetAtomMapNum(90)
    z = _zip(a, b)
    return _reparse(z)


def _reparse(m: Chem.Mol) -> Chem.Mol:
    """Full RDKit sanitisation from a SMILES round trip (aromaticity perceived on the open unit)."""
    out = Chem.MolFromSmiles(Chem.MolToSmiles(m))
    if out is None:
        raise PFError("sanitize")
    return out


# ----------------------------------------------------------------------------- closing the loop
def close(m: Chem.Mol) -> Chem.Mol:
    """Closed loop with a link atom on every cut-eligible bond; aromatic flags of the open unit."""
    s1, s2, n1, n2, bt = open_ends(m)
    cuts = cut_bonds(m, n1, n2)
    pieces = []
    if cuts:
        f, lab = _fragment(m, cuts, BASE)
        pieces.append(f)
        for (la, lb), b in zip(lab, cuts):
            pieces.append(_linker(la, lb, b.GetBondType()))
    else:
        pieces.append(Chem.Mol(m))
    pieces.append(_linker(1, 2, bt))
    z = _zip(*pieces)
    if any(a.GetAtomMapNum() for a in z.GetAtoms()):
        raise PFError("zip_left_labels")
    return _finish(z)


def _segments(z: Chem.Mol):
    """Walk once around the loop.  Returns [(signature, segment mol with entry map 1 / exit map 2,
    entry atom == exit atom)] in walk order."""
    links = [a.GetIdx() for a in z.GetAtoms() if a.GetAtomicNum() == 0]
    bonds = [b for x in links for b in z.GetAtomWithIdx(x).GetBonds()]
    f, lab = _fragment(z, bonds, BASE)
    poly_label = {}                         # (link, polymer atom) -> label of the dummy on the polymer atom
    for (lbeg, lend), b in zip(lab, bonds):
        bi, ei = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if bi in links:
            poly_label[(bi, ei)] = lend
        else:
            poly_label[(ei, bi)] = lbeg
    frag_of = {}
    mapping: list = []
    frags = Chem.GetMolFrags(f, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mapping)
    seg_ids = []
    for k, (fm, idx) in enumerate(zip(frags, mapping)):
        if any(fm.GetAtomWithIdx(j).GetAtomicNum() != 0 for j in range(fm.GetNumAtoms())):
            seg_ids.append(k)
            for j in range(fm.GetNumAtoms()):
                ma = fm.GetAtomWithIdx(j).GetAtomMapNum()
                if ma:
                    frag_of[ma] = k
    label_owner = {v: k for k, v in poly_label.items()}   # label -> (link, polymer atom)
    out = []
    x0 = links[0]
    nb = [n.GetIdx() for n in z.GetAtomWithIdx(x0).GetNeighbors()]
    x, p = x0, nb[1]
    for _ in range(len(links) + 1):
        entry = poly_label[(x, p)]
        k = frag_of[entry]
        fm = frags[k]
        dums = [fm.GetAtomWithIdx(j).GetAtomMapNum() for j in range(fm.GetNumAtoms())
                if fm.GetAtomWithIdx(j).GetAtomicNum() == 0]
        others = [d for d in dums if d != entry]
        if len(others) != 1:
            raise PFError("segment_not_two_ended")
        exit_ = others[0]
        seg = Chem.Mol(fm)
        att = {}
        for a in seg.GetAtoms():
            if a.GetAtomMapNum() in (entry, exit_):
                att[a.GetAtomMapNum()] = a.GetNeighbors()[0].GetIdx()
                a.SetAtomMapNum(1 if a.GetAtomMapNum() == entry else 2)
        seg = _finish(seg)
        out.append((Chem.MolToSmiles(seg), seg, att[entry] == att[exit_]))
        x_next, w = label_owner[exit_]
        p_next = [n.GetIdx() for n in z.GetAtomWithIdx(x_next).GetNeighbors() if n.GetIdx() != w]
        if len(p_next) != 1:
            p_next = [w]                    # single link, both sides in one segment
        x, p = x_next, p_next[0]
        if x == x0:
            break
    else:
        raise PFError("walk_did_not_close")
    if len(out) != len(links):
        raise PFError("walk_length")
    return out


def _reduced(z: Chem.Mol) -> Chem.Mol | None:
    """Open repeat unit with the smallest period, or None if z is already minimal."""
    seg = _segments(z)
    n = len(seg)
    sig = [s for s, _, _ in seg]
    p = next(d for d in range(1, n + 1) if n % d == 0 and all(sig[i] == sig[i % d] for i in range(n)))
    target = 2 if (p == 1 and seg[0][2]) else p
    if target >= n:
        return None
    mols = []
    for i in range(target):
        s = Chem.Mol(seg[i][1])
        for a in s.GetAtoms():
            if a.GetAtomMapNum() == 1 and i > 0:
                a.SetAtomMapNum(200 + i)
            elif a.GetAtomMapNum() == 2 and i < target - 1:
                a.SetAtomMapNum(201 + i)
        mols.append(s)
    return _reparse(_zip(*mols))


def minimal_unit(psmiles: str) -> str:
    """Typed PSMILES of the smallest repeat unit (repeats reduced; 1-atom main chain doubled)."""
    m = Chem.MolFromSmiles(psmiles)
    if m is None:
        raise PFError("parse")
    for _ in range(4):
        _, _, n1, n2, _ = open_ends(m)
        if n1 == n2:
            m = double(m)
            continue
        r = _reduced(close(m))
        if r is None:
            return Chem.MolToSmiles(m)
        m = r
    raise PFError("no_fixed_point")


def periodic(psmiles: str) -> str:
    """Canonical periodic form of a linear typed PSMILES; raises PFError.

    The loop is closed from every writing of the (minimal) repeat unit and the smallest string is
    kept.  The set of writings is the same whichever writing we start from, so the result does not
    depend on the input even where RDKit's aromaticity perception depends on where the stars sit."""
    unit = minimal_unit(psmiles)
    forms = set()
    for w in recuts(unit):
        forms.add(Chem.MolToSmiles(close(Chem.MolFromSmiles(w))))
    return min(forms)


# ----------------------------------------------------------------------------- decoding
def _parse_periodic(pf: str) -> tuple[Chem.Mol, list[int]]:
    z = Chem.MolFromSmiles(pf, sanitize=False)
    if z is None:
        raise PFError("parse")
    try:
        _finish(z)
    except Exception:
        raise PFError("sanitize") from None
    # an unsanitised parse keeps the / \ bond directions but does not turn them into E/Z: do it here
    # (chiral tags are kept exactly as written; no re-perception)
    Chem.SetBondStereoFromDirections(z)
    links = [a.GetIdx() for a in z.GetAtoms() if a.GetAtomicNum() == 0]
    if not links:
        raise PFError("no_link")
    if any(a.GetAtomMapNum() or a.GetIsotope() for a in z.GetAtoms() if a.GetAtomicNum() == 0):
        raise PFError("labelled_link")
    if len(Chem.GetMolFrags(z)) != 1:
        raise PFError("fragments")
    for x in links:
        a = z.GetAtomWithIdx(x)
        bt = {b.GetBondType() for b in a.GetBonds()}
        if a.GetDegree() != 2 or len(bt) != 1 or not bt <= set(BT) or not a.IsInRing():
            raise PFError("bad_link")
        if any(n.GetAtomicNum() == 0 for n in a.GetNeighbors()):
            raise PFError("link_next_to_link")
    return z, links


def decode(pf: str, choose: str | int = "canonical") -> str:
    """Typed PSMILES from a periodic form.  choose: 'canonical' (lowest canonical rank, single-bond
    links first) or an index into the link atoms in string order."""
    z, links = _parse_periodic(pf)
    rank = list(Chem.CanonicalRankAtoms(z, breakTies=True))
    if choose == "canonical":
        single = [x for x in links if z.GetAtomWithIdx(x).GetBonds()[0].GetBondType() == Chem.BondType.SINGLE]
        cut = min(single or links, key=lambda x: rank[x])
    else:
        cut = links[int(choose)]
    bonds = [b for x in links for b in z.GetAtomWithIdx(x).GetBonds()]
    bond_pos = {b.GetIdx(): k for k, b in enumerate(bonds)}
    f, lab = _fragment(z, bonds, BASE)
    relabel = {}
    for x in links:
        nb = sorted((n.GetIdx() for n in z.GetAtomWithIdx(x).GetNeighbors()), key=lambda i: rank[i])
        for j, pidx in enumerate(nb):
            b = z.GetBondBetweenAtoms(x, pidx)
            k = bond_pos[b.GetIdx()]
            lbeg, lend = lab[k]
            poly = lend if b.GetBeginAtomIdx() == x else lbeg
            relabel[poly] = (j + 1) if x == cut else 300 + x
    frags = Chem.GetMolFrags(f, asMols=True, sanitizeFrags=False)
    keep = []
    for fm in frags:
        if all(a.GetAtomicNum() == 0 for a in fm.GetAtoms()):
            continue                         # the link atom with its two dummies
        for a in fm.GetAtoms():
            if a.GetAtomMapNum() in relabel:
                a.SetAtomMapNum(relabel[a.GetAtomMapNum()])
        keep.append(fm)
    out = _zip(*keep)
    s = Chem.MolToSmiles(out)
    m = Chem.MolFromSmiles(s)
    if m is None:
        raise PFError("decoded_sanitize")
    open_ends(m)
    if len(Chem.GetMolFrags(m)) != 1:
        raise PFError("decoded_fragments")
    return Chem.MolToSmiles(m)


def canonical_cut(psmiles: str) -> str:
    """Canonical-cut typed PSMILES (one writing per polymer, cut picked by canonical ranks)."""
    return decode(periodic(psmiles), "canonical")


def is_canonical(pf: str) -> bool:
    """Strict check for generated strings: the string is exactly the periodic form of its polymer."""
    try:
        return periodic(decode(pf)) == pf
    except PFError:
        return False


# ----------------------------------------------------------------------------- stereo-safe recuts
def recuts(psmiles: str) -> set[str]:
    """Every writing of a linear repeat unit (other cut, both chain directions), built with
    FragmentOnBonds/molzip so that stereo is kept.  Independent of periodic(); used to test it."""
    m = Chem.MolFromSmiles(psmiles)
    s1, s2, n1, n2, bt = open_ends(m)
    out = set()
    variants = [Chem.Mol(m)]
    for c in cut_bonds(m, n1, n2):
        f, lab = _fragment(m, [c], BASE)
        for a in f.GetAtoms():
            if a.GetAtomMapNum() in (1, 2):
                a.SetAtomMapNum(95)          # join the old ends directly
        (lbeg, lend), = lab
        for a in f.GetAtoms():
            if a.GetAtomMapNum() == lend:
                a.SetAtomMapNum(1)
            elif a.GetAtomMapNum() == lbeg:
                a.SetAtomMapNum(2)
        try:
            variants.append(_reparse(_zip_pair(f)))
        except Exception:
            continue
    for v in variants:
        for flip in (False, True):
            w = Chem.Mol(v)
            if flip:
                for a in w.GetAtoms():
                    if a.GetAtomMapNum() in (1, 2):
                        a.SetAtomMapNum(3 - a.GetAtomMapNum())
            out.add(Chem.MolToSmiles(w))
    return out


def _zip_pair(f: Chem.Mol) -> Chem.Mol:
    """Join the two dummies labelled 95 (the old ends) of one molecule.  molzip refuses a pair in
    one molecule only if their neighbours are already bonded, which can not happen here."""
    return Chem.molzip(f)
