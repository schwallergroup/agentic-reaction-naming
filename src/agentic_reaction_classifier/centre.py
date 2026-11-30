"""Rule matching on atom-mapped reactions: two ways a SMIRKS can "fire", and ring rules.

strict  Rxn-INSIGHT's rule: the first product of RunReactants equals a recorded product
        (whole molecule, non-isomeric). Fails on records that hide two steps (a coupling
        plus an ester hydrolysis, for example).
centre  the SMIRKS's own change is in the record: on the atoms the SMIRKS maps, the bonds,
        H counts and charges it makes equal the recorded product's on the same atoms (found
        through the record's atom maps). Changes elsewhere in the molecule are allowed.
ring    a ring SMARTS fires when the product holds a match in which at least one ring bond
        is new (its two atoms, found by atom map, were not bonded in the reactants).

Reactions are `reactants>>products` with atom maps (agents dropped). Centre and ring
matching need the maps; strict matching does not.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
MAX_COMPONENTS = 4
RING_PREFIX = "ring:"  # rule lists mark ring SMARTS with this prefix


def _ctx():
    # forking a process that runs threads can deadlock; forkserver (or spawn) avoids it
    methods = mp.get_all_start_methods()
    return mp.get_context("forkserver" if "forkserver" in methods else "spawn")


class Rec:
    """A recorded reaction parsed once: reactant molecules, recorded products, mapped product."""

    __slots__ = ("mols", "expected", "pmol", "pidx")

    def __init__(self, rxn: str):
        left, _, right = rxn.partition(">>")
        rs, ps = left.split("."), right.split(".")
        self.mols = None
        if not left or not right or len(rs) > MAX_COMPONENTS or len(ps) > MAX_COMPONENTS:
            return
        mols = [Chem.MolFromSmiles(s) for s in rs]
        pm = Chem.MolFromSmiles(right)
        if any(m is None for m in mols) or pm is None:
            return
        exp = set()
        for s in ps:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                for a in m.GetAtoms():
                    a.SetAtomMapNum(0)
                exp.add(Chem.MolToSmiles(m, isomericSmiles=False))
        self.mols, self.expected, self.pmol = tuple(mols), exp, pm
        self.pidx = {a.GetAtomMapNum(): a.GetIdx() for a in pm.GetAtoms() if a.GetAtomMapNum()}


def compile_smirks(s: str):
    """(reaction, reactant templates), or None when RDKit or Rxn-INSIGHT could not use it."""
    try:
        rxn = AllChem.ReactionFromSmarts(s)
        rxn.Initialize()
        k = rxn.GetNumReactantTemplates()
        if k != len(s.split(">>")[0].split(".")) or not 1 <= k <= MAX_COMPONENTS or rxn.GetNumProductTemplates() < 1:
            return None
        return rxn, [rxn.GetReactantTemplate(i) for i in range(k)]
    except Exception:  # noqa: BLE001
        return None


def _tuples(rec: Rec, tpls):
    n, k = len(rec.mols), len(tpls)
    if k > n:
        return
    hits = [[m.HasSubstructMatch(t) for m in rec.mols] for t in tpls]
    if not all(any(x) for x in hits):
        return
    for tup in itertools.permutations(range(n), k):
        if all(hits[t][i] for t, i in enumerate(tup)):
            yield tuple(rec.mols[i] for i in tup)


def _centre_ok(prod, tup, rec: Rec) -> bool:
    """Compare the made product with the recorded one on the atoms the SMIRKS mapped."""
    try:
        prod.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(prod)
    except Exception:  # noqa: BLE001
        return False
    src = {}  # made-product atom idx -> recorded map number
    for a in prod.GetAtoms():
        if a.HasProp("old_mapno") and a.HasProp("react_atom_idx") and a.HasProp("react_idx"):
            m = tup[a.GetIntProp("react_idx")].GetAtomWithIdx(a.GetIntProp("react_atom_idx")).GetAtomMapNum()
            if not m or m not in rec.pidx:
                return False
            src[a.GetIdx()] = m
    if len(src) < 2:
        return False
    P = rec.pmol
    for i, m in src.items():
        a, b = prod.GetAtomWithIdx(i), P.GetAtomWithIdx(rec.pidx[m])
        if a.GetTotalNumHs() != b.GetTotalNumHs() or a.GetFormalCharge() != b.GetFormalCharge():
            return False
    for (i, mi), (j, mj) in itertools.combinations(list(src.items()), 2):
        b1 = prod.GetBondBetweenAtoms(i, j)
        b2 = P.GetBondBetweenAtoms(rec.pidx[mi], rec.pidx[mj])
        if (None if b1 is None else b1.GetBondType()) != (None if b2 is None else b2.GetBondType()):
            return False
    return True


def fires(rec: Rec, comp, mode: str) -> bool:
    """Whether a compiled SMIRKS fires on a parsed reaction ("strict" or "centre")."""
    if rec.mols is None or comp is None:
        return False
    rxn, tpls = comp
    for tup in _tuples(rec, tpls):
        try:
            outs = rxn.RunReactants(tup, 50)
        except Exception:  # noqa: BLE001
            continue
        for prods in outs:
            p = prods[0]
            if mode == "strict":
                try:
                    q = Chem.Mol(p)
                    for a in q.GetAtoms():
                        a.SetAtomMapNum(0)
                    if Chem.MolToSmiles(q, isomericSmiles=False) in rec.expected:
                        return True
                except Exception:  # noqa: BLE001
                    pass
            elif _centre_ok(Chem.Mol(p), tup, rec):
                return True
    return False


_W: dict = {}


def _init(smirks):
    RDLogger.DisableLog("rdApp.*")
    _W["c"] = [compile_smirks(s) for s in smirks]


def _chunk(args):
    start, rxns = args
    out = []
    for i, r in enumerate(rxns, start):
        rec = Rec(r)
        if rec.mols is None:
            continue
        for j, c in enumerate(_W["c"]):
            if c is None:
                continue
            s = fires(rec, c, "strict")
            if s or fires(rec, c, "centre"):
                out.append((i, j, s))
    return out


def match(rxns: list[str], smirks: list[str], n_jobs: int = 4, chunk: int = 200) -> dict[str, dict[str, list[int]]]:
    """{smirks: {"strict": [index], "centre": [index]}}; a strict hit also counts as a centre hit."""
    smirks = list(dict.fromkeys(smirks))
    res = {s: {"strict": [], "centre": []} for s in smirks}
    if not smirks or not rxns:
        return res
    parts = [(i, rxns[i:i + chunk]) for i in range(0, len(rxns), chunk)]
    if n_jobs <= 1 or len(parts) == 1:
        _init(smirks)
        done = map(_chunk, parts)
    else:
        ex = ProcessPoolExecutor(n_jobs, mp_context=_ctx(), initializer=_init, initargs=(smirks,))
        with ex:
            done = list(ex.map(_chunk, parts))
    for part in done:
        for i, j, s in part:
            res[smirks[j]]["centre"].append(i)
            if s:
                res[smirks[j]]["strict"].append(i)
    return res


# ---- ring rules


def _mapped_bonds(mol) -> set[frozenset]:
    out = set()
    for b in mol.GetBonds():
        a, c = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if a and c:
            out.add(frozenset((a, c)))
    return out


def ring_fires(rxn: str, pats) -> list[int]:
    """Indices of the ring SMARTS (compiled) that fire on one mapped reaction."""
    left, _, right = rxn.partition(">>")
    r, p = Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)
    if r is None or p is None:
        return []
    rb = _mapped_bonds(r)
    out = []
    for j, q in enumerate(pats):
        if q is None:
            continue
        for hit in p.GetSubstructMatches(q, maxMatches=50):
            s = set(hit)
            new = False
            for b in p.GetBonds():
                i, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if i in s and k in s and b.IsInRing():
                    a, c = p.GetAtomWithIdx(i).GetAtomMapNum(), p.GetAtomWithIdx(k).GetAtomMapNum()
                    if a and c and frozenset((a, c)) not in rb:
                        new = True
                        break
            if new:
                out.append(j)
                break
    return out


_P: dict = {}


def _ring_init(sm):
    RDLogger.DisableLog("rdApp.*")
    _P["p"] = [Chem.MolFromSmarts(s) for s in sm]


def _ring_chunk(a):
    st, rx = a
    return [(i, j) for i, r in enumerate(rx, st) for j in ring_fires(r, _P["p"])]


def match_rings(rxns: list[str], smarts: list[str], n_jobs: int = 4, chunk: int = 300) -> dict[str, list[int]]:
    """{ring SMARTS: [indices of the reactions it fires on]}."""
    smarts = list(dict.fromkeys(smarts))
    res: dict[str, list[int]] = {s: [] for s in smarts}
    if not smarts or not rxns:
        return res
    parts = [(i, rxns[i:i + chunk]) for i in range(0, len(rxns), chunk)]
    if n_jobs <= 1 or len(parts) == 1:
        _ring_init(smarts)
        done = map(_ring_chunk, parts)
    else:
        ex = ProcessPoolExecutor(n_jobs, mp_context=_ctx(), initializer=_ring_init, initargs=(smarts,))
        with ex:
            done = list(ex.map(_ring_chunk, parts))
    for part in done:
        for i, j in part:
            res[smarts[j]].append(i)
    return res


def forms_ring(rxn: str) -> bool:
    """True when the product has a ring bond between two mapped atoms not bonded in the reactants."""
    left, _, right = rxn.partition(">>")
    r, p = Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)
    if r is None or p is None:
        return False
    rb = _mapped_bonds(r)
    for b in p.GetBonds():
        a, c = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if b.IsInRing() and a and c and frozenset((a, c)) not in rb:
            return True
    return False


def match_rules(rxns: list[str], rules: list[str], n_jobs: int = 4) -> dict[str, dict[str, list[int]]]:
    """Match a mixed rule list (SMIRKS and "ring:" SMARTS). Ring rules have no strict form:
    their "strict" list is empty and "centre" holds their fires."""
    plain = [s for s in rules if not s.startswith(RING_PREFIX)]
    rings = [s[len(RING_PREFIX):] for s in rules if s.startswith(RING_PREFIX)]
    out = match(rxns, plain, n_jobs) if plain else {}
    if rings:
        mr = match_rings(rxns, rings, n_jobs)
        for s in rings:
            out[RING_PREFIX + s] = {"strict": [], "centre": mr[s]}
    return out
