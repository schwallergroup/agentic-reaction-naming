"""RDKit side of the generalize mode: exact reaction templates (from heresi), SMIRKS
checks, and matching.

Matching follows Rxn-INSIGHT's `name_reaction` exactly, so what is measured here is
what Rxn-INSIGHT will do with the database:
- reactions are `reactants>>products` (agents and atom maps dropped); more than 4
  reactants or products cannot be named;
- a SMIRKS "fires" on a reaction when, applied to some injective assignment of
  reactant molecules to its reactant templates, its FIRST product is one of the
  recorded products (non-isomeric canonical SMILES, products not sanitized).
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from .cohorts import split_reaction

RDLogger.DisableLog("rdApp.*")

MAX_COMPONENTS = 4  # Rxn-INSIGHT names nothing with more reactants or products


def _ctx():
    # forking a process that runs threads (generalize works on classes in threads) can deadlock
    methods = mp.get_all_start_methods()
    return mp.get_context("forkserver" if "forkserver" in methods else "spawn")
_MAP_RE = re.compile(r":(\d+)\]")


def to_rxn(rxn: str) -> str | None:
    """`reactants>>products` without agents, atom maps or CXSMILES block; None if malformed."""
    try:
        r, _a, p = split_reaction(str(rxn))
    except ValueError:
        return None
    return f"{r}>>{p}" if r and p else None


class Parsed(NamedTuple):
    mols: tuple
    expected: frozenset


def parse(rxn: str) -> Parsed | None:
    """Reactant molecules and recorded products, or None if Rxn-INSIGHT could not name the reaction."""
    left, _, right = rxn.partition(">>")
    rs, ps = left.split("."), right.split(".")
    if not left or not right or len(rs) > MAX_COMPONENTS or len(ps) > MAX_COMPONENTS:
        return None
    mols = tuple(Chem.MolFromSmiles(s) for s in rs)
    if any(m is None for m in mols):
        return None
    expected = set()
    for s in ps:
        m = Chem.MolFromSmiles(s)
        expected.add(Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else s)
    return Parsed(mols, frozenset(expected))


def check(smirks: str) -> str | None:
    """Why `smirks` cannot go into a Rxn-INSIGHT database, or None if it can."""
    if not isinstance(smirks, str) or smirks.count(">>") != 1:
        return "not of the form reactants>>product"
    left, right = smirks.split(">>")
    try:
        rxn = AllChem.ReactionFromSmarts(smirks)
    except Exception as e:  # noqa: BLE001
        return f"RDKit cannot parse it ({str(e).strip().splitlines()[-1][:200] if str(e).strip() else type(e).__name__})"
    if rxn is None:
        return "RDKit cannot parse it"
    k = rxn.GetNumReactantTemplates()
    if k != len(left.split(".")):
        return "reactant templates must be separated by '.' only, without component-level grouping"
    if not 1 <= k <= MAX_COMPONENTS:
        return f"{k} reactant templates; Rxn-INSIGHT allows 1 to {MAX_COMPONENTS}"
    if rxn.GetNumProductTemplates() != 1:
        return "exactly one product template is needed (Rxn-INSIGHT compares the first product only)"
    rmaps, pmaps = [int(x) for x in _MAP_RE.findall(left)], [int(x) for x in _MAP_RE.findall(right)]
    if len(rmaps) != len(set(rmaps)):
        return "a map number is used twice on the reactant side"
    if set(pmaps) - set(rmaps):
        return f"product map numbers {sorted(set(pmaps) - set(rmaps))} do not appear on the reactant side"
    return None


def n_reactants(smirks: str) -> int:
    """Reactant templates as Rxn-INSIGHT's `curate_smirks` counts them."""
    return len(smirks.split(">>")[0].split("."))


class Compiled:
    __slots__ = ("smirks", "rxn", "templates")

    def __init__(self, smirks: str) -> None:
        self.smirks = smirks
        self.rxn = AllChem.ReactionFromSmarts(smirks)
        self.rxn.Initialize()
        self.templates = [self.rxn.GetReactantTemplate(i) for i in range(self.rxn.GetNumReactantTemplates())]


def compile_smirks(smirks: str) -> Compiled | None:
    """For matching an existing database: whatever Rxn-INSIGHT can fire (RDKit parses it, its '.'-count
    equals its reactant templates, at least one product). New SMIRKS must also pass `check`."""
    try:
        c = Compiled(smirks)
    except Exception:  # noqa: BLE001
        return None
    ok = len(c.templates) == n_reactants(smirks) <= MAX_COMPONENTS and c.rxn.GetNumProductTemplates() >= 1
    return c if ok else None


def _tuples(p: Parsed, c: Compiled):
    """Reactant tuples worth running: injective assignments where every template has a substructure hit."""
    n, k = len(p.mols), len(c.templates)
    if k > n:
        return
    hits = [[m.HasSubstructMatch(t) for m in p.mols] for t in c.templates]
    if not all(any(h) for h in hits):
        return
    for tup in itertools.permutations(range(n), k):
        if all(hits[t][i] for t, i in enumerate(tup)):
            yield tuple(p.mols[i] for i in tup)


def outcome(p: Parsed, c: Compiled) -> tuple[bool, list[str]]:
    """(fires, first products it made): what a SMIRKS does to one reaction."""
    made: list[str] = []
    for tup in _tuples(p, c):
        try:
            outcomes = c.rxn.RunReactants(tup)
        except Exception:  # noqa: BLE001
            continue
        for prods in outcomes:
            try:
                smi = Chem.MolToSmiles(prods[0], isomericSmiles=False)
            except Exception:  # noqa: BLE001
                continue
            if smi in p.expected:
                return True, [smi]
            if smi not in made:
                made.append(smi)
    return False, made


def fires(p: Parsed, c: Compiled) -> bool:
    return outcome(p, c)[0]


# ---- exact templates (heresi)


def require_heresi(what: str) -> None:
    """Raise a clear error when heresi, needed for `what`, is not installed."""
    try:
        import heresi  # noqa: F401
    except ImportError:
        raise ImportError(f"{what} need heresi, which is not on PyPI: "
                          "pip install git+https://github.com/schwallergroup/heresi") from None

def exact_template(rxn: str) -> str | None:
    """Radius-0 reactant / radius-1 product forward template without ring info (the
    `TEMPLATE_rr0rp1_ring0` of the earlier pipeline), from heresi's local atom mapping."""
    try:
        import heresi
        from heresi.template_smarts import build_specific_templates
        sig = heresi.encode(rxn, radius=1, detail=1)
        forward, _retro = build_specific_templates(sig.center, include_ring_info=False,
                                                   radius_reactant=0, radius_product=1)
        return forward
    except Exception:  # noqa: BLE001 - unmappable reactions get no template
        return None


def _templates_chunk(rxns: list[str]) -> list[str | None]:
    RDLogger.DisableLog("rdApp.*")
    return [exact_template(r) for r in rxns]


def templates(rxns: list[str], n_jobs: int = 8, chunk: int = 50) -> list[str | None]:
    if n_jobs <= 1 or len(rxns) <= chunk:
        return _templates_chunk(rxns)
    parts = [rxns[i:i + chunk] for i in range(0, len(rxns), chunk)]
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=_ctx()) as ex:
        return [t for part in ex.map(_templates_chunk, parts) for t in part]


# ---- reactions x SMIRKS

_WORKER: list[Compiled | None] = []


def _init_worker(smirks: list[str]) -> None:
    RDLogger.DisableLog("rdApp.*")
    _WORKER[:] = [compile_smirks(s) for s in smirks]


def _match_chunk(args: tuple[int, list[str]]) -> list[tuple[int, list[int]]]:
    start, rxns = args
    out = []
    for i, rxn in enumerate(rxns, start):
        p = parse(rxn)
        if p is None:
            continue
        hit = [j for j, c in enumerate(_WORKER) if c is not None and fires(p, c)]
        if hit:
            out.append((i, hit))
    return out


def match(rxns: list[str], smirks: list[str], n_jobs: int = 8, chunk: int = 100) -> dict[str, list[int]]:
    """For each SMIRKS, the indices of the reactions whose product it reproduces."""
    smirks = list(dict.fromkeys(smirks))
    hits: dict[str, list[int]] = {s: [] for s in smirks}
    if not smirks or not rxns:
        return hits
    parts = [(i, rxns[i:i + chunk]) for i in range(0, len(rxns), chunk)]
    if n_jobs <= 1 or len(parts) == 1:
        _init_worker(smirks)
        results = map(_match_chunk, parts)
        done = [r for part in results for r in part]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=_ctx(), initializer=_init_worker,
                                 initargs=(smirks,)) as ex:
            done = [r for part in ex.map(_match_chunk, parts) for r in part]
    for i, js in done:
        for j in js:
            hits[smirks[j]].append(i)
    return hits
