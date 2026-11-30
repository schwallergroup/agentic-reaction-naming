"""Name reactions: free rules and error flags first, the LLM classifier only where they fall short.

    arc name reactions.csv -o named.tsv                  # free: rules + error model
    arc name reactions.csv -o named.tsv --llm --budget 5 # also the LLM for what the rules miss

Free steps (no API key, no cost):
1. The ordered USPTO v2 rule set (13,175 SMIRKS, first match wins). A rule matches when, run
   on some ordered choice of the recorded reactants, its first product is a recorded product
   (non-isomeric canonical SMILES; reactions with more than 4 reactants or products are not
   tried). Atom maps are not needed.
2. Where no SMIRKS matches: the ring rules (488 SMARTS over 380 classes). A ring rule matches when
   it finds a ring in the product with a bond the reactants did not have; the classes are tried in
   file order and the first match wins. This needs atom maps.
3. Error flags from two small MLPs on the DRFP fingerprint of reactants>>products: `p_error`
   (binary model) and, where it passes the threshold, the most likely error type (multi-class
   model). Needs the `free` extra: pip install "agentic-reaction-classifier[free]".

With llm=True, reactions with no rule match and reactions the error model flags go to
`classify()`; its verdict replaces the free one for them (it costs money; cap it with budget_usd).

Columns: reaction, code, name, source (rule / llm / none), flag ("" or multi_step,
not_derivable, mapping_or_record_error, salt_or_protonation, no_net_change), p_error and
confidence (high: LLM; medium: SMIRKS rule; low: ring rule, or a rule match the error model flags).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib import resources
from pathlib import Path

from rdkit import Chem, RDLogger

from .classifier import DEFAULT_MODEL, DEFAULT_THINKING
from .smirks import _ctx, compile_smirks, fires, parse, to_rxn
from .taxonomy import load_taxonomy

ERROR_TYPES = ["not_derivable", "mapping_or_record_error", "multi_step", "no_net_change", "salt_or_protonation"]
MULTI_CLASSES = ["real"] + ERROR_TYPES   # output order of the multi-class model
THRESHOLD = 0.1584                       # binary model: best error F1 on the validation set
COLUMNS = ["reaction", "code", "name", "source", "flag", "p_error", "confidence"]
FREE_HINT = 'The error flags need drfp and torch: pip install "agentic-reaction-classifier[free]"'
_MAP = re.compile(r":\d+\]")


def _data(name: str):
    return resources.files("agentic_reaction_classifier.data").joinpath(name)


@lru_cache(maxsize=1)
def load_rules() -> list[dict]:
    """The ordered rule set: dicts with name, smirks, class, source (first match wins)."""
    return [json.loads(ln) for ln in _data("uspto_v2_rules.jsonl").read_text("utf-8").splitlines() if ln.strip()]


@lru_cache(maxsize=1)
def load_ring_rules() -> dict[str, list[str]]:
    return json.loads(_data("uspto_v2_ring_rules.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def class_names() -> dict[str, str]:
    """code -> class name: the bundled taxonomy, else the leaf of the rule's own name."""
    names: dict[str, str] = {}
    for e in load_rules():
        names.setdefault(e["class"], e["name"].split(" - ", 1)[-1].split(": ")[-1])
    names.update(load_taxonomy())
    return names


# ---- rule matching (one copy of the compiled rules per process)

_W: dict = {}


def _init() -> None:
    RDLogger.DisableLog("rdApp.*")
    if _W:
        return
    queries: dict[str, int] = {}
    qmols, rules = [], []
    for e in load_rules():
        c = compile_smirks(e["smirks"])
        if c is None:
            rules.append(None)
            continue
        ids = []
        for text, t in zip(e["smirks"].split(">>")[0].split("."), c.templates):
            if text not in queries:
                queries[text] = len(qmols)
                qmols.append(t)
            ids.append(queries[text])
        rules.append((c, ids))
    ring = [(code, [q for q in (Chem.MolFromSmarts(s) for s in pats) if q is not None])
            for code, pats in load_ring_rules().items()]
    _W.update(rules=rules, qmols=qmols, ring=ring)


def first_rule(rxn: str) -> int | None:
    """Index of the first rule in the ordered set that fires on `rxn` (reactants>>products), or None."""
    _init()
    p = parse(rxn)
    if p is None:
        return None
    hit: dict[int, bool] = {}
    qmols = _W["qmols"]
    for j, r in enumerate(_W["rules"]):
        if r is None or len(r[1]) > len(p.mols):
            continue
        ok = True
        for q in r[1]:
            h = hit.get(q)
            if h is None:
                h = hit[q] = any(m.HasSubstructMatch(qmols[q]) for m in p.mols)
            if not h:
                ok = False
                break
        if ok and fires(p, r[0]):
            return j
    return None


def _ring_fires(rxn: str, pats) -> bool:
    """A pattern matches a product ring with a bond between mapped atoms that the reactants lack."""
    left, _, right = rxn.partition(">>")
    r, p = Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)
    if r is None or p is None:
        return False
    rb = {frozenset((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())) for b in r.GetBonds()
          if b.GetBeginAtom().GetAtomMapNum() and b.GetEndAtom().GetAtomMapNum()}
    for q in pats:
        for match in p.GetSubstructMatches(q, maxMatches=50):
            s = set(match)
            for b in p.GetBonds():
                i, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if i in s and k in s and b.IsInRing():
                    a, c = p.GetAtomWithIdx(i).GetAtomMapNum(), p.GetAtomWithIdx(k).GetAtomMapNum()
                    if a and c and frozenset((a, c)) not in rb:
                        return True
    return False


def ring_class(mapped_rxn: str | None) -> str | None:
    """First ring-rule class that matches the atom-mapped reactants>>products, or None."""
    if not mapped_rxn or not _MAP.search(mapped_rxn):
        return None
    _init()
    for code, pats in _W["ring"]:
        if _ring_fires(mapped_rxn, pats):
            return code
    return None


def _mapped(rxn: str) -> str | None:
    parts = str(rxn).strip().split(" |")[0].split(">")
    return f"{parts[0]}>>{parts[2]}" if len(parts) == 3 and _MAP.search(parts[2]) else None


def _name_chunk(items: list[tuple[str | None, str | None]]) -> list[tuple[str, str] | None]:
    """(code, how) per (reactants>>products, mapped form): how is "rule" or "ring"."""
    _init()
    out = []
    for rxn, mapped in items:
        j = first_rule(rxn) if rxn else None
        if j is not None:
            out.append((load_rules()[j]["class"], "rule"))
            continue
        code = ring_class(mapped)
        out.append((code, "ring") if code else None)
    return out


def rule_names(reactions: list[str], n_jobs: int = 4, chunk: int = 25) -> list[tuple[str, str] | None]:
    """Per reaction: (class code, "rule" or "ring") from the free rules, or None."""
    items = [(to_rxn(r), _mapped(r)) for r in reactions]
    uniq = list(dict.fromkeys(items))
    if n_jobs <= 1 or len(uniq) <= chunk:
        res = _name_chunk(uniq)
    else:
        parts = [uniq[i:i + chunk] for i in range(0, len(uniq), chunk)]
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=_ctx(), initializer=_init) as ex:
            res = [x for part in ex.map(_name_chunk, parts) for x in part]
    by = dict(zip(uniq, res))
    return [by[it] for it in items]


# ---- error model


@lru_cache(maxsize=1)
def _models():
    try:
        import torch
        from torch import nn
    except ImportError:
        raise ImportError(FREE_HINT) from None

    def mlp(n_out):
        return nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(128, n_out))
    out = {}
    for name, n in (("binary", 2), ("multi", 6)):
        m = mlp(n)
        with resources.as_file(_data(f"mlp_{name}.pt")) as path:
            m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        m.eval()
        out[name] = m
    return out


def error_scores(reactions: list[str]) -> list[tuple[float, str] | None]:
    """Per reaction: (p_error, most likely error type), or None when it cannot be encoded.
    DRFP of reactants>>products (2048 bits, radius 3, atom maps and reagents dropped)."""
    try:
        import numpy as np
        import torch
        from drfp import DrfpEncoder
    except ImportError:
        raise ImportError(FREE_HINT) from None
    models = _models()
    fps, ok = [], []
    for r in reactions:
        rxn = to_rxn(r)
        try:
            fps.append(DrfpEncoder.encode(rxn, n_folded_length=2048, radius=3)[0])
            ok.append(True)
        except Exception:  # noqa: BLE001
            ok.append(False)
    out: list[tuple[float, str] | None] = [None] * len(reactions)
    if not fps:
        return out
    x = torch.tensor(np.stack(fps), dtype=torch.float)
    with torch.no_grad():
        pb = torch.softmax(models["binary"](x), 1)[:, 1].numpy()
        pm = torch.softmax(models["multi"](x), 1)[:, 1:].numpy()  # error types only
    it = iter(range(len(fps)))
    for i, good in enumerate(ok):
        if good:
            k = next(it)
            out[i] = (float(pb[k]), ERROR_TYPES[int(pm[k].argmax())])
    return out


# ---- the entry point


def name_reactions(reactions: list[str], llm: bool = False, budget_usd: float | None = None,
                   model: str = DEFAULT_MODEL, thinking_level: str = DEFAULT_THINKING, n_jobs: int = 4,
                   error_model: bool = True, verbose: bool = False, **classify_kwargs):
    """Name reaction SMILES (`reactants>agents>products` or `reactants>>products`, atom maps
    optional but needed for the ring rules and for grouping in the LLM step).

    Returns a pandas DataFrame, one row per input reaction, with the columns in `COLUMNS`.
    llm=True sends reactions with no rule match, and those the error model flags, to
    `classify()` (paid; `budget_usd` caps the spend, other keyword arguments go to classify).
    error_model=False skips the error flags (and the drfp/torch dependency)."""
    import pandas as pd

    reactions = [str(r) for r in reactions]
    names = class_names()
    named = rule_names(reactions, n_jobs)
    scores = error_scores(reactions) if error_model else [None] * len(reactions)
    rows = []
    for r, hit, sc in zip(reactions, named, scores):
        code, how = hit if hit else ("", "")
        p_err = round(sc[0], 4) if sc else float("nan")
        flag = sc[1] if sc and sc[0] >= THRESHOLD else ""
        conf = "" if not code else ("low" if how == "ring" or flag else "medium")
        rows.append({"reaction": r, "code": code, "name": names.get(code, "") if code else "",
                     "source": "rule" if code else "none", "flag": flag, "p_error": p_err, "confidence": conf})
    df = pd.DataFrame(rows, columns=COLUMNS)
    if llm:
        _with_llm(df, budget_usd, model, thinking_level, verbose, classify_kwargs)
    return df


def _with_llm(df, budget_usd, model, thinking_level, verbose, kwargs) -> None:
    from .classifier import classify
    todo = [i for i in range(len(df)) if df.at[i, "source"] == "none" or df.at[i, "flag"]]
    if not todo:
        return
    kwargs.setdefault("curate", "off")
    res = classify([df.at[i, "reaction"] for i in todo], budget_usd=budget_usd, model=model,
                   thinking_level=thinking_level, verbose=verbose, **kwargs)
    by_id = {c.cohort_id: c for c in res.cohorts}
    for i, cid in zip(todo, res.reaction_cohort):
        c = by_id[cid]
        if c.decision in ("existing", "extend") and c.code:
            df.loc[i, ["code", "name", "source", "flag", "confidence"]] = \
                [c.code, res.taxonomy.get(c.code, ""), "llm", "", "high"]
        elif c.decision == "not_a_reaction":
            reason = c.invalid_reason if c.invalid_reason in ERROR_TYPES else "not_derivable"
            df.loc[i, ["code", "name", "source", "flag", "confidence"]] = ["", "", "llm", reason, "high"]
        # failed / skipped (budget) / pending: the free result stays


# ---- command line


def _read_reactions(path: Path, smiles_col: str | None) -> list[str]:
    import pandas as pd
    if path.suffix in (".txt", ".smi"):
        return [ln.split()[0] for ln in path.read_text().splitlines() if ln.strip()]
    df = pd.read_parquet(path) if path.suffix == ".parquet" else \
        pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype=str)
    cols = [smiles_col] if smiles_col else ["reaction_smiles", "reaction", "SANITIZED_REACTION", "rxn", "smiles"]
    col = next((c for c in cols if c in df.columns), None)
    if col is None:
        raise SystemExit(f"no reaction column in {path} (tried {', '.join(cols)}); use --smiles-col")
    return df[col].fillna("").astype(str).tolist()


def cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="arc", description="agentic reaction classifier")
    sub = ap.add_subparsers(dest="command", required=True)
    n = sub.add_parser("name", help="name reactions (free rules and error flags; --llm for the rest)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    n.add_argument("input", type=Path, help="csv, tsv, parquet, or .txt/.smi with one reaction per line")
    n.add_argument("-o", "--output", type=Path, required=True, help="output table (.tsv, or .csv)")
    n.add_argument("--smiles-col", default=None, help="default: first of reaction_smiles, reaction, ...")
    n.add_argument("--llm", action="store_true", help="send what the free steps miss or flag to the LLM (paid)")
    n.add_argument("--budget", type=float, default=None, help="USD cap for the LLM step")
    n.add_argument("--model", default=DEFAULT_MODEL)
    n.add_argument("--thinking", default=DEFAULT_THINKING, choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"])
    n.add_argument("--n-jobs", type=int, default=4, help="processes for the rules")
    n.add_argument("--no-error-model", action="store_true", help="skip the error flags (no drfp/torch needed)")
    args = ap.parse_args(argv)
    if args.llm and args.budget is None:
        print("note: --llm without --budget has no spending cap", file=sys.stderr)
    df = name_reactions(_read_reactions(args.input, args.smiles_col), llm=args.llm, budget_usd=args.budget,
                        model=args.model, thinking_level=args.thinking, n_jobs=args.n_jobs,
                        error_model=not args.no_error_model, verbose=args.llm)
    df.to_csv(args.output, sep="," if args.output.suffix == ".csv" else "\t", index=False)
    counts = df["source"].value_counts().to_dict()
    print(json.dumps({"reactions": len(df), "by_source": counts, "flagged": int((df["flag"] != "").sum())}))


if __name__ == "__main__":
    cli()
