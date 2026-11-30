"""Check labelled reactions against their class's confirmation rules (no LLM calls).

    agentic-rxn-confirm labelled.tsv --rules rules/rules.json -o checked.tsv \\
        --smiles-col reaction --class-col code --id-col id

A reaction labelled with code c is checked against the rules of the longest prefix of c that
has rules (so tier-4 rules check tier-5 labels too). Each row gets one verdict:

  whole_product  a SMIRKS reproduces the recorded product (Rxn-INSIGHT's rule)
  ring           a ring rule fires (the product gains the class's ring)
  change_only    a SMIRKS's own change is in the record, but not the whole product
  no             no rule fires
  no_rules       no rules for this class or any parent

Reactions need atom maps for `ring` and `change_only`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger

from .centre import RING_PREFIX, Rec, _ctx, compile_smirks, fires, ring_fires

RDLogger.DisableLog("rdApp.*")
VERDICTS = ("whole_product", "ring", "change_only", "no", "no_rules")


def rule_class(code: str, rules: dict[str, list[str]]) -> str | None:
    """The longest prefix of `code` (itself included) that has rules."""
    parts = str(code or "").split(".")
    for n in range(len(parts), 0, -1):
        c = ".".join(parts[:n])
        if rules.get(c):
            return c
    return None


def _check(job):
    rules, items = job
    plain = [p for p in (compile_smirks(s) for s in rules if not s.startswith(RING_PREFIX)) if p is not None]
    pats = [Chem.MolFromSmarts(s[len(RING_PREFIX):]) for s in rules if s.startswith(RING_PREFIX)]
    out = []
    for k, rx in items:
        rec = Rec(rx)
        if any(fires(rec, p, "strict") for p in plain):
            v = "whole_product"
        elif pats and ring_fires(rx, pats):
            v = "ring"
        elif any(fires(rec, p, "centre") for p in plain):
            v = "change_only"
        else:
            v = "no"
        out.append((k, v))
    return out


def confirm(reactions: list[str], codes: list[str], rules: dict[str, list[str]], n_jobs: int = 4,
            chunk: int = 300) -> list[str]:
    """One verdict per reaction (`reactants>>products`, atom-mapped; agents are dropped)."""
    from .rules import strip_agents
    verdicts = ["no_rules"] * len(reactions)
    by: dict[str, list[tuple[int, str]]] = {}
    for k, (rx, code) in enumerate(zip(reactions, codes)):
        c = rule_class(code, rules)
        if c is None:
            continue
        try:
            by.setdefault(c, []).append((k, strip_agents(rx)))
        except ValueError:
            verdicts[k] = "no"
    jobs = [(rules[c], m[i:i + chunk]) for c, m in by.items() for i in range(0, len(m), chunk)]
    if n_jobs <= 1 or len(jobs) <= 1:
        parts = map(_check, jobs)
    else:
        with ProcessPoolExecutor(n_jobs, mp_context=_ctx()) as ex:
            parts = list(ex.map(_check, jobs))
    for part in parts:
        for k, v in part:
            verdicts[k] = v
    return verdicts


def main() -> None:
    import pandas as pd

    from .order import read_table
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="labelled reactions (csv, tsv, parquet)")
    ap.add_argument("--rules", type=Path, required=True, help="JSON {class code: [SMIRKS or ring:SMARTS]}")
    ap.add_argument("-o", "--output", type=Path, required=True, help="TSV with the id (or row) and the verdict")
    ap.add_argument("--smiles-col", default="reaction")
    ap.add_argument("--class-col", default="code")
    ap.add_argument("--id-col", default=None, help="default: the row number")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    df = read_table(args.input)
    rules = json.loads(args.rules.read_text("utf-8"))
    v = confirm(df[args.smiles_col].astype(str).tolist(), df[args.class_col].fillna("").astype(str).tolist(), rules,
                args.n_jobs)
    ids = df[args.id_col].tolist() if args.id_col else list(range(len(df)))
    out = pd.DataFrame({args.id_col or "row": ids, "class": df[args.class_col].tolist(),
                        "rule_class": [rule_class(c, rules) or "" for c in df[args.class_col].fillna("").astype(str)],
                        "rule_check": v})
    out.to_csv(args.output, sep="\t", index=False)
    print(json.dumps(dict(Counter(v)), indent=1))


if __name__ == "__main__":
    main()
