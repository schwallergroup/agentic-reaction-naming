"""Order a SMIRKS database for first-match naming and write it in Rxn-INSIGHT's format.

    agentic-rxn-order --db base.json new.json --reactions data.parquet -o final_ordered_smirks_db.json

Rxn-INSIGHT's `name_reaction` returns the FIRST SMIRKS that reproduces a reaction's
product. A false positive (class A's SMIRKS fires on a reaction of class B) therefore
disappears when B comes before A. The classes form a weighted directed graph, edge
A -> B weighted by the number of B reactions A fires on, and the order is:
1. strongly connected components (iterative Tarjan);
2. a topological order of the condensed graph (Kahn; ties: the component more others
   depend on first), which removes every false positive between components;
3. inside a component, a greedy minimum-feedback-arc order (largest in - out weight first).
This is the algorithm of reaction_classification/scripts/order_smirks_db.py and
build_fp_graph_and_reorder.py (94.2 % first-match accuracy on 666k USPTO reactions).
One addition: a class goes before its ancestor when the ancestor's SMIRKS fire on its
reactions, so the finer name wins. Ancestor/descendant hits are not false positives.

The database is JSON lines {"name", "smirks", "class"}, which Rxn-INSIGHT reads as
`$RXN_INSIGHT_DATA/final_ordered_smirks_db.json` (with `structured_mapping.json` for the
class names next to it). Writes OUT, OUT.meta.json (class order, false-positive and
first-match statistics) and OUT.fp_graph.json ({A: {B: weight}}).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

# ---- database and tables


def load_db(path: str | Path) -> list[dict]:
    """JSON lines {"name", "smirks"[, "class"]}; a missing class is read from a "<code> - ..." name."""
    out = []
    for line in Path(path).read_text("utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            out.append({"name": e["name"], "smirks": e["smirks"],
                        "class": str(e.get("class") or e["name"].split(" - ", 1)[0]).strip()})
    return out


def write_db(path: str | Path, entries: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"name": e["name"], "smirks": e["smirks"], "class": e["class"]},
                                 ensure_ascii=False) + "\n" for e in entries)


def read_table(path: str | Path):
    import pandas as pd
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype=str)


def pick_columns(df, smiles_cols: list[str], class_cols: list[str]) -> tuple[list[str], list[str]]:
    """Reaction SMILES from the first listed column present; class code per row from the
    first listed column that is present and non-empty there (e.g. tier_5,tier_4,tier_3)."""
    s = next((c for c in smiles_cols if c in df.columns), None)
    cs = [c for c in class_cols if c in df.columns]
    if s is None or not cs:
        raise ValueError(f"need one of {smiles_cols} and one of {class_cols}; columns are {list(df.columns)}")
    codes = [""] * len(df)
    for c in reversed(cs):
        for i, v in enumerate(df[c].tolist()):
            v = "" if v is None else str(v).strip()
            if v and v.lower() not in ("nan", "none"):
                codes[i] = v
    return df[s].astype(str).tolist(), codes


# ---- class hierarchy


def related(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def class_resolver(classes: set[str]):
    """code -> the class its reactions should be named as: the deepest ancestor-or-self with
    SMIRKS; the code itself when only finer classes have SMIRKS; "" when nothing is related."""
    prefixes = {".".join(c.split(".")[:n]) for c in classes for n in range(1, c.count(".") + 2)}
    memo: dict[str, str] = {}

    def resolve(code: str) -> str:
        if code not in memo:
            parts = code.split(".") if code else []
            memo[code] = next((".".join(parts[:n]) for n in range(len(parts), 0, -1)
                               if ".".join(parts[:n]) in classes), code if code in prefixes else "")
        return memo[code]
    return resolve


# ---- graphs


def graphs(entries: list[dict], hits: dict[str, list[int]], truth: list[str], weight: list[int],
           use: list[bool] | None = None) -> tuple[dict, dict]:
    """(fp, hier): fp[A][B] = weight of B reactions that A's SMIRKS fire on (A, B unrelated);
    hier[A][B] = the same for an ancestor A of B."""
    fired: dict[int, set[str]] = defaultdict(set)
    for e in entries:
        for i in hits.get(e["smirks"], ()):
            fired[i].add(e["class"])
    fp: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    hier: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i, cls in fired.items():
        b = truth[i]
        if not b or (use is not None and not use[i]):
            continue
        for a in cls:
            if not related(a, b):
                fp[a][b] += weight[i]
            elif b.startswith(a + "."):
                hier[a][b] += weight[i]
    return {a: dict(v) for a, v in fp.items()}, {a: dict(v) for a, v in hier.items()}


def merge_graphs(*gs: dict) -> dict:
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for g in gs:
        for a, row in (g or {}).items():
            for b, w in row.items():
                out[a][b] += int(w)
    return {a: dict(v) for a, v in out.items()}


# ---- ordering


def _tarjan(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Strongly connected components, iteratively (no recursion limit)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on: set[str] = set()
    sccs: list[list[str]] = []
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        on.add(root)
        calls = [(root, 0)]
        while calls:
            v, k = calls[-1]
            nbrs = adj.get(v, [])
            if k < len(nbrs):
                calls[-1] = (v, k + 1)
                w = nbrs[k]
                if w not in index:
                    index[w] = low[w] = len(index)
                    stack.append(w)
                    on.add(w)
                    calls.append((w, 0))
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            if low[v] == index[v]:
                scc = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    scc.append(w)
                    if w == v:
                        break
                sccs.append(scc)
            calls.pop()
            if calls:
                low[calls[-1][0]] = min(low[calls[-1][0]], low[v])
    return sccs


def _greedy(scc: list[str], w: dict[str, dict[str, int]]) -> list[str]:
    """Inside one component: repeatedly take the node with the largest in - out weight."""
    inside = set(scc)
    in_w: dict[str, int] = defaultdict(int)
    out_w: dict[str, int] = defaultdict(int)
    for a in scc:
        for b, x in w.get(a, {}).items():
            if b in inside:
                out_w[a] += x
                in_w[b] += x
    left, order = list(scc), []
    while left:
        best = max(left, key=lambda n: in_w[n] - out_w[n])  # first maximum: deterministic
        order.append(best)
        left.remove(best)
        for b, x in w.get(best, {}).items():
            if b in inside:
                in_w[b] -= x
        for a in left:
            out_w[a] -= w.get(a, {}).get(best, 0)
    return order


def order_classes(classes: list[str], w: dict[str, dict[str, int]]) -> list[str]:
    """`classes` reordered so that, as far as possible, B precedes A for every edge A -> B.
    Classes without edges keep their relative position at the end, in the given order."""
    rank = {c: i for i, c in enumerate(classes)}
    known = set(classes)
    adj = {a: sorted((b for b in row if b in known and b != a), key=rank.get) for a, row in w.items() if a in known}
    nodes = sorted({a for a, bs in adj.items() if bs} | {b for bs in adj.values() for b in bs}, key=rank.get)
    sccs = _tarjan(nodes, adj)
    comp = {n: k for k, scc in enumerate(sccs) for n in scc}
    deps: dict[int, set[int]] = defaultdict(set)  # comp(A) waits for comp(B)
    for a, bs in adj.items():
        for b in bs:
            if comp[a] != comp[b]:
                deps[comp[a]].add(comp[b])
    waiting = {k: len(deps[k]) for k in range(len(sccs))}
    unlocks: dict[int, set[int]] = defaultdict(set)
    for k, ds in deps.items():
        for d in ds:
            unlocks[d].add(k)
    queue = [k for k in range(len(sccs)) if waiting[k] == 0]
    done: list[int] = []
    while queue:
        queue.sort(key=lambda k: -len(unlocks[k]))  # the component more others wait for first
        k = queue.pop(0)
        done.append(k)
        for nxt in sorted(unlocks[k]):
            waiting[nxt] -= 1
            if waiting[nxt] == 0:
                queue.append(nxt)
    done += [k for k in range(len(sccs)) if k not in set(done)]  # cannot happen for a DAG
    out: list[str] = []
    for k in done:
        out += _greedy(sorted(sccs[k], key=rank.get), w) if len(sccs[k]) > 1 else sccs[k]
    seen = set(out)
    return out + [c for c in classes if c not in seen]


def fp_stats(order: list[str], fp: dict) -> dict:
    pos = {c: i for i, c in enumerate(order)}
    total = eliminated = 0
    for a, row in fp.items():
        for b, x in row.items():
            total += x
            if a in pos and b in pos and pos[b] < pos[a]:
                eliminated += x
    return {"total_fps": total, "eliminated_fps": eliminated, "remaining_fps": total - eliminated,
            "reduction_pct": round(100.0 * eliminated / total, 2) if total else 100.0}


def residual(order: list[str], fp: dict) -> dict[str, dict[str, int]]:
    """The false positives the order leaves: A before B and A fires on B's reactions."""
    pos = {c: i for i, c in enumerate(order)}
    return {a: r for a, row in fp.items() if (r := {b: x for b, x in row.items() if pos.get(a, 1 << 30) < pos.get(b, -1)})}


def arrange(entries: list[dict], class_order: list[str]) -> list[dict]:
    """Entries grouped by class, classes in `class_order`, entries of a class in their given order."""
    by: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by[e["class"]].append(e)
    return [e for c in class_order for e in by.pop(c, [])] + [e for es in by.values() for e in es]


# ---- first-match naming


def name_first(entries: list[dict], hits: dict[str, list[int]], n: int) -> list[str]:
    """The class Rxn-INSIGHT's first-match naming gives each reaction ("" = OtherReaction)."""
    named = [""] * n
    for e in entries:
        for i in hits.get(e["smirks"], ()):
            if not named[i]:
                named[i] = e["class"]
    return named


def evaluate(truth: list[str], named: list[str], weight: list[int], use: list[bool] | None = None) -> dict:
    """exact / related (ancestor or descendant) / mismatch / unmatched over reactions with a known class."""
    c = {"exact": 0, "related": 0, "mismatch": 0, "unmatched": 0}
    for i, (t, p) in enumerate(zip(truth, named)):
        if not t or (use is not None and not use[i]):
            continue
        k = "unmatched" if not p else "exact" if p == t else "related" if related(p, t) else "mismatch"
        c[k] += weight[i]
    n = sum(c.values())
    return {"n": n, **c, **{f"pct_{k}": round(100.0 * v / n, 2) if n else 0.0 for k, v in c.items()},
            "pct_correct": round(100.0 * (c["exact"] + c["related"]) / n, 2) if n else 0.0}


def order_db(entries: list[dict], rxns: list[str], truth: list[str], weight: list[int] | None = None,
             use: list[bool] | None = None, hits: dict[str, list[int]] | None = None,
             prior: dict | None = None, n_jobs: int = 8) -> tuple[list[dict], dict, dict, dict]:
    """Order `entries` with the false positives measured on `rxns` (labelled `truth`, already
    resolved to database classes; only rows with `use` count). Returns (ordered entries,
    meta, fp graph, hits)."""
    from .smirks import match
    weight = weight or [1] * len(rxns)
    missing = [e["smirks"] for e in entries if hits is None or e["smirks"] not in hits]
    hits = {**(hits or {}), **(match(rxns, missing, n_jobs) if missing else {})}
    own, hier = graphs(entries, hits, truth, weight, use)
    classes = list(dict.fromkeys(e["class"] for e in entries))
    known = set(classes)
    fp = merge_graphs(own, {a: {b: x for b, x in row.items() if b in known and not related(a, b)}
                            for a, row in (prior or {}).items() if a in known})
    order = order_classes(classes, merge_graphs(fp, hier))
    ordered = arrange(entries, order)
    named = name_first(ordered, hits, len(rxns))
    meta = {"n_classes": len(classes), "n_smirks": len(ordered), "fp_stats": fp_stats(order, own),
            "n_fp_edges": sum(len(r) for r in own.values()), "first_match": evaluate(truth, named, weight, use),
            "class_order": order}
    if prior:
        meta["fp_stats_with_prior"] = fp_stats(order, fp)
    return ordered, meta, fp, hits


def write_outputs(path: str | Path, ordered: list[dict], meta: dict, fp: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_db(path, ordered)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    path.with_suffix(".fp_graph.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", nargs="+", required=True, help="SMIRKS databases (JSON lines); their union is ordered")
    ap.add_argument("--reactions", nargs="+", required=True, help="labelled reaction tables (csv, tsv, parquet)")
    ap.add_argument("-o", "--output", required=True, type=Path)
    ap.add_argument("--smiles-col", default="reaction_smiles,SANITIZED_REACTION,reaction",
                    help="comma list; the first present column is used")
    ap.add_argument("--class-col", default="rc_code,tier_5,tier_4,tier_3",
                    help="comma list; per row the first present, non-empty column is used")
    ap.add_argument("--prior-graph", nargs="*", default=[], help="earlier .fp_graph.json files to add to the evidence")
    ap.add_argument("--sample-per-class", type=int, default=None, help="at most N reactions per class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    from .smirks import to_rxn

    entries, seen = [], set()
    for p in args.db:
        for e in load_db(p):
            if (e["class"], e["smirks"]) not in seen:
                seen.add((e["class"], e["smirks"]))
                entries.append(e)
    resolve = class_resolver({e["class"] for e in entries})
    count: dict[tuple[str, str], int] = defaultdict(int)
    for p in args.reactions:
        smiles, codes = pick_columns(read_table(p), args.smiles_col.split(","), args.class_col.split(","))
        for s, c in zip(smiles, codes):
            r, t = to_rxn(s), resolve(c)
            if r and t:
                count[(r, t)] += 1
    rows = list(count.items())
    if args.sample_per_class:
        rng, by = random.Random(args.seed), defaultdict(list)
        for row in rows:
            by[row[0][1]].append(row)
        rows = [x for v in by.values() for x in (rng.sample(v, args.sample_per_class)
                                                 if len(v) > args.sample_per_class else v)]
    rxns, truth, weight = [r for (r, _t), _n in rows], [t for (_r, t), _n in rows], [n for _k, n in rows]
    print(f"{len(entries)} SMIRKS in {len({e['class'] for e in entries})} classes; "
          f"{len(rxns)} distinct labelled reactions ({sum(weight)} rows)", flush=True)
    t0 = time.time()
    prior = merge_graphs(*(json.loads(Path(g).read_text()) for g in args.prior_graph))
    ordered, meta, fp, _hits = order_db(entries, rxns, truth, weight, prior=prior, n_jobs=args.n_jobs)
    meta.update({"databases": args.db, "reactions": args.reactions, "prior_graphs": args.prior_graph,
                 "n_reactions": len(rxns), "elapsed_s": round(time.time() - t0, 1)})
    write_outputs(args.output, ordered, meta, fp)
    print(json.dumps({k: v for k, v in meta.items() if k != "class_order"}, indent=1))


if __name__ == "__main__":
    main()
