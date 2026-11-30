"""Generalize mode: general SMIRKS for every class of a classified reaction set, written
as an ordered Rxn-INSIGHT naming database.

    agentic-rxn-generalize out/reactions.csv -o smirks/ --taxonomy out/taxonomy_expanded.json
    agentic-rxn-generalize out/reactions.csv -o smirks/ --taxonomy out/taxonomy_expanded.json \\
        --base-db final_reordered_smirks_db.json --prior-graph final_reordered_smirks_db.fp_graph.json

Input: reaction SMILES with a class code each (the reactions.csv of `agentic-rxn-classify`:
columns reaction_smiles and rc_code). A class with SMIRKS is a structural class: "cond:"
lines (conditions, which a SMIRKS cannot see) are rolled up into their parent.

Per class (one agent, one Flash call per attempt, classes in parallel):
1. Templates: the exact radius-0/radius-1 template of each training reaction (heresi), the
   most frequent ones until they cover 90 % of the class (10 to 50), with the shortest
   reaction per template.
2. The model writes general SMIRKS; RDKit applies them to up to 100 training reactions of
   the class with Rxn-INSIGHT's matching. Below the threshold, the model gets its answer
   back with the coverage per SMIRKS, the reactions it misses, their exact templates and
   what each SMIRKS made instead, and tries again (up to 3 attempts; the best is kept).
Then for the whole database:
3. Every SMIRKS is run on every reaction (all cores). SMIRKS that reproduce none of their
   own class's training reactions are dropped.
4. Ordering for first-match naming (see `order.py`) on the training reactions.
5. Refinement: a class whose SMIRKS still steal reactions of a class placed after it (the
   false positives ordering cannot remove) is sent back to the model with those reactions
   and the other class's SMIRKS. A refinement is kept only if it keeps >= 80 % of the
   reactions the class reproduced and steals fewer; then the database is reordered.
6. First-match evaluation on the held-out reactions (20 % per class, never shown to the model).

With --base-db (an existing ordered database, e.g. the 4,964 USPTO SMIRKS), a class that
the base SMIRKS already name for >= 80 % of its reactions keeps them; otherwise the model
writes SMIRKS for the reactions they miss, and these are added to the class. --prior-graph
adds the base database's false-positive graph to the ordering evidence.

Writes to OUTDIR: final_ordered_smirks_db.json (+ .meta.json, .fp_graph.json) and
structured_mapping.json, which Rxn-INSIGHT reads from $RXN_INSIGHT_DATA; classes.csv;
generalize.jsonl (every attempt and refinement with the model's reasoning); calls.jsonl;
summary.json; checkpoint.json, templates.json and match_cache.json for resuming.
Exit status: 0 finished (complete or budget reached), 4 API error (run again to resume).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from . import order as od
from .smirks import Compiled, check, exact_template, match, outcome, parse, require_heresi, templates, to_rxn
from .taxonomy import code_key, load_taxonomy, path_names

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING = "MEDIUM"
DB_NAME = "final_ordered_smirks_db.json"  # the file name Rxn-INSIGHT looks for in $RXN_INSIGHT_DATA

SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "smirks": {"type": "array", "items": {"type": "string"}}},
    "required": ["reasoning", "smirks"],
    "additionalProperties": False,
}


def _prompt(name: str) -> str:
    return resources.files("agentic_reaction_classifier.prompts").joinpath(name).read_text("utf-8").strip()


# ---- classes and data


def smirks_class(code: str, flat: dict[str, str], max_level: int | None = None) -> str:
    """The structural class of `code`: "cond:" lines rolled up into their parent, cut at `max_level`."""
    parts = code.split(".")
    if max_level:
        parts = parts[:max(2, max_level)]
    while len(parts) > 2 and flat.get(".".join(parts), "").lower().startswith("cond:"):
        parts.pop()
    return ".".join(parts)


def display_name(code: str, flat: dict[str, str]) -> str:
    """'<code> - <level 2 name>: ...: <name>', the naming of the earlier SMIRKS databases."""
    return f"{code} - {': '.join(path_names(code, flat)[1:])}"


def _h(seed: int, s: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}\0{s}".encode(), digest_size=8).digest(), "big")


@dataclass
class Data:
    rxns: list[str]       # distinct reactants>>products
    weight: list[int]     # input rows per reaction
    unit: list[str]       # SMIRKS class
    train: list[bool]     # False: held out (never shown to the model)
    template: list[str | None]  # from a template column of the input, else filled lazily


def prepare(reactions: list[str], codes: list[str], flat: dict[str, str], max_level: int | None = None,
            test_frac: float = 0.2, seed: int = 0, tpls: list[str | None] | None = None) -> Data:
    """Distinct reactions with their (majority) class; a per-class split by a seeded hash."""
    by: dict[str, Counter] = defaultdict(Counter)
    tpl: dict[str, str] = {}
    for k, (r, c) in enumerate(zip(reactions, codes)):
        r, c = to_rxn(r), str(c or "").strip()
        if r and c and c.lower() not in ("nan", "none"):
            by[r][smirks_class(c, flat, max_level)] += 1
            if tpls is not None and tpls[k] and str(tpls[k]) != "nan":
                tpl.setdefault(r, str(tpls[k]))
    rxns = list(by)
    unit = [by[r].most_common(1)[0][0] for r in rxns]
    members: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(unit):
        members[u].append(i)
    train = [True] * len(rxns)
    for idx in members.values():
        idx.sort(key=lambda i: _h(seed, rxns[i]))
        for i in idx[len(idx) - int(len(idx) * test_frac):] if test_frac > 0 else []:
            train[i] = False
    return Data(rxns, [sum(by[r].values()) for r in rxns], unit, train, [tpl.get(r) for r in rxns])


def _wanted(code: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return True
    return any(code == p or (p.endswith("*") and code.startswith(p.rstrip("*").rstrip(".") + ".")) for p in patterns)


def screen(idx: list[int], data: Data, min_cov: float = 0.9, start: int = 10, max_n: int = 50):
    """Most frequent exact templates until they cover `min_cov` of `idx` (10, 20, 40, 50),
    with their share and the shortest reaction per template."""
    counts: Counter = Counter()
    for i in idx:
        if data.template[i]:
            counts[data.template[i]] += data.weight[i]
    total = sum(counts.values())
    if not total:
        return [], []
    n = start
    while True:
        top = counts.most_common(n)
        if sum(c for _t, c in top) / total >= min_cov or n >= max_n:
            break
        n = min(2 * n, max_n)
    shortest: dict[str, str] = {}
    for i in idx:
        t = data.template[i]
        if t and (t not in shortest or len(data.rxns[i]) < len(shortest[t])):
            shortest[t] = data.rxns[i]
    return [(t, c / total) for t, c in top], [shortest[t] for t, _c in top]


# ---- prompts


def render_generalize(name: str, tpls: list[tuple[str, float]], examples: list[str],
                      existing: list[str] | None = None) -> str:
    parts = ["Generalize the following reaction templates into one or more SMIRKS.", "",
             f"Reaction class: {name}", "",
             "Templates (exact templates of this class, most frequent first; share of its reactions in brackets):"]
    parts += [f"{k}. [{share:.0%}] {t}" for k, (t, share) in enumerate(tpls, 1)]
    parts += ["", "Example reactions (one per template, same numbering):"]
    parts += [f"{k}. {r}" for k, r in enumerate(examples, 1)]
    if existing:
        parts += ["", "This class already has the SMIRKS below, which cover its other reactions. Write SMIRKS "
                      "for the reactions above, which these miss; do not repeat them.", "Existing SMIRKS:"]
        parts += [f"- {s}" for s in existing]
    return "\n".join(parts)


def _expected(rxn: str) -> str:
    return rxn.split(">>", 1)[1]


def render_feedback(smirks: list[str], report: dict, val: list[str], threshold: float) -> str:
    n = len(val)
    lines = ["", "", "<previous_answer>"] + [f"{k}. {s}" for k, s in enumerate(smirks, 1)] + ["</previous_answer>",
             "<validation>", f"Tested on {n} reactions of this class (target: {threshold:.0%} reproduced)."]
    for k, p in enumerate(report["per"], 1):
        lines.append(f"SMIRKS {k}: rejected: {p['error']}." if p["error"] else
                     f"SMIRKS {k}: reproduces {p['n']} ({p['n'] / max(1, n):.0%}).")
    lines.append(f"Together: {len(report['covered'])} of {n} ({report['coverage']:.0%}).")
    missed = [i for i in range(n) if i not in set(report["covered"])][:5]
    if missed:
        lines.append("Reactions no SMIRKS reproduces, with their exact template:")
        compiled = [(k, Compiled(p["smirks"])) for k, p in enumerate(report["per"], 1) if not p["error"]]
        for m, i in enumerate(missed, 1):
            lines += [f"{m}. reaction: {val[i]}", f"   template: {exact_template(val[i]) or '(none)'}"]
            parsed = parse(val[i])
            notes = []
            for k, c in compiled:
                ok, made = outcome(parsed, c) if parsed is not None else (False, [])
                notes.append(f"SMIRKS {k} matched but made {' or '.join(made[:2])} instead of {_expected(val[i])}"
                             if made else f"SMIRKS {k} does not match")
            if notes:
                lines.append("   " + "; ".join(notes) + ".")
    lines += ["</validation>",
              f"Fix the SMIRKS so that together they reproduce at least {threshold:.0%} of these reactions. Common "
              "causes: a wrong H count or degree on a product atom, a missing map number, two reactant templates for "
              "what is one molecule (or one template for two), over-specific context atoms. Return the complete list."]
    return "\n".join(lines)


def render_refine(name: str, smirks: list[str], keep: list[str], fps: list[tuple[str, str, list[str], list[str]]]) -> str:
    parts = ["Refine the SMIRKS for this reaction class to eliminate false positives.", "",
             f"Reaction class: {name}", "", "Current SMIRKS:"]
    parts += [f"  {k}. {s}" for k, s in enumerate(smirks, 1)]
    parts += ["", "Training examples that MUST still be covered:"] + [f"  {k}. {r}" for k, r in enumerate(keep, 1)]
    parts += ["", "FALSE POSITIVE examples (reactions from OTHER classes that incorrectly matched):"]
    for code, cname, rxns, theirs in fps:
        parts.append(f"  From class {cname}" + (f"; its SMIRKS: {' ; '.join(theirs)}" if theirs else ""))
        parts += [f"    - {r}" for r in rxns]
    parts += ["", "Produce refined SMIRKS that cover the training examples but do NOT match the false positive "
                  "examples. If impossible to eliminate all FPs without dropping recall below 80%, prioritize recall."]
    return "\n".join(parts)


# ---- scoring


def score(smirks: list[str], parsed: list) -> dict:
    """Per SMIRKS: error or number of reactions reproduced; together: covered indices and coverage."""
    per, covered = [], set()
    for s in smirks:
        err = check(s)
        c = None if err else Compiled(s)
        hit = [] if c is None else [k for k, p in enumerate(parsed) if outcome(p, c)[0]]
        per.append({"smirks": s, "error": err, "n": len(hit)})
        covered |= set(hit)
    return {"per": per, "covered": sorted(covered), "coverage": len(covered) / len(parsed) if parsed else 0.0}


def _answer(text: str) -> tuple[list[str], str] | None:
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(d, dict) or not isinstance(d.get("smirks"), list):
        return None
    sm = list(dict.fromkeys(s.strip() for s in d["smirks"] if isinstance(s, str) and s.strip()))
    return sm, str(d.get("reasoning", ""))


# ---- the run


class _Run:
    def __init__(self, data: Data, flat: dict[str, str], llm, outdir: Path, fingerprint: str, budget: float | None,
                 log) -> None:
        self.data, self.flat, self.llm, self.outdir, self.fingerprint = data, flat, llm, outdir, fingerprint
        self.budget, self.log = budget, log
        self.lock = threading.Lock()
        self.reserved = 0.0
        self.api_errors = 0
        self.state = {"classes": {}, "refined": {}, "refine_count": {}, "refine_log": [], "calls": []}

    # checkpoint
    def load(self) -> None:
        p = self.outdir / "checkpoint.json"
        if p.exists():
            st = json.loads(p.read_text())
            if st.get("fingerprint") != self.fingerprint:
                raise ValueError(f"{p} belongs to different inputs or settings; move it away to start over")
            self.state.update({k: st[k] for k in self.state if k in st})
            self.llm.records = list(self.state["calls"])

    def save(self) -> None:
        with self.lock:
            self.state["calls"] = list(self.llm.records)
            tmp = self.outdir / "checkpoint.tmp"
            tmp.write_text(json.dumps({"fingerprint": self.fingerprint, **self.state}))
            tmp.replace(self.outdir / "checkpoint.json")

    # budget: calls in flight reserve their estimated cost
    def spent(self) -> float:
        return sum(r.get("cost_usd") or 0.0 for r in self.llm.records)

    def reserve(self) -> float | None:
        with self.lock:
            if self.api_errors >= 5:
                return None
            recent = [r.get("cost_usd") or 0.0 for r in self.llm.records if r.get("kind") == "generate"][-20:]
            est = 1.5 * max(0.02, sum(recent) / len(recent)) if recent else 0.1
            if self.budget is not None and self.spent() + self.reserved + est > self.budget:
                return None
            self.reserved += est
            return est

    def release(self, est: float, rec: dict) -> None:
        with self.lock:
            self.reserved -= est
            self.api_errors = self.api_errors + 1 if rec.get("error") else 0

    def call(self, system: str, user: str, label: str) -> tuple[tuple[list[str], str] | None, str | None]:
        """(answer, problem): problem is "budget", "api_error: ..." or "unparseable"."""
        est = self.reserve()
        if est is None:
            return None, "budget" if self.api_errors < 5 else "api_error: stopped after 5 failed calls"
        text, rec = self.llm.generate_json(system, user, SCHEMA, label=label)
        self.release(est, rec)
        if rec.get("error"):
            return None, f"api_error: {rec['error']}"
        ans = _answer(text)
        return (ans, None) if ans else (None, "unparseable")


def _sample(idx: list[int], n: int, key: str) -> list[int]:
    return idx if len(idx) <= n else random.Random(key).sample(idx, n)


def _generalize_class(run: _Run, code: str, idx: list[int], existing: list[str], source: str, cfg: dict) -> dict:
    d = run.data
    rec = {"code": code, "name": display_name(code, run.flat), "source": source, "n_train_used": len(idx),
           "status": "", "smirks": [], "coverage": 0.0, "valid": False, "attempts": [], "note": ""}
    tpls, examples = screen(_sample(idx, cfg["template_sample"], f"{code}:t"), d)
    pairs = [(d.rxns[i], parse(d.rxns[i])) for i in _sample(idx, cfg["val_size"], f"{code}:v")]
    val, parsed = [r for r, p in pairs if p is not None], [p for _r, p in pairs if p is not None]
    if not tpls or not parsed:
        rec["status"] = "no_templates" if not tpls else "unnameable"  # e.g. every reaction has > 4 reactants
        return rec
    base_user = render_generalize(rec["name"], tpls, examples, existing)
    rec["n_templates"], rec["template_coverage"] = len(tpls), round(sum(s for _t, s in tpls), 3)
    user, best = base_user, None
    for attempt in range(1, cfg["max_attempts"] + 1):
        ans, problem = run.call(cfg["system"], user, f"generalize {code} #{attempt}")
        if problem in ("budget",) or (problem or "").startswith("api_error"):
            rec["status"], rec["note"] = ("budget" if problem == "budget" else "api_error"), problem
            break
        if ans is None:
            rec["attempts"].append({"smirks": [], "coverage": 0.0, "note": problem})
            continue
        smirks, reasoning = ans
        rep = score(smirks, parsed)
        rec["attempts"].append({"smirks": smirks, "coverage": round(rep["coverage"], 3), "reasoning": reasoning,
                                "errors": {p["smirks"]: p["error"] for p in rep["per"] if p["error"]}})
        ok = [p["smirks"] for p in rep["per"] if not p["error"]]
        if ok and (best is None or rep["coverage"] > best[1]):
            best = (ok, rep["coverage"])
        if rep["coverage"] >= cfg["threshold"]:
            break
        user = base_user + render_feedback(smirks, rep, val, cfg["threshold"])
    if best:
        rec["smirks"], rec["coverage"] = best[0], round(best[1], 3)
        rec["valid"] = best[1] >= cfg["threshold"]
        rec["status"] = "done"
    elif not rec["status"]:
        rec["status"] = "failed"
    return rec


def _refine_class(run: _Run, code: str, smirks: list[str], keep: list[int], fps: dict[str, list[int]],
                  entries_by_class: dict[str, list[str]], cfg: dict) -> dict:
    d = run.data
    rec = {"code": code, "before": smirks, "after": None, "accepted": False, "attempts": [], "note": ""}
    keep_set = _sample(keep, 300, f"{code}:k")
    keep_parsed = [p for p in (parse(d.rxns[i]) for i in keep_set) if p is not None]
    fp_all = [i for b in fps for i in fps[b]]
    fp_parsed = [p for p in (parse(d.rxns[i]) for i in _sample(fp_all, 500, f"{code}:f")) if p is not None]
    shown = []
    for b in sorted(fps, key=lambda b: -len(fps[b]))[:8]:
        rx = [d.rxns[i] for i in fps[b][:5]]
        shown.append((b, display_name(b, run.flat), rx, entries_by_class.get(b, [])[:2]))
        if sum(len(s[2]) for s in shown) >= 20:
            break
    user = base = render_refine(display_name(code, run.flat), smirks,
                                [d.rxns[i] for i in _sample(keep, 10, f"{code}:e")], shown)
    rec["fp_before"] = len(fp_parsed)
    for attempt in range(1, cfg["refine_attempts"] + 1):
        ans, problem = run.call(cfg["refine_system"], user, f"refine {code} #{attempt}")
        if ans is None:
            rec["note"] = problem
            if problem != "unparseable":
                break
            continue
        new, reasoning = ans
        new = [s for s in new if check(s) is None]
        tp = score(new, keep_parsed)["coverage"] if new else 0.0
        fp = len(score(new, fp_parsed)["covered"]) if new else len(fp_parsed)
        rec["attempts"].append({"smirks": new, "kept": round(tp, 3), "fp": fp, "reasoning": reasoning})
        if new and tp >= cfg["tp_keep"] and fp < len(fp_parsed):
            rec.update(after=new, accepted=True, kept=round(tp, 3), fp_after=fp)
            break
        user = base + (f"\n\nYour previous refinement:\n" + "\n".join(f"  {k}. {s}" for k, s in enumerate(new, 1))
                       + f"\nIt kept {tp:.0%} of the reactions this class reproduced (at least {cfg['tp_keep']:.0%} "
                         f"needed) and still fired on {fp} of the {len(fp_parsed)} false positives. Try again.")
    return rec


def _fingerprint(data: Data, base: list[dict], settings: tuple) -> str:
    h = hashlib.sha256(json.dumps(settings).encode())
    for part in (_prompt("generalize.md"), _prompt("refine.md")):
        h.update(part.encode())
    for r, u, t in zip(data.rxns, data.unit, data.train):
        h.update(f"{r}\t{u}\t{int(t)}\n".encode())
    h.update(json.dumps([(e["class"], e["smirks"]) for e in base]).encode())
    return h.hexdigest()


def _rxn_digest(rxns: list[str]) -> str:
    return hashlib.sha256("\n".join(rxns).encode()).hexdigest()


def generalize(reactions: list[str], codes: list[str], outdir: str | Path,
               taxonomy: dict[str, str] | str | Path | None = None, base_db: str | Path | list[dict] | None = None,
               prior_graph: dict | str | Path | None = None, classes: list[str] | None = None,
               templates_given: list[str | None] | None = None, max_level: int | None = None,
               min_reactions: int = 5, test_frac: float = 0.2, seed: int = 0, model: str = DEFAULT_MODEL,
               thinking_level: str = DEFAULT_THINKING, parallel: int = 8, max_attempts: int = 3,
               threshold: float = 0.75, val_size: int = 100, template_sample: int = 300, refine_rounds: int = 1,
               refine_min_fp: int = 3, refine_attempts: int = 2, tp_keep: float = 0.8, base_recall: float = 0.8,
               budget_usd: float | None = None, n_jobs: int = 8, limit_classes: int | None = None,
               api_key: str | None = None, llm=None, verbose: bool = True) -> dict:
    """Generalize the classes of `reactions` (labelled with `codes`) into an ordered SMIRKS
    database in `outdir`. Returns the summary (also written to summary.json)."""
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    flat = dict(taxonomy) if isinstance(taxonomy, dict) else load_taxonomy(taxonomy)
    data = prepare(reactions, codes, flat, max_level, test_frac, seed, templates_given)
    base = (list(base_db) if isinstance(base_db, list) else od.load_db(base_db)) if base_db else []
    prior = prior_graph if isinstance(prior_graph, dict) or prior_graph is None else json.loads(Path(prior_graph).read_text())
    if llm is None:
        from .llm import make_client
        llm = make_client(model, thinking_level, api_key)
    cfg = {"system": _prompt("generalize.md"), "refine_system": _prompt("refine.md"), "max_attempts": max_attempts,
           "threshold": threshold, "val_size": val_size, "template_sample": template_sample,
           "refine_attempts": refine_attempts, "tp_keep": tp_keep}
    settings = (model, thinking_level, max_level, min_reactions, test_frac, seed, threshold, max_attempts, val_size,
                template_sample, base_recall)
    run = _Run(data, flat, llm, out, _fingerprint(data, base, settings), budget_usd, log)
    run.load()
    n = len(data.rxns)
    members: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(data.unit):
        if data.train[i]:
            members[u].append(i)
    log(f"{len(reactions)} rows -> {n} distinct reactions in {len(set(data.unit))} SMIRKS classes "
        f"({sum(data.train)} train / {n - sum(data.train)} held out); base database: {len(base)} SMIRKS", flush=True)

    # match cache: SMIRKS -> indices of the reactions it reproduces
    cache_path, digest = out / "match_cache.json", _rxn_digest(data.rxns)
    hits: dict[str, list[int]] = {}
    if cache_path.exists():
        c = json.loads(cache_path.read_text())
        hits = c["hits"] if c.get("digest") == digest else {}

    def run_match(smirks: list[str], what: str) -> None:
        todo = [s for s in dict.fromkeys(smirks) if s not in hits]
        if todo:
            t = time.time()
            hits.update(match(data.rxns, todo, n_jobs))
            cache_path.write_text(json.dumps({"digest": digest, "hits": hits}))
            log(f"matched {len(todo)} {what} SMIRKS x {n} reactions in {time.time() - t:.0f}s", flush=True)

    # which classes the model works on
    run_match([e["smirks"] for e in base], "base")
    base_classes = {e["class"] for e in base}
    base_by_class: dict[str, list[str]] = defaultdict(list)
    for e in base:
        base_by_class[e["class"]].append(e["smirks"])
    covered_by_base: dict[int, set[str]] = defaultdict(set)
    for e in base:
        for i in hits.get(e["smirks"], ()):
            covered_by_base[i].add(e["class"])
    plan: list[tuple[str, list[int], str]] = []
    kept = 0
    for u in sorted(members, key=lambda u: (-sum(data.weight[i] for i in members[u]), code_key(u))):
        idx = members[u]
        if len(idx) < min_reactions or not _wanted(u, classes):
            continue
        missed = [i for i in idx if not any(od.related(b, u) for b in covered_by_base.get(i, ()))]
        if base and sum(data.weight[i] for i in missed) <= (1 - base_recall) * sum(data.weight[i] for i in idx):
            kept += 1
            continue
        if len(missed) < min_reactions:
            kept += 1
            continue
        plan.append((u, missed, "extend" if u in base_classes else "new"))
    if limit_classes:
        plan = plan[:limit_classes]
    todo = [p for p in plan if run.state["classes"].get(p[0], {}).get("status") not in ("done", "failed", "no_templates", "unnameable")]
    log(f"{len(plan)} classes to generalize ({len(plan) - len(todo)} done earlier), {kept} named well enough by the base",
        flush=True)

    # exact templates for the reactions the screens look at
    tpath = out / "templates.json"
    tcache = json.loads(tpath.read_text()) if tpath.exists() else {}
    need = sorted({i for u, idx, _s in todo for i in _sample(idx, template_sample, f"{u}:t")
                   if data.template[i] is None and data.rxns[i] not in tcache})
    if need:
        require_heresi("exact templates (or pass a template column)")
        t = time.time()
        tcache.update(zip((data.rxns[i] for i in need), templates([data.rxns[i] for i in need], n_jobs)))
        tpath.write_text(json.dumps(tcache))
        log(f"exact templates for {len(need)} reactions in {time.time() - t:.0f}s", flush=True)
    for i, r in enumerate(data.rxns):
        if data.template[i] is None:
            data.template[i] = tcache.get(r)

    # 1-2: one agent per class
    status = "complete"
    if todo:
        t = time.time()
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            futs = [ex.submit(_generalize_class, run, u, idx, base_by_class.get(u, []), src, cfg)
                    for u, idx, src in todo]
            saved = time.time()
            for k, f in enumerate(futs, 1):
                rec = f.result()
                run.state["classes"][rec["code"]] = rec
                if k == len(futs) or time.time() - saved > 20:
                    run.save()
                    saved = time.time()
                log(f"  [{k}/{len(todo)}] {rec['code']}: {rec['status']}, {len(rec['smirks'])} SMIRKS, coverage "
                    f"{rec['coverage']:.0%} in {len(rec['attempts'])} attempts (total ${run.spent():.2f})", flush=True)
        log(f"generalized {len(todo)} classes in {time.time() - t:.0f}s", flush=True)
    recs = run.state["classes"]
    if any(r["status"] == "api_error" for r in recs.values()):
        status = "error"
    elif any(r["status"] == "budget" for r in recs.values()):
        status = "budget"

    # 3-5: match, prune, order, refine
    planned = {u for u, _i, _s in plan}

    def new_smirks(code: str) -> list[str]:
        return run.state["refined"].get(code) or recs.get(code, {}).get("smirks", [])

    base_name = {e["class"]: e["name"] for e in base}

    def build() -> list[dict]:
        entries = list(base)
        for code in sorted(recs, key=code_key):  # every class generalized so far, in this run or earlier ones
            have = set(base_by_class.get(code, []))
            name = base_name.get(code) or display_name(code, flat)
            entries += [{"name": name, "smirks": s, "class": code} for s in new_smirks(code) if s not in have]
        run_match([e["smirks"] for e in entries], "new")
        fresh = {e["smirks"] for e in entries} - {e["smirks"] for e in base}
        # a new SMIRKS that reproduces none of its own class's training reactions only adds false positives
        return [e for e in entries if e["smirks"] not in fresh
                or any(data.train[i] and data.unit[i] == e["class"] for i in hits.get(e["smirks"], ()))]

    def ordered_db(entries: list[dict]):
        resolve = od.class_resolver({e["class"] for e in entries})
        truth = [resolve(u) for u in data.unit]
        ordered, meta, fp, _h = od.order_db(entries, data.rxns, truth, data.weight, data.train, hits, prior, n_jobs)
        return ordered, meta, fp, truth

    entries = build()
    ordered, meta, fp, truth = ordered_db(entries)
    log(f"ordered {len(ordered)} SMIRKS in {meta['n_classes']} classes; false positives removed by the order: "
        f"{meta['fp_stats']['reduction_pct']}%; train first-match correct {meta['first_match']['pct_correct']}%",
        flush=True)
    refine_count = run.state["refine_count"]
    for rnd in range(refine_rounds):
        if status == "error":
            break
        res = od.residual(meta["class_order"], fp)
        smirks_of: dict[str, list[str]] = defaultdict(list)
        for e in ordered:
            smirks_of[e["class"]].append(e["smirks"])
        jobs = []
        for c in sorted(res, key=lambda c: -sum(res[c].values())):
            if recs.get(c, {}).get("source") != "new" or refine_count.get(c, 0) > rnd or not smirks_of.get(c):
                continue  # only classes this tool wrote alone, each at most `refine_rounds` times
            fired = {i for s in smirks_of[c] for i in hits.get(s, ())}
            keep = [i for i in members.get(c, []) if i in fired]
            fps = {b: [i for i in sorted(fired) if data.train[i] and truth[i] == b] for b in res[c]}
            fps = {b: v for b, v in fps.items() if v}
            if keep and sum(data.weight[i] for v in fps.values() for i in v) >= refine_min_fp:
                jobs.append((c, smirks_of[c], keep, fps))
        if not jobs:
            break
        log(f"refinement round {rnd + 1}: {len(jobs)} classes with false positives ordering cannot remove", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            futs = [ex.submit(_refine_class, run, c, sm, keep, fps, smirks_of, cfg) for c, sm, keep, fps in jobs]
            for f in futs:
                rec = f.result()
                refine_count[rec["code"]] = refine_count.get(rec["code"], 0) + 1
                if rec["accepted"]:
                    run.state["refined"][rec["code"]] = rec["after"]
                run.state["refine_log"].append({"round": rnd + 1, **rec})
                run.save()
                if (rec["note"] or "").startswith("api_error"):
                    status = "error"
                elif rec["note"] == "budget" and status == "complete":
                    status = "budget"
        log(f"  {sum(r['accepted'] for r in run.state['refine_log'] if r['round'] == rnd + 1)} refinements kept "
            f"(total ${run.spent():.2f})", flush=True)
        entries = build()
        ordered, meta, fp, truth = ordered_db(entries)
        log(f"reordered: false positives removed by the order {meta['fp_stats']['reduction_pct']}%, remaining "
            f"{meta['fp_stats']['remaining_fps']}; train first-match correct {meta['first_match']['pct_correct']}%",
            flush=True)

    # 6: held-out evaluation and outputs
    named = od.name_first(ordered, hits, n)
    meta["first_match_train"] = meta.pop("first_match")
    meta["first_match_test"] = od.evaluate(truth, named, data.weight, [not t for t in data.train])
    od.write_outputs(out / DB_NAME, ordered, meta, fp)
    (out / "structured_mapping.json").write_text(json.dumps({c: flat[c] for c in sorted(flat, key=code_key)},
                                                            indent=1, ensure_ascii=False))
    _write_classes(out / "classes.csv", ordered, data, truth, named, hits, recs, run.state, flat, base_classes)
    with (out / "generalize.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs.values())
        fh.writelines(json.dumps({"refine": True, **r}, ensure_ascii=False) + "\n" for r in run.state["refine_log"])
    with (out / "calls.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in llm.records)
    run.save()
    summary = {
        "status": status, "n_rows": len(reactions), "n_reactions": n, "n_train": sum(data.train),
        "n_test": n - sum(data.train), "n_smirks_classes": len(set(data.unit)), "classes_planned": len(plan),
        "classes_kept_from_base": kept,
        "class_status": dict(Counter(recs[u]["status"] for u in planned if u in recs)),
        "classes_valid": sum(1 for u in planned if recs.get(u, {}).get("valid")),
        "refinements_kept": len(run.state["refined"]), "db_smirks": len(ordered), "db_classes": meta["n_classes"],
        "fp_stats": meta["fp_stats"], **({"fp_stats_with_prior": meta["fp_stats_with_prior"]} if prior else {}),
        "first_match_train": meta["first_match_train"],
        "first_match_test": meta["first_match_test"], "cost_usd": round(run.spent(), 4),
        "calls": sum(r.get("kind") == "generate" for r in llm.records), "wall_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _write_classes(path: Path, ordered, data: Data, truth, named, hits, recs, state, flat, base_classes) -> None:
    """Per database class: where its SMIRKS come from, recall and first-match precision on held-out reactions."""
    smirks_of: dict[str, list[str]] = defaultdict(list)
    for e in ordered:
        smirks_of[e["class"]].append(e["smirks"])
    stats: dict[str, Counter] = defaultdict(Counter)
    for i, (t, p) in enumerate(zip(truth, named)):
        part = "train" if data.train[i] else "test"
        if t:
            stats[t][f"n_{part}"] += data.weight[i]
            stats[t][f"named_{part}"] += data.weight[i] * (p == t)
        if p:
            stats[p][f"pred_{part}"] += data.weight[i]
    for c, sm in smirks_of.items():
        fired = {i for s in sm for i in hits.get(s, ())}
        for i in fired:
            if truth[i] == c:
                stats[c]["recall_" + ("train" if data.train[i] else "test")] += data.weight[i]
    pos = {c: k for k, c in enumerate(dict.fromkeys(e["class"] for e in ordered))}
    cols = ["position", "code", "name", "source", "n_smirks", "n_train", "n_test", "own_recall_test",
            "first_match_recall_test", "first_match_precision_test", "val_coverage", "attempts", "refined", "status"]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for c in sorted(pos, key=pos.get):
            s, r = stats[c], recs.get(c, {})
            ratio = lambda a, b: round(a / b, 3) if b else ""  # noqa: E731
            w.writerow([pos[c], c, flat.get(c, ""), r.get("source") or ("base" if c in base_classes else ""),
                        len(smirks_of[c]), s["n_train"], s["n_test"], ratio(s["recall_test"], s["n_test"]),
                        ratio(s["named_test"], s["n_test"]), ratio(s["named_test"], s["pred_test"]),
                        r.get("coverage", ""), len(r.get("attempts", [])), int(c in state["refined"]),
                        r.get("status", "")])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="classified reactions (csv, tsv, parquet)")
    ap.add_argument("-o", "--outdir", type=Path, required=True)
    ap.add_argument("--smiles-col", default="reaction_smiles,SANITIZED_REACTION,reaction",
                    help="comma list; the first present column is used")
    ap.add_argument("--class-col", default="rc_code,tier_5,tier_4,tier_3",
                    help="comma list; per row the first present, non-empty column is used")
    ap.add_argument("--template-col", default=None, help="exact templates given with the input (default: heresi)")
    ap.add_argument("--taxonomy", default=None, help="code -> name JSON (taxonomy_expanded.json of the classify run)")
    ap.add_argument("--base-db", default=None, help="existing SMIRKS database (JSON lines) to extend")
    ap.add_argument("--prior-graph", default=None, help="the base database's .fp_graph.json")
    ap.add_argument("--classes", nargs="*", default=None, help="only these classes; '1.3.*' = everything under 1.3")
    ap.add_argument("--limit-classes", type=int, default=None, help="only the N largest classes")
    ap.add_argument("--max-level", type=int, default=None, help="cut class codes at this level (default: no cut)")
    ap.add_argument("--min-reactions", type=int, default=5, help="distinct training reactions a class needs")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--thinking", default=DEFAULT_THINKING, choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"],
                    help="Gemini thinking level, or the effort of a claude-* model (which also takes XHIGH, MAX)")
    ap.add_argument("--parallel", type=int, default=8, help="classes worked on at the same time")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.75, help="share of validation reactions to reproduce")
    ap.add_argument("--refine-rounds", type=int, default=1)
    ap.add_argument("--refine-min-fp", type=int, default=3)
    ap.add_argument("--base-recall", type=float, default=0.8, help="keep the base SMIRKS of a class above this recall")
    ap.add_argument("--budget-usd", type=float, default=None)
    ap.add_argument("--n-jobs", type=int, default=8, help="processes for templates and matching")
    args = ap.parse_args()

    df = od.read_table(args.input)
    smiles, codes = od.pick_columns(df, args.smiles_col.split(","), args.class_col.split(","))
    tpls = df[args.template_col].tolist() if args.template_col else None
    summary = generalize(smiles, codes, args.outdir, args.taxonomy, args.base_db, args.prior_graph, args.classes,
                         tpls, args.max_level, args.min_reactions, args.test_frac, args.seed, args.model,
                         args.thinking, args.parallel, args.max_attempts, args.threshold,
                         refine_rounds=args.refine_rounds, refine_min_fp=args.refine_min_fp,
                         base_recall=args.base_recall, budget_usd=args.budget_usd, n_jobs=args.n_jobs,
                         limit_classes=args.limit_classes)
    print(json.dumps(summary, indent=1))
    sys.exit(4 if summary["status"] == "error" else 0)


if __name__ == "__main__":
    main()
