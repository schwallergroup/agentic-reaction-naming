"""Rule writing: confirmation rules (SMIRKS and ring SMARTS) for one reaction class at a time,
tuned for checking a classifier's label rather than for first-match naming.

    agentic-rxn-rules spec.json -o rules/ [--budget-usd 20]

The design ("D2") came out of a comparison of designs on held-out reactions of 23 classes,
then 50 more (see the README):
- LOW thinking; the prompt shows the class's most frequent exact templates, built from
  single-centre training reactions when those are known;
- feedback on *centre* coverage (the rule's own change is in the record; other changes
  elsewhere are allowed), so records that hide a second step do not count against a rule;
- false-positive feedback: background reactions of other classes the rules fire on, shown to
  the model (a fire counts when its label lies outside the class's level-1 branch; fires that
  pile up in one other class are taken as a taxonomy duplicate and not counted);
- ring-forming classes (most training reactions close a ring) also get ring SMARTS rules;
- rules whose estimated precision is below `min_prec` are dropped.

Precision is estimated from a labelled background sample of the corpus: TP = the rule's
centre coverage on the class's validation reactions x the class size; FP = its fires on the
background labelled with another class, scaled to the corpus size. Labels are noisy and
taxonomies hold duplicates, so treat these numbers as floors and review false positives by hand.

Reactions must carry atom maps (`reactants>>products`; agents are dropped).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .centre import RING_PREFIX, forms_ring, match, match_rings, match_rules
from .generalize import SCHEMA, _answer, render_feedback
from .smirks import check

MAP = re.compile(r":\d+\]")

D2 = {
    "thinking": "LOW",
    "attempts": 3,         # SMIRKS attempts per class (feedback between them)
    "threshold": 0.75,     # stop when this share of validation reactions is covered without false positives
    "n_tpl": 50,           # exact templates shown
    "ring": True,          # ring-forming classes also get ring SMARTS rules
    "ring_frac": 0.5,      # share of training reactions that must close a ring
    "ring_attempts": 3,
    "min_prec": 0.5,       # drop rules below this estimated precision
    "fp_level": 1,         # a background fire is a false positive when its label is outside this level of the class
    "dup_filter": True,    # fires piling up in one other class count as a taxonomy duplicate, not as false positives
}

CENTRE_NOTE = ("\n\nNOTE: some recorded reactions also contain a second, unrelated change elsewhere (e.g. an ester "
               "hydrolysed in the same step). Write the SMIRKS for this class's change only; a reaction counts as "
               "reproduced when the atoms your SMIRKS maps end up as recorded, whatever else changed.")


def unmap(rxn: str) -> str:
    return MAP.sub("]", rxn)


def strip_agents(rxn: str) -> str:
    """`reactants>agents>products` -> `reactants>>products`; atom maps are kept."""
    parts = rxn.strip().split(" |")[0].split(">")
    if len(parts) != 3:
        raise ValueError(f"not a reaction SMILES: {rxn!r}")
    return f"{parts[0]}>>{parts[2]}"


def _prompt(name: str) -> str:
    return resources.files("agentic_reaction_classifier.prompts").joinpath(name).read_text("utf-8").strip()


def system_prompt() -> str:
    return _prompt("generalize.md") + CENTRE_NOTE


@dataclass
class RuleClass:
    """One class to write rules for. Reactions are atom-mapped `reactants>>products`."""
    code: str
    name: str
    train: list[str]                       # shown to the model (templates and examples)
    val: list[str]                         # scored for feedback and pruning
    size: int | None = None                # class size in the corpus (default: train + val)
    templates: list[str | None] | None = None   # exact template per train reaction (default: heresi)
    single_centre: list[bool] | None = None     # per train reaction: one reaction centre only

    @property
    def n(self) -> int:
        return self.size or len(self.train) + len(self.val)


@dataclass
class Background:
    """A labelled sample of the corpus, used to find false positives."""
    reactions: list[str]                   # atom-mapped reactants>>products
    codes: list[str]                       # class code per reaction ("" when unknown)
    corpus_size: int                       # reactions in the corpus the sample stands for
    single_centre: list[bool | None] = field(default_factory=list)  # optional, per reaction

    def __len__(self) -> int:
        return len(self.reactions)


def _under(code: str, prefix: str) -> bool:
    return code == prefix or code.startswith(prefix + ".")


def hard_fp(code: str, bg: Background, idx: list[int], level: int = 1, dup_filter: bool = True) -> list[int]:
    """Background fires labelled outside `code`'s level-`level` branch. With the duplicate
    filter, fires that pile up in ONE other level-4 class (>= 60 % of them, >= 3) are taken as
    a taxonomy duplicate of this class and not counted."""
    top = ".".join(code.split(".")[:level])
    fp = [i for i in idx if bg.codes[i] and not _under(bg.codes[i], top)]
    if dup_filter and len(fp) >= 3:
        t4 = Counter(".".join(bg.codes[i].split(".")[:4]) for i in fp)
        dup, n = t4.most_common(1)[0]
        if n >= 0.6 * len(fp):
            fp = [i for i in fp if ".".join(bg.codes[i].split(".")[:4]) != dup]
    return fp


def est_prec(n_hit_val: int, n_val: int, n_fp: int, size: int, n_bg: int, corpus: int) -> float:
    """Estimated corpus precision of one rule: class reactions it fires on vs scaled background fires."""
    tp = n_hit_val / max(1, n_val) * size
    fp = n_fp / max(1, n_bg) * corpus
    return tp / (tp + fp) if tp + fp else 0.0


def prompt_input(cls: RuleClass, n_tpl: int):
    """Most frequent exact templates (with their share) and the shortest reaction per template."""
    tpls = cls.templates
    if tpls is None:
        from .smirks import require_heresi, templates
        require_heresi("exact templates (or give RuleClass.templates)")
        tpls = templates([unmap(r) for r in cls.train], n_jobs=1)
    pairs = list(zip(cls.train, tpls))
    if cls.single_centre is not None:
        sc = [(r, t) for (r, t), one in zip(pairs, cls.single_centre) if one]
        pairs = sc if len(sc) >= 3 else pairs
    cnt = Counter(t for _r, t in pairs if t)
    total = sum(cnt.values()) or 1
    top = cnt.most_common(n_tpl)
    short: dict[str, str] = {}
    for r, t in pairs:
        u = unmap(r)
        if t and (t not in short or len(u) < len(short[t])):
            short[t] = u
    return [(t, n / total) for t, n in top], [short[t] for t, _n in top]


def render(name: str, tpls, examples) -> str:
    parts = ["Generalize the following reaction templates into one or more SMIRKS.", "", f"Reaction class: {name}", "",
             "Templates (exact templates of this class, most frequent first; share of its reactions in brackets):"]
    parts += [f"{k}. [{s:.0%}] {t}" for k, (t, s) in enumerate(tpls, 1)]
    parts += ["", "Example reactions (one per template, same numbering):"]
    parts += [f"{k}. {r}" for k, r in enumerate(examples, 1)]
    return "\n".join(parts)


class _Writer:
    def __init__(self, cls: RuleClass, bg: Background, llm, cfg: dict, n_jobs: int):
        self.cls, self.bg, self.llm, self.cfg, self.n_jobs = cls, bg, llm, cfg, n_jobs

    def fp(self, idx: list[int]) -> list[int]:
        return hard_fp(self.cls.code, self.bg, idx, self.cfg["fp_level"], self.cfg["dup_filter"])

    def prec(self, n_hit: int, n_fp: int) -> float:
        return est_prec(n_hit, len(self.cls.val), n_fp, self.cls.n, len(self.bg), self.bg.corpus_size)

    def score(self, smirks: list[str]):
        val, n = self.cls.val, len(self.cls.val)
        ok = [s for s in smirks if check(s) is None]
        m = match(val + self.bg.reactions, ok, self.n_jobs) if ok else {}
        per, cov = [], set()
        for s in smirks:
            err = check(s)
            if err:
                per.append({"smirks": s, "error": err, "n": 0, "fp": []})
                continue
            h = [i for i in m[s]["centre"] if i < n]
            cov |= set(h)
            per.append({"smirks": s, "error": None, "n": len(h), "fp": [i - n for i in m[s]["strict"] if i >= n]})
        return per, cov

    def feedback(self, smirks, per, cov) -> str:
        val = self.cls.val
        rep = {"per": [{"smirks": p["smirks"], "error": p["error"], "n": p["n"]} for p in per],
               "covered": sorted(cov), "coverage": len(cov) / max(1, len(val))}
        out = render_feedback(smirks, rep, [unmap(v) for v in val], self.cfg["threshold"])
        lines = []
        for k, p in enumerate(per, 1):
            fp = self.fp(p["fp"])
            if fp:
                lines.append(f"SMIRKS {k} also fires on {len(fp)} of {len(self.bg)} reactions from OTHER classes, e.g.:")
                lines += [f"   - {unmap(self.bg.reactions[i])}" for i in fp[:3]]
        if lines:
            out += ("\n<false_positives>\nThese SMIRKS are too general: they also reproduce reactions of other "
                    "classes. Make them specific to this class (keep the leaving group, reagent fragment or "
                    "neighbour that defines it), or drop them.\n" + "\n".join(lines) + "\n</false_positives>")
        return out

    def ask(self, system: str, user: str, label: str):
        text, r = self.llm.generate_json(system, user, SCHEMA, label=label, thinking_level=self.cfg["thinking"])
        return _answer(text), r.get("cost_usd") or 0.0, r.get("error")

    def smirks_rules(self, rec: dict) -> list[str]:
        cls, cfg = self.cls, self.cfg
        tpls, examples = prompt_input(cls, cfg["n_tpl"])
        base = render(f"{cls.code} - {cls.name}", tpls, examples)
        user, best, n = base, None, max(1, len(cls.val))
        system = system_prompt()
        for a in range(cfg["attempts"]):
            ans, cost, err = self.ask(system, user, f"rules {cls.code} #{a + 1}")
            rec["cost"] += cost
            if not ans:
                rec["attempts"].append({"note": err or "unparseable"})
                continue
            smirks, reasoning = ans
            per, cov = self.score(smirks)
            nfp = len({i for p in per for i in self.fp(p["fp"])})
            rec["attempts"].append({"smirks": smirks, "cov": round(len(cov) / n, 3), "fp": nfp, "reasoning": reasoning})
            okv = [p["smirks"] for p in per if not p["error"]]
            key = len(cov) / n - 0.01 * nfp
            if okv and (best is None or key > best[1]):
                best = (okv, key)
            if len(cov) / n >= cfg["threshold"] and nfp == 0:
                break
            user = base + self.feedback(smirks, per, cov)
        sm = list(best[0]) if best else []
        if sm:  # precision pruning
            per, _cov = self.score(sm)
            sm = [p["smirks"] for p in per if not p["error"] and self.prec(p["n"], len(self.fp(p["fp"]))) >= cfg["min_prec"]]
        return sm

    def ring_feedback(self, smarts, hits) -> str:
        val, bg = self.cls.val, self.bg
        n = len(val)
        cov = {i for s in smarts for i in hits.get(s, []) if i < n}
        out = ["", "", "<previous_answer>"] + [f"{k}. {s}" for k, s in enumerate(smarts, 1)] + ["</previous_answer>",
               "<validation>", f"Tested on {n} reactions of this class."]
        for k, s in enumerate(smarts, 1):
            if s not in hits:
                out.append(f"SMARTS {k}: RDKit cannot parse it.")
                continue
            fp = self.fp([i - n for i in hits[s] if i >= n])
            out.append(f"SMARTS {k}: fires on {sum(i < n for i in hits[s])} of {n}; on {len(fp)} of {len(bg)} "
                       "reactions of other classes.")
            out += [f"   false positive: {unmap(bg.reactions[i])}" for i in fp[:3]]
        out.append(f"Together: {len(cov)} of {n} ({len(cov) / max(1, n):.0%}).")
        missed = [i for i in range(n) if i not in cov][:6]
        if missed:
            out.append("Reactions no SMARTS fires on:")
            out += [f"- {unmap(val[i])}" for i in missed]
        out += ["</validation>", "Improve the SMARTS: cover the missed reactions of this class, and make any SMARTS "
                "with false positives specific to this class (or drop it). Return the complete list."]
        return "\n".join(out)

    def ring_rules(self, rec: dict) -> list[str]:
        from rdkit import Chem
        cls, cfg = self.cls, self.cfg
        val, n = cls.val, max(1, len(cls.val))
        ex = sorted(cls.train, key=len)[:: max(1, len(cls.train) // 20)][:20]
        base = "\n".join([f"Reaction class: {cls.code} - {cls.name}", "", "Example reactions of this class:"]
                         + [f"{k}. {unmap(r)}" for k, r in enumerate(ex, 1)])
        user, best, log = base, None, []
        system = _prompt("ring.md")
        for a in range(cfg["ring_attempts"]):
            ans, cost, _err = self.ask(system, user, f"rules {cls.code} ring #{a + 1}")
            rec["cost"] += cost
            if not ans:
                continue
            smarts = [s for s in ans[0] if Chem.MolFromSmarts(s) is not None]
            hits = match_rings(val + self.bg.reactions, smarts, self.n_jobs) if smarts else {}
            k = len(val)
            cov = len({i for s in smarts for i in hits[s] if i < k}) / n
            fps = {s: self.fp([i - k for i in hits[s] if i >= k]) for s in smarts}
            keep = [s for s in smarts if self.prec(sum(i < k for i in hits[s]), len(fps[s])) >= cfg["min_prec"]]
            kcov = len({i for s in keep for i in hits[s] if i < k}) / n
            log.append({"smarts": ans[0], "cov": round(cov, 3), "fp": {s: len(v) for s, v in fps.items()},
                        "reasoning": ans[1]})
            if keep and (best is None or kcov > best[1]):
                best = (keep, kcov)
            if cov >= cfg["threshold"] and not any(fps.values()):
                break
            user = base + self.ring_feedback(ans[0], hits)
        rec["ring_attempts"] = log
        return [RING_PREFIX + s for s in best[0]] if best else []


def write_rules(cls: RuleClass, background: Background, llm, cfg: dict | None = None, n_jobs: int = 4) -> dict:
    """Write confirmation rules for one class. Returns a record with "smirks" (the kept rules;
    ring SMARTS carry the "ring:" prefix), "cost", and every attempt with the model's reasoning."""
    cfg = {**D2, **(cfg or {})}
    w = _Writer(cls, background, llm, cfg, n_jobs)
    rec: dict = {"code": cls.code, "name": cls.name, "attempts": [], "cost": 0.0}
    sm = w.smirks_rules(rec) if cfg["attempts"] else []
    if cfg["ring"] and cls.train:
        frac = sum(forms_ring(r) for r in cls.train) / len(cls.train)
        rec["ring_frac"] = round(frac, 3)
        if frac >= cfg["ring_frac"]:
            sm += w.ring_rules(rec)
    rec["smirks"] = sm
    return rec


def precision_filter(rules: dict[str, list[str]], own: dict[str, list[str]], sizes: dict[str, int],
                     background: Background, t: float = 0.5, level: int = 2,
                     equivalent: dict[str, list[str]] | None = None, n_jobs: int = 4):
    """Drop rules whose own estimated precision is below `t` (no LLM calls).

    TP = the rule's centre coverage on `own[code]` (the class's validation reactions) x
    `sizes[code]`; FP = its fires on background reactions labelled outside the class's
    level-`level` branch (and outside `equivalent[code]`, classes judged to be the same
    chemistry), counting only single-centre ones when the background says, scaled to the
    corpus. Returns (kept rules, {(code, rule): (tp_est, fp_est)})."""
    equivalent = equivalent or {}
    rx, owner = [], []
    for c in rules:
        rx += own.get(c, [])
        owner += [c] * len(own.get(c, []))
    nown = len(rx)
    rx += background.reactions
    m = match_rules(rx, sorted({s for v in rules.values() for s in v}), n_jobs)
    sc = background.single_centre or [None] * len(background)
    stats = {}
    for c, rs in rules.items():
        n_own = sum(o == c for o in owner)
        top = ".".join(c.split(".")[:level])
        for s in rs:
            fp_idx = m[s]["centre"] if s.startswith(RING_PREFIX) else m[s]["strict"]
            tp = sum(1 for i in m[s]["centre"] if i < nown and owner[i] == c)
            hard = 0
            for i in fp_idx:
                if i < nown:
                    continue
                j = i - nown
                code = background.codes[j]
                if not code or sc[j] is False or _under(code, top) or any(_under(code, e) for e in equivalent.get(c, [])):
                    continue
                hard += 1
            tpe = (tp / n_own if n_own else 0.0) * sizes.get(c, n_own)
            fpe = hard / max(1, len(background)) * background.corpus_size
            stats[(c, s)] = (tpe, fpe)
    kept = {c: [s for s in rs if sum(stats[(c, s)]) > 0 and stats[(c, s)][0] / sum(stats[(c, s)]) >= t]
            for c, rs in rules.items()}
    return kept, stats


# ---- command line


def load_spec(path: str | Path) -> tuple[list[RuleClass], Background]:
    """Spec JSON: {"classes": [{"code", "name", "train", "val", "size"?, "templates"?, "single_centre"?}],
    "background": {"reactions", "codes", "corpus_size", "single_centre"?}}. Reactions may carry agents."""
    d = json.loads(Path(path).read_text("utf-8"))
    classes = [RuleClass(c["code"], c.get("name", ""), [strip_agents(r) for r in c["train"]],
                         [strip_agents(r) for r in c["val"]], c.get("size"), c.get("templates"),
                         c.get("single_centre")) for c in d["classes"]]
    b = d["background"]
    bg = Background([strip_agents(r) for r in b["reactions"]], [str(x or "") for x in b["codes"]],
                    int(b.get("corpus_size") or len(b["reactions"])), list(b.get("single_centre") or []))
    return classes, bg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path, help="classes and background (see load_spec)")
    ap.add_argument("-o", "--outdir", type=Path, required=True)
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--thinking", default=D2["thinking"], choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"])
    ap.add_argument("--attempts", type=int, default=D2["attempts"])
    ap.add_argument("--min-prec", type=float, default=D2["min_prec"])
    ap.add_argument("--parallel", type=int, default=8, help="classes worked on at the same time")
    ap.add_argument("--n-jobs", type=int, default=4, help="processes for matching")
    ap.add_argument("--budget-usd", type=float, default=None, help="stop starting classes past this spend")
    ap.add_argument("--reserve-usd", type=float, default=0.25, help="spend held per class in flight")
    args = ap.parse_args()

    from .llm import make_client
    classes, bg = load_spec(args.spec)
    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "classes.jsonl"
    done = {json.loads(ln)["code"] for ln in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [c for c in classes if c.code not in done]
    llm = make_client(args.model, args.thinking)
    cfg = {"thinking": args.thinking, "attempts": args.attempts, "min_prec": args.min_prec}
    lock = threading.Lock()
    state = {"spent": 0.0, "inflight": 0, "stop": False}
    print(f"{len(done)} classes done earlier; {len(todo)} to go", flush=True)

    def one(cls: RuleClass):
        with lock:
            if state["stop"] or (args.budget_usd is not None
                                 and state["spent"] + (state["inflight"] + 1) * args.reserve_usd > args.budget_usd):
                state["stop"] = True
                return
            state["inflight"] += 1
        try:
            rec = write_rules(cls, bg, llm, cfg, args.n_jobs)
            with lock:
                state["spent"] += rec["cost"]
                with out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print(f"{cls.code}: {len(rec['smirks'])} rules, ${rec['cost']:.3f} (total ${state['spent']:.2f})", flush=True)
        finally:
            with lock:
                state["inflight"] -= 1

    with ThreadPoolExecutor(max(1, args.parallel)) as ex:
        list(ex.map(one, todo))
    with (args.outdir / "calls.jsonl").open("a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in llm.records)
    rules = {}
    for ln in out.open(encoding="utf-8"):
        r = json.loads(ln)
        rules[r["code"]] = r["smirks"]
    (args.outdir / "rules.json").write_text(json.dumps(rules, indent=1), encoding="utf-8")
    print(f"spent ${state['spent']:.2f}; {sum(map(len, rules.values()))} rules for {len(rules)} classes "
          f"in {args.outdir / 'rules.json'}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
