"""Consolidate the taxonomy lines added by one or more classification runs.

    python -m agentic_reaction_classifier.consolidate -o consolidated/ \\
        --run a=runA/out --run b=runB/out:runB/start_taxonomy.json

A run is NAME=OUTDIR[:START_TAXONOMY]. OUTDIR holds the run's checkpoint.json, and
START_TAXONOMY is the code -> name JSON the run started from (default: the base taxonomy).

1. Reconcile. Every run's added lines are merged into the base taxonomy, run by run, with the
   classifier's merge rules: an identical line is kept once, and a code already used for another
   class is renumbered (its descendants follow). Each run gets a code map.
2. Review, level by level (3, 4, 5, ...). One Flash call per chunk of added lines (grouped by
   level-2 branch). For every line the model chooses keep, merge (into one of its candidates:
   siblings plus same-level look-alikes) or rename (a level 3/4 name that names a reagent or a
   spectator group). Base lines are never changed. Lines with identical names under the same
   parent are then merged deterministically.
3. Remap. Every class assignment of every run is mapped to the consolidated code.

Outputs in -o: taxonomy_consolidated.json (base + surviving additions, RC flat format),
added_lines.tsv, consolidation_log.tsv, code_map_<run>.tsv, class_assignments.csv,
summary.json, REPORT.md. LLM answers are cached in answers/ by prompt hash, so a rerun
(e.g. after a run has grown) only pays for chunks that changed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

from .curate import _candidates, dedupe, merge_into, resolve
from .llm import make_client
from .taxonomy import code_key, is_code, load_taxonomy, merge_lines, path_names, remap_code, same_label

SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "action": {"type": "string", "enum": ["keep", "merge", "rename"]},
                    "into": {"type": "string"},
                    "new_label": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["code", "action", "into", "new_label", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["decisions"],
    "additionalProperties": False,
}


def _system() -> str:
    p = resources.files("agentic_reaction_classifier.prompts")
    rules = p.joinpath("rules.md").read_text("utf-8").strip()
    return p.joinpath("consolidate.md").read_text("utf-8").strip().replace("{{TAXONOMY_RULES}}", rules)


# ---------------------------------------------------------------- 0. restore (undo name-only curator merges)

RESTORE_SCHEMA = {
    "type": "object",
    "properties": {"choices": {"type": "array", "items": {
        "type": "object",
        "properties": {"group": {"type": "string"}, "choice": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["group", "choice", "reason"], "additionalProperties": False}}},
    "required": ["choices"], "additionalProperties": False}


def restore_merges(run: dict, llm, workers: int, cache_dir: Path, say, per_call: int = 25) -> list[dict]:
    """Undo name-only curator merges of a classification run, where the reactions say so.

    For every class that absorbed curator ("llm") merges, the model sees the cohorts now on it
    (example reactions + the classifier's core-transformation text) and the merged-away names,
    and decides per cohort: target, or one of the merged names. A chosen name is restored as a
    new line (under its old parent when that still exists) and its cohorts move to it.
    Works in the run's own code space, before reconcile; returns a log."""
    merges = [m for m in run.get("merges", []) if m.get("by") == "llm"]
    if not merges:
        return []
    flat = {**run["start"], **run["added"]}
    chain = {m["from"]: m["into"] for m in run["merges"]}
    retired = set(chain)

    def final(c: str) -> str:
        for _ in range(50):
            if c not in chain:
                break
            c = chain[c]
        return c

    by_target = defaultdict(list)
    for m in merges:
        by_target[final(m["into"])].append(m)
    rules = resources.files("agentic_reaction_classifier.prompts").joinpath("rules.md").read_text("utf-8").strip()
    system = resources.files("agentic_reaction_classifier.prompts").joinpath("restore.md").read_text(
        "utf-8").strip().replace("{{TAXONOMY_RULES}}", rules)
    tasks = []  # (target, merged names, [(cohort_id, result)])
    for t, ms in sorted(by_target.items(), key=lambda x: code_key(x[0])):
        if t not in flat:
            continue
        cohorts = sorted(((cid, r) for cid, r in run["results"].items()
                          if r.get("code") and (r["code"] == t or r["code"].startswith(t + "."))),
                         key=lambda x: -x[1]["n_reactions"])
        for i in range(0, len(cohorts), per_call):
            tasks.append((t, ms, cohorts[i:i + per_call]))

    def prompt(t, ms, cohorts):
        names = "\n".join(f"  M{i}: {m['label']}" for i, m in enumerate(ms, 1))
        groups = []
        for cid, r in cohorts:
            ex = "\n".join(f"    R{j}: {x}" for j, x in enumerate(run["rx"].get(r["key"], [])[:2], 1))
            groups.append(f'  <group id="{cid}">\n    classifier: {r.get("core_transformation", "")}\n{ex}\n  </group>')
        return (f'<item target="{t}">\ntarget class: {" > ".join(path_names(t, flat))}\nmerged names:\n{names}\n'
                f"groups:\n" + "\n".join(groups) + "\n</item>\nAnswer with group ids; choice is \"target\" or M<n>.")

    cache_dir.mkdir(parents=True, exist_ok=True)

    def ask(task):
        user = prompt(*task)
        key = cache_dir / ("restore_" + hashlib.sha1((system + user).encode()).hexdigest()[:20] + ".json")
        if key.exists():
            return json.loads(key.read_text())
        text, _rec = llm.generate_json(system, user, RESTORE_SCHEMA, label="restore")
        try:
            choices = json.loads(text).get("choices", [])
        except (json.JSONDecodeError, AttributeError, TypeError):
            return []
        key.write_text(json.dumps(choices))
        return choices

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(tasks)))) as ex:
        answers = list(ex.map(ask, tasks))
    log, restored = [], {}  # (target, merged code) -> restored line code
    for (t, ms, cohorts), choices in zip(tasks, answers):
        valid = {cid for cid, _r in cohorts}
        for ch in choices:
            cid, choice = str(ch.get("group", "")), str(ch.get("choice", "")).strip()
            if cid not in valid or not choice.upper().startswith("M") or not choice[1:].isdigit():
                continue
            k = int(choice[1:]) - 1
            if not 0 <= k < len(ms):
                continue
            m = ms[k]
            if (t, m["from"]) not in restored:
                parent = m["from"].rsplit(".", 1)[0]
                if parent not in flat:
                    parent = t.rsplit(".", 1)[0]
                used = [int(c.rsplit(".", 1)[1]) for c in list(flat) + list(retired)
                        if c.rsplit(".", 1)[0] == parent and c.rsplit(".", 1)[1].isdigit()]
                code = f"{parent}.{max(used, default=0) + 1}"
                flat[code] = run["added"][code] = m["label"]
                restored[(t, m["from"])] = code
                log.append({"action": "restore", "by": "llm", "from": t, "label": flat[t], "into": code,
                            "into_label": m["label"], "reason": f"restored merged line {m['from']}: {ch.get('reason', '')}"})
            r = run["results"][cid]
            log.append({"action": "reassign", "by": "llm", "from": r["code"], "label": flat.get(r["code"], ""),
                        "into": restored[(t, m["from"])], "into_label": m["label"], "cohort": cid,
                        "examples": run["rx"].get(r["key"], [])[:3], "reason": str(ch.get("reason", ""))})
            r["code"] = restored[(t, m["from"])]
    say(f"restore [{run['name']}]: {len(merges)} curator merges into {len(by_target)} classes; {len(tasks)} calls; "
        f"{len(restored)} lines restored, {sum(1 for e in log if e['action'] == 'reassign')} classes moved back")
    return log


# ---------------------------------------------------------------- judge gate

GATE_SCHEMA = {
    "type": "object",
    "properties": {"judgments": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "verdict": {"type": "string", "enum": ["correct", "acceptable", "incorrect"]},
            "error_type": {"type": "string", "enum": ["none", "changed_chemistry", "wrong_target", "over_general",
                                                     "still_reagent_or_spectator", "reactions_do_not_fit", "other"]},
            "reason": {"type": "string"}},
        "required": ["id", "verdict", "error_type", "reason"], "additionalProperties": False}}},
    "required": ["judgments"], "additionalProperties": False}


def gate_edits(judge, edits: list[dict], workers: int, cache_dir: Path, per_call: int = 5) -> dict[str, dict]:
    """Judge each proposed edit ({id, text}); returns id -> judgment. Unjudged edits are absent."""
    if not edits:
        return {}
    p = resources.files("agentic_reaction_classifier.prompts")
    system = p.joinpath("judge_edit.md").read_text("utf-8").strip().replace(
        "{{TAXONOMY_RULES}}", p.joinpath("rules.md").read_text("utf-8").strip())
    chunks = [edits[i:i + per_call] for i in range(0, len(edits), per_call)]

    def ask(chunk):
        user = "<edits>\n" + "\n\n".join(e["text"] for e in chunk) + "\n</edits>"
        key = cache_dir / ("gate_" + hashlib.sha1((system + user).encode()).hexdigest()[:20] + ".json")
        if key.exists():
            return json.loads(key.read_text())
        text, _rec = judge.generate_json(system, user, GATE_SCHEMA, label="gate")
        try:
            out = json.loads(text).get("judgments", [])
        except (json.JSONDecodeError, AttributeError, TypeError):
            return []
        key.write_text(json.dumps(out))
        return out

    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
        answers = list(ex.map(ask, chunks))
    ids = {e["id"] for e in edits}
    return {j["id"]: j for a in answers for j in a if j.get("id") in ids}


def _edit_text(eid: str, d: dict, flat: dict[str, str], examples: list[str]) -> str:
    code = str(d["code"]).strip()
    under = " > ".join(path_names(code, flat)[:-1])
    if d.get("action") == "rename":
        head = (f"edit {eid} RENAME of {code} (under: {under})\n  before: {flat[code]}\n"
                f"  after:  {' '.join(str(d.get('new_label', '')).split())}")
    else:
        into = str(d.get("into", "")).strip()
        head = (f'edit {eid} MERGE of {code} "{flat[code]}" (under: {under})\n'
                f"  into {into}: {' > '.join(path_names(into, flat))}")
    body = "\n".join(f"  R{j}: {r}" for j, r in enumerate(examples, 1)) or "  (no example reactions)"
    return f"{head}\n  consolidator's reason: {str(d.get('reason', ''))[:300]}\n  example reactions:\n{body}"


# ---------------------------------------------------------------- 1. reconcile

def reconcile(base: dict[str, str], runs: list[dict]) -> tuple[dict, dict, dict, dict]:
    """Merge the runs' added lines into `base`. Returns (flat, origin, run_remaps, rejected)."""
    flat = dict(base)
    origin: dict[str, set] = defaultdict(set)
    remaps, rejected = {}, {}
    for run in runs:
        start = run["start"]
        lines = [(c, n) for c, n in run["added"].items()]
        # lines of the run's start taxonomy that are not in base (e.g. another run's additions
        # it started from) must exist already; they are identical lines, so merge_lines skips them
        flat, new, remap, rej = merge_lines(flat, [(c, n) for c, n in start.items() if c not in base] + lines)
        remaps[run["name"]] = remap
        rejected[run["name"]] = rej
        for c in run["added"]:  # renumberings apply once: a new code may equal another line's old code
            origin[remap_code(c, remap)].add(run["name"])
    return flat, origin, remaps, rejected


# ---------------------------------------------------------------- 2. review

def _chunks(codes: list[str], size: int) -> list[list[str]]:
    by_l2 = defaultdict(list)
    for c in sorted(codes, key=code_key):
        by_l2[".".join(c.split(".")[:2])].append(c)
    out = []
    for group in by_l2.values():
        out += [group[i:i + size] for i in range(0, len(group), size)]
    return out


def review_level(llm, flat: dict[str, str], added: dict[str, str], level: int, chunk: int, workers: int,
                 cache_dir: Path, log: list[dict], remap: dict[str, str], say, examples=None, judge=None,
                 gate_log: list[dict] | None = None) -> int:
    """Review the added lines at `level` (number of code parts); apply merges and renames.
    `examples(code)` gives reactions assigned to a line (or below it), shown with the line."""
    codes = [c for c in added if c in flat and c.count(".") + 1 == level]
    if not codes:
        return 0
    system = _system()
    fresh = set(added)
    allowed: dict[str, set[str]] = {}
    shown: dict[str, list[str]] = {}

    def prompt(group: list[str]) -> str:
        blocks = []
        for code in group:
            l2 = ".".join(code.split(".")[:2])
            cands = _candidates(flat, code, l2, fresh)
            allowed[code] = set(cands)
            shown[code] = (examples(code) if examples else [])[:3]
            path = " > ".join(path_names(code, flat)[1:-1])
            body = "\n".join(f"{c} {flat[c]} {'[NEW]' if c in fresh else '[EXISTING]'}" for c in cands)
            ex = "\n".join(f"R{i}: {r}" for i, r in enumerate(shown[code], 1))
            blocks.append(f'<line code="{code}" parent="{path}">{flat[code]}\n'
                          + (f"<examples>\n{ex}\n</examples>\n" if ex else "")
                          + f"<candidates>\n{body}\n</candidates>\n</line>")
        return "<review>\n" + "\n".join(blocks) + "\n</review>"

    groups = _chunks(codes, chunk)
    prompts = [prompt(g) for g in groups]
    cache_dir.mkdir(parents=True, exist_ok=True)

    def ask(user: str):
        key = cache_dir / (hashlib.sha1((system + user).encode()).hexdigest()[:20] + ".json")
        if key.exists():
            return json.loads(key.read_text())
        text, rec = llm.generate_json(system, user, SCHEMA, label=f"consolidate L{level}")
        try:
            decisions = json.loads(text).get("decisions", [])
        except (json.JSONDecodeError, AttributeError, TypeError):
            return []  # not cached: a rerun retries it
        key.write_text(json.dumps(decisions))
        return decisions

    with ThreadPoolExecutor(max_workers=min(workers, len(prompts))) as ex:
        answers = list(ex.map(ask, prompts))
    decisions = sorted((d for a in answers for d in a), key=lambda d: code_key(str(d.get("code") or "0")))
    approved = None
    if judge is not None:  # every proposed merge/rename must be approved by the judge before it is applied
        edits = []
        for k, d in enumerate(decisions):
            orig = str(d.get("code", "")).strip()
            if orig not in allowed or orig not in flat or d.get("action") not in ("merge", "rename"):
                continue
            if d["action"] == "merge" and str(d.get("into", "")).strip() not in allowed[orig]:
                continue
            if d["action"] == "rename" and not str(d.get("new_label", "")).strip():
                continue
            edits.append({"id": f"L{level}E{k}", "orig": orig, "action": d["action"],
                          "text": _edit_text(f"L{level}E{k}", d, flat, shown[orig])})
        verdicts = gate_edits(judge, edits, workers, cache_dir)
        approved = set()
        for e in edits:
            j = verdicts.get(e["id"], {"verdict": "unjudged", "error_type": "", "reason": ""})
            if j["verdict"] in ("correct", "acceptable"):
                approved.add(e["orig"])
            if gate_log is not None:
                gate_log.append({"level": level, "code": e["orig"], "action": e["action"], **j})
        say(f"  gate L{level}: {len(approved)}/{len(edits)} proposed edits approved")
    n0 = len(log)
    for d in decisions:
        orig = str(d.get("code", "")).strip()
        if orig not in allowed or (approved is not None and orig not in approved):
            continue
        src = resolve(orig, remap)
        if src not in flat or src not in added:
            continue  # merged away earlier in this level
        action, reason = d.get("action"), str(d.get("reason", ""))
        if action == "merge":
            target = str(d.get("into", "")).strip()
            if target not in allowed[orig]:
                continue
            dst = resolve(target, remap)
            if (dst in flat and dst != src and dst.count(".") == src.count(".")
                    and not dst.startswith(src + ".") and not src.startswith(dst + ".")):
                log.append({"action": "merge", "from": src, "label": flat[src], "into": dst,
                            "into_label": flat[dst], "by": "llm", "reason": reason, "examples": shown[orig]})
                merge_into(flat, added, src, dst, remap, log)
        elif action == "rename":
            new = " ".join(str(d.get("new_label", "")).split())
            if not new or same_label(new, flat[src]):
                continue
            if flat[src].lower().startswith("cond:") and not new.lower().startswith("cond:"):
                new = "cond: " + new
            parent = src.rsplit(".", 1)[0]
            twin = next((c for c in flat if c != src and c.rsplit(".", 1)[0] == parent
                         and c.count(".") == src.count(".") and same_label(flat[c], new)), None)
            if twin:  # the corrected name is a sibling's: that is a merge
                log.append({"action": "merge", "from": src, "label": flat[src], "into": twin, "into_label": flat[twin],
                            "by": "llm", "reason": f"renamed to a sibling's name: {reason}", "examples": shown[orig]})
                merge_into(flat, added, src, twin, remap, log)
            else:
                log.append({"action": "rename", "from": src, "label": flat[src], "into": src, "into_label": new,
                            "by": "llm", "reason": reason, "examples": shown[orig]})
                flat[src] = added[src] = new
    # parallel chunks can rename two lines to the same name: merge identical siblings
    survivors = [resolve(c, remap) for c in codes]
    for k, v in dedupe(flat, added, [c for c in survivors if c in added], log).items():
        remap[k] = v
    for k in list(remap):
        remap[k] = resolve(remap[k], remap)
    acts = Counter(e.get("action", e["by"]) for e in log[n0:])
    say(f"level {level}: {len(codes)} lines in {len(prompts)} calls -> {dict(acts)}")
    return len(prompts)


# ---------------------------------------------------------------- 3. remap + outputs

def load_run(spec: str, base: dict[str, str], examples: str | None = None, key_col: str = "heresi_r2_key",
             smiles_col: str = "reaction") -> dict:
    """NAME=OUTDIR[:START_TAXONOMY]; `examples` is a CSV/parquet of the run's input reactions
    (cohort key + reaction SMILES), used to show the model example reactions per line."""
    name, _, rest = spec.partition("=")
    outdir, _, start = rest.partition(":")
    ck = json.loads((Path(outdir) / "checkpoint.json").read_text())
    rx: dict[str, list[str]] = {}
    if examples:
        import pandas as pd
        df = pd.read_parquet(examples) if examples.endswith(".parquet") else pd.read_csv(examples, dtype=str)
        for k, g in df.groupby(key_col):
            rx[str(k)] = g[smiles_col].astype(str).head(3).tolist()
    return {"name": name, "outdir": outdir, "start": load_taxonomy(start) if start else dict(base),
            "added": ck["added"], "results": ck["results"], "merges": ck.get("merges", []), "rx": rx,
            "cost": sum(c.get("cost_usd") or 0 for c in ck["calls"])}


def consolidate(runs: list[dict], base: dict[str, str], outdir: Path, model: str = "gemini-3.8-flash",
                thinking: str = "MEDIUM", chunk: int = 40, workers: int = 8, review: bool = True,
                verbose: bool = True, restore: bool = False, gate: bool = False,
                judge_model: str = "gemini-3.1-pro-preview") -> dict:
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    llm = make_client(model, thinking)
    judge = make_client(judge_model, "HIGH") if gate else None
    gate_log: list[dict] = []
    log: list[dict] = []
    if restore:
        for run in runs:
            log += restore_merges(run, llm, workers, outdir / "answers", say)
    flat, origin, run_remaps, rejected = reconcile(base, runs)
    added = {c: n for c, n in flat.items() if c not in base}
    n_reconciled = len(added)
    say(f"reconciled: {sum(len(r['added']) for r in runs):,} added lines from {len(runs)} runs -> {n_reconciled:,} "
        f"lines; renumbered: " + ", ".join(f"{k} {len(v)}" for k, v in run_remaps.items()))
    remap: dict[str, str] = {}
    calls = 0

    def examples_index() -> dict[str, list]:
        """Current code (and every ancestor) -> [(n_reactions, reaction)] over all runs' cohorts."""
        idx = defaultdict(list)
        for run in runs:
            rr = run_remaps[run["name"]]
            for r in run["results"].values():
                old = r.get("code") or ""
                if not is_code(old) or not run.get("rx", {}).get(r["key"]):
                    continue
                cur = resolve(remap_code(old, rr), remap)
                parts = cur.split(".")
                for n in range(3, len(parts) + 1):
                    idx[".".join(parts[:n])].append((r["n_reactions"], run["rx"][r["key"]][0]))
        return idx

    if review:
        for level in range(3, 1 + max((c.count(".") + 1 for c in added), default=2)):
            idx = examples_index()
            ex = lambda code, idx=idx: [x for _n, x in sorted(idx.get(code, []), key=lambda t: -t[0])][:3]  # noqa: E731
            calls += review_level(llm, flat, added, level, chunk, workers, outdir / "answers", log, remap, say,
                                  examples=ex, judge=judge, gate_log=gate_log)

    # remap every run's assignments
    rows, maps = [], {}
    for run in runs:
        rr = run_remaps[run["name"]]
        cmap = {}
        for cid, r in run["results"].items():
            old = r.get("code") or ""
            new = resolve(remap_code(old, rr), remap) if is_code(old) else old
            cmap[old] = new
            rows.append({"run": run["name"], "cohort_id": cid, "heresi_r2_key": r["key"], "n_reactions": r["n_reactions"],
                         "decision": r["decision"], "old_code": old, "code": new,
                         "status": ("existing" if new in base else "added") if new in flat else (
                             "" if not is_code(new) else "missing"),
                         "class_path": " > ".join(path_names(new, flat)) if new in flat else ""})
        maps[run["name"]] = cmap

    # outputs
    (outdir / "taxonomy_consolidated.json").write_text(json.dumps(
        {c: flat[c] for c in sorted(flat, key=code_key)}, indent=1, ensure_ascii=False))
    used = Counter()
    for row in rows:
        if row["status"] == "added":
            for n in range(3, row["code"].count(".") + 2):
                used[".".join(row["code"].split(".")[:n])] += row["n_reactions"]
    with (outdir / "added_lines.tsv").open("w") as fh:
        fh.write("code\tlabel\truns\treactions_on_or_below\n")
        for c in sorted(added, key=code_key):
            fh.write(f"{c}\t{flat[c]}\t{','.join(sorted(origin.get(c, [])))}\t{used.get(c, 0)}\n")
    with (outdir / "consolidation_log.jsonl").open("w") as fh:
        fh.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in log)
    with (outdir / "consolidation_log.tsv").open("w") as fh:
        fh.write("action\tby\tfrom\tlabel\tinto\tinto_label\treason\n")
        for e in log:
            fh.write(f"{e.get('action', 'merge')}\t{e['by']}\t{e['from']}\t{e['label']}\t{e['into']}\t"
                     f"{e['into_label']}\t{e['reason']}\n")
    for name, cmap in maps.items():
        with (outdir / f"code_map_{name}.tsv").open("w") as fh:
            fh.write("old_code\tcode\n" + "".join(f"{o}\t{n}\n" for o, n in sorted(cmap.items())))
    with (outdir / "class_assignments.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)
    acts = Counter(e.get("action", e["by"]) for e in log)
    cost = sum(r.get("cost_usd") or 0 for r in llm.records)
    gate_cost = sum(r.get("cost_usd") or 0 for r in judge.records) if judge else 0.0
    if gate_log:
        with (outdir / "gate.jsonl").open("w") as fh:
            fh.writelines(json.dumps(g, ensure_ascii=False) + "\n" for g in gate_log)
    classified = sum(r["n_reactions"] for r in rows if r["status"] in ("existing", "added"))
    summary = {
        "runs": {r["name"]: {"added": len(r["added"]), "classes": len(r["results"]), "cost_usd": round(r["cost"], 2)}
                 for r in runs},
        "lines_before_review": n_reconciled, "lines_after": len(added),
        "actions": dict(acts), "review_calls": calls, "review_cost_usd": round(cost, 3),
        "gate": {"proposed": len(gate_log), "verdicts": dict(Counter(g["verdict"] for g in gate_log)),
                 "rejected_by_error": dict(Counter(g["error_type"] for g in gate_log if g["verdict"] == "incorrect")),
                 "cost_usd": round(gate_cost, 3)} if gate else None,
        "classes": len(rows), "reactions_classified": classified,
        "reactions_on_added_lines": sum(r["n_reactions"] for r in rows if r["status"] == "added"),
        "missing_codes": sum(1 for r in rows if r["status"] == "missing"),
        "rejected_in_reconcile": {k: len(v) for k, v in rejected.items()}, "wall_s": round(time.time() - t0, 1),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    _report(outdir, summary, log, added, flat, used)
    say(json.dumps(summary, indent=1))
    return summary


def _report(outdir: Path, s: dict, log: list[dict], added: dict, flat: dict, used: Counter) -> None:
    lines = ["# Consolidated taxonomy additions", "",
             f"- Runs: " + "; ".join(f"{k}: {v['added']:,} lines from {v['classes']:,} classes" for k, v in s["runs"].items()),
             f"- After reconciling: {s['lines_before_review']:,} added lines; after review: **{s['lines_after']:,}** "
             f"({s['lines_before_review'] - s['lines_after']:,} fewer).",
             f"- Actions: " + ", ".join(f"{k} {v:,}" for k, v in s["actions"].items()),
             f"- Review: {s['review_calls']} Flash calls, ${s['review_cost_usd']:.2f}.",
             f"- Classes: {s['classes']:,}, covering {s['reactions_classified']:,} classified reactions, "
             f"{s['reactions_on_added_lines']:,} of them on added lines. Codes no longer found: {s['missing_codes']}.", ""]
    ren = [e for e in log if e.get("action") == "rename"][:25]
    if ren:
        lines += ["## Renames (first 25)", "", "| code | before | after |", "|---|---|---|"]
        lines += [f"| {e['from']} | {e['label']} | {e['into_label']} |" for e in ren]
        lines.append("")
    mer = [e for e in log if e.get("action", "merge") == "merge" and e["by"] == "llm"][:25]
    if mer:
        lines += ["## Merges (first 25)", "", "| merged away | into |", "|---|---|"]
        lines += [f"| {e['from']} {e['label']} | {e['into']} {e['into_label']} |" for e in mer]
        lines.append("")
    top = sorted((c for c in added if not flat[c].lower().startswith("cond:")), key=lambda c: -used.get(c, 0))[:30]
    lines += ["## Most used added classes", "", "| code | class | reactions |", "|---|---|---|"]
    lines += [f"| {c} | {flat[c]} | {used.get(c, 0):,} |" for c in top]
    (outdir / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=OUTDIR[:START_TAXONOMY]")
    ap.add_argument("-o", "--outdir", type=Path, required=True)
    ap.add_argument("--taxonomy", default=None, help="base taxonomy (default: bundled RC taxonomy)")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--thinking", default="MEDIUM", choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"],
                    help="Gemini thinking level, or the effort of a claude-* model (which also takes XHIGH, MAX)")
    ap.add_argument("--chunk", type=int, default=40, help="lines per review call")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-review", action="store_true", help="reconcile and remap only")
    ap.add_argument("--examples", action="append", default=[],
                    help="NAME=PATH: the run's input (parquet/csv with --key-col and --smiles-col) for example reactions")
    ap.add_argument("--key-col", default="heresi_r2_key")
    ap.add_argument("--smiles-col", default="reaction")
    ap.add_argument("--restore-curator-merges", action="store_true",
                    help="first undo curator merges that the runs' reactions contradict")
    ap.add_argument("--gate", action="store_true", help="apply only edits a judge model approves")
    ap.add_argument("--judge-model", default="gemini-3.1-pro-preview")
    args = ap.parse_args()
    base = load_taxonomy(args.taxonomy)
    ex = dict(e.split("=", 1) for e in args.examples)
    runs = [load_run(s, base, ex.get(s.split("=", 1)[0]), args.key_col, args.smiles_col) for s in args.run]
    consolidate(runs, base, args.outdir, args.model, args.thinking, args.chunk, args.workers, not args.no_review,
                restore=args.restore_curator_merges, gate=args.gate, judge_model=args.judge_model)


if __name__ == "__main__":
    main()
