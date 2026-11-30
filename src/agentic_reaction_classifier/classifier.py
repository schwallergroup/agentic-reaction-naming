"""Assign reactions to the ReactionClassifier taxonomy and grow it where no class fits.

One LLM call (Gemini 3.8 Flash by default) per batch of up to 10 reaction-centre
cohorts, with the full taxonomy as a cached system prompt and up to 10 reactions per
cohort, shown with reagents and without a reaction template.

The routed mode (`route=True`) is the variant for large inputs and taxonomies too big for
one prompt: a cheap router call picks each cohort's level 2 sub class, and the classifier
call sees only the level 1-3 outline plus that sub class's subtree.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

from .cohorts import Cohort, build_cohorts, render_batch
from .curate import clean, resolve
from .llm import Claude, Gemini, make_client
from .taxonomy import code_key, is_code, load_taxonomy, merge_lines, path_names, remap_code, render

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING = "MEDIUM"
# why a cohort is not_a_reaction ("none" for every other decision); see step 5 of all_in_one.md
INVALID_REASONS = ["none", "salt_or_protonation", "not_derivable", "multi_step", "mapping_or_record_error",
                   "no_net_change"]

SCHEMA = {
    "type": "object",
    "properties": {
        "cohorts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cohort_id": {"type": "string"},
                    "core_transformation": {"type": "string"},
                    "decision": {"type": "string", "enum": ["existing", "extend", "not_a_reaction"]},
                    "invalid_reason": {"type": "string", "enum": INVALID_REASONS},
                    "assigned_code": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["cohort_id", "core_transformation", "decision", "invalid_reason", "assigned_code",
                             "rationale"],
                "additionalProperties": False,
            },
        },
        "new_lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "label": {"type": "string"},
                    "for_cohorts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["code", "label", "for_cohorts"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["cohorts", "new_lines"],
    "additionalProperties": False,
}


# routed mode: the classifier may send a cohort to another level 2 sub class
SCHEMA_ROUTED = json.loads(json.dumps(SCHEMA))
SCHEMA_ROUTED["properties"]["cohorts"]["items"]["properties"]["decision"]["enum"] = [
    "existing", "extend", "not_a_reaction", "other_branch"]
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {"routes": {"type": "array", "items": {
        "type": "object",
        "properties": {"cohort_id": {"type": "string"}, "level2": {"type": "string"}},
        "required": ["cohort_id", "level2"], "additionalProperties": False}}},
    "required": ["routes"], "additionalProperties": False}
MAX_REROUTES = 2
# routed mode: a sub class's prompt gets an explicit cache when a wave sends it this many calls.
# Creation is billed at the input rate, plus storage while the wave runs. Batch input is half price,
# and a batch wave can queue for hours (storage ~$0.025/h per 50k-token cache), so only very busy
# sub classes are worth a cache there.
CACHE_MIN_CALLS = {"parallel": 2, "batch": 25}
BATCH_REDO_MAX = 0.1  # unusable batch answers are redone as normal calls only up to this share of the wave
ROUTED_BATCH_CACHE_TTL_S = 2 * 3600  # refreshed to an hour on every poll; orphans expire quickly


def _prompt(name: str) -> str:
    p = resources.files("agentic_reaction_classifier.prompts")
    rules = p.joinpath("rules.md").read_text("utf-8").strip()
    return p.joinpath(name).read_text("utf-8").strip().replace("{{TAXONOMY_RULES}}", rules)


def system_prompt(flat: dict[str, str]) -> str:
    return _prompt("all_in_one.md").replace("{{full_taxonomy}}", render(flat))


def outline(flat: dict[str, str]) -> str:
    """Levels 1-3 of the taxonomy."""
    return render({k: v for k, v in flat.items() if k.count(".") <= 2})


def router_prompt(flat: dict[str, str]) -> str:
    return _prompt("route.md").replace("{{outline}}", outline(flat))


def routed_prompt(flat: dict[str, str], l2: str) -> str:
    """Outline first and the subtree last, so every call shares the longest possible prefix
    (Gemini's implicit caching bills a repeated prefix at the cached rate)."""
    sub = {k: v for k, v in flat.items() if k == l2 or k.startswith(l2 + ".")}
    return _prompt("routed.md").replace("{{outline}}", outline(flat)).replace("{{subtree}}", render(sub))


@dataclass
class CohortResult:
    cohort_id: str
    key: str
    n_reactions: int
    decision: str          # existing | extend | not_a_reaction | failed
    code: str              # final code ("" for not_a_reaction / failed)
    class_path: str        # names level 1 > ... > final code
    core_transformation: str = ""
    rationale: str = ""
    raw_code: str = ""     # code as the model wrote it, before renumbering
    note: str = ""
    branch: str = ""       # routed mode: the level 2 sub class whose subtree the classifier saw
    invalid_reason: str = ""  # not_a_reaction only: one of INVALID_REASONS


@dataclass
class ClassificationResult:
    cohorts: list[CohortResult]
    reaction_cohort: list[str]            # cohort_id per input reaction
    taxonomy: dict[str, str]              # expanded taxonomy (RC flat format)
    added: dict[str, str]                 # new code -> label
    rejected: list[tuple[str, str, str]]  # proposed lines that were not merged (code, label, reason)
    calls: list[dict] = field(default_factory=list)
    wall_s: float = 0.0
    status: str = "complete"              # complete | budget | time | error
    merges: list[dict] = field(default_factory=list)  # cleaning log: new lines merged into duplicates

    @property
    def cost_usd(self) -> float:
        return round(sum(c.get("cost_usd") or 0.0 for c in self.calls), 4)

    def reactions(self) -> list[dict]:
        """One row per input reaction (the cohort's class, inherited by every member)."""
        by_id = {c.cohort_id: c for c in self.cohorts}
        return [{"cohort_id": cid, "rc_code": by_id[cid].code, "rc_decision": by_id[cid].decision,
                 "rc_class_path": by_id[cid].class_path} for cid in self.reaction_cohort]

    def save(self, outdir: str | Path) -> None:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "taxonomy_expanded.json").write_text(json.dumps(
            {c: self.taxonomy[c] for c in sorted(self.taxonomy, key=code_key)}, indent=1, ensure_ascii=False))
        with (out / "added_lines.tsv").open("w") as fh:
            fh.write("code\tlabel\n" + "".join(f"{c}\t{n}\n" for c, n in self.added.items()))
        with (out / "cohorts.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(asdict(self.cohorts[0])) if self.cohorts else ["cohort_id"])
            w.writeheader()
            w.writerows(asdict(c) for c in self.cohorts)
        with (out / "calls.jsonl").open("w") as fh:
            fh.writelines(json.dumps(c) + "\n" for c in self.calls)
        with (out / "merges.tsv").open("w") as fh:
            fh.write("by\tfrom\tlabel\tinto\tinto_label\treason\n" + "".join(
                f"{m['by']}\t{m['from']}\t{m['label']}\t{m['into']}\t{m['into_label']}\t{m['reason']}\n"
                for m in self.merges))
        (out / "summary.json").write_text(json.dumps({
            "n_reactions": len(self.reaction_cohort), "n_cohorts": len(self.cohorts),
            "status": self.status,
            "decisions": {d: sum(c.decision == d for c in self.cohorts) for d in
                          ("existing", "extend", "not_a_reaction", "failed", "pending", "skipped")},
            "reactions_classified": sum(c.n_reactions for c in self.cohorts
                                        if c.decision in ("existing", "extend")),
            "lines_added": len(self.added), "lines_rejected": len(self.rejected), "merges": len(self.merges),
            "cost_usd": self.cost_usd, "wall_s": self.wall_s,
            "calls": sum(c.get("kind") == "generate" for c in self.calls)}, indent=1))


CACHE_TTL_S = 3600  # refreshed before every batch, so an orphaned cache lives at most an hour
MODES = ("sequential", "parallel", "batch")
BATCH_CACHE_TTL_S = 26 * 3600  # a queued Batch API wave must not outlive its cache; deleted when merged


def classify(reactions: list[str], cohort_keys: list[str | None] | None = None,
             taxonomy: dict[str, str] | str | Path | None = None, model: str = DEFAULT_MODEL,
             thinking_level: str = DEFAULT_THINKING, cohorts_per_call: int = 10, reactions_per_cohort: int = 10,
             api_key: str | None = None, verbose: bool = True, budget_usd: float | None = None,
             max_minutes: float | None = None, checkpoint: str | Path | None = None, mode: str = "sequential",
             parallel: int = 8, wave_batches: int = 50, curate: str | None = None,
             poll_s: int = 60, route: bool = False, router_thinking: str | None = None,
             route_chunk: int = 40, first_wave: int = 2, preroute: int = 0,
             curator_model: str | None = None, curator_thinking: str | None = None) -> ClassificationResult:
    """Classify reaction SMILES (`reactants>agents>products` or `reactants>>products`).

    Reactions are grouped into cohorts by `cohort_keys`, or by their heresi
    r=2 reaction-centre key when heresi is installed. Every member of a cohort
    gets the cohort's class. Cohorts run largest first.

    mode
      "sequential"  one call at a time; classes added by earlier calls are shown to later ones
      "parallel"    waves of up to `wave_batches` calls, `parallel` at a time; every call of a
                    wave sees the taxonomy as it was before the wave (additions folded in)
      "batch"       the same waves, submitted to the Gemini Batch API (half price, slower)
    A "claude-*" model runs with `thinking_level` as its effort (LOW ... MAX). Prefer the
    sequential mode for it: its system prompt stays fixed, so the prompt cache is written once.

    route (parallel or batch mode): before each wave, router calls (`route_chunk` cohorts each, at
    `router_thinking`, default: `thinking_level`) pick every cohort's level 2 sub class; each classifier call then holds
    cohorts of one sub class and sees the level 1-3 outline plus that subtree instead of the
    whole taxonomy. A sub class with several calls in a wave (and the router prompt) gets an
    explicit cache for that wave; the rest rely on implicit caching. The classifier
    may answer "other_branch" to send a cohort elsewhere (at most twice). New lines are kept
    inside the routed subtree. A sub class's last partial call waits for later waves to fill up.
    `preroute`: route the first N cohorts in one go before the first wave (one Batch API round
    trip instead of one per wave).
    Wave sizes ramp up from `first_wave` calls (2, 4, 8, ...) to `wave_batches`, so the large
    early classes, which add most new lines, run in small waves.

    curate ("off" | "deterministic" | "llm", default "llm"): cleaning of the lines added by
    each call (sequential) or wave: identical sibling labels are merged, then one curator
    call per touched level-2 branch decides for every new line whether it duplicates a
    candidate (siblings and look-alikes) and merges it if so. The curator runs on `model`
    unless `curator_model` (e.g. "gemini-3.1-pro-preview") is given, at
    `curator_thinking` (default: `thinking_level`); its calls count towards the budget.

    Long runs: `budget_usd` (stop before the spend would pass it), `max_minutes` (stop in
    time; status "time"), `checkpoint` (JSON written after every call/wave; a later call
    with the same inputs resumes, including an in-flight Batch API wave). Cohorts left
    unprocessed get decision "skipped" (budget) or "pending" (time, error).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    claude = model.startswith("claude")
    if claude and mode == "batch":
        raise ValueError("the batch mode needs a Gemini model")
    if route and mode == "sequential":
        raise ValueError("routing needs the parallel or batch mode")
    router_thinking = router_thinking or thinking_level
    curate = curate or "llm"
    t0 = time.time()
    deadline = t0 + max_minutes * 60 if max_minutes is not None else None
    base = taxonomy if isinstance(taxonomy, dict) else load_taxonomy(taxonomy)
    cohorts = build_cohorts(reactions, cohort_keys, max_shown=reactions_per_cohort)
    reaction_cohort = [""] * len(reactions)
    for c in cohorts:
        for i in c.members:
            reaction_cohort[i] = c.id
    system = system_prompt(base)
    # parallel and batch waves give the same answers, so a run may switch between them on resume
    settings = (model, thinking_level, cohorts_per_call) + (() if mode == "sequential" else ("waves",)) \
        + (("routed", router_thinking) if route else ())
    llm = (Claude if claude else Gemini)(model, thinking_level, api_key)
    run = _Run(base, llm, Path(checkpoint) if checkpoint else None,
               _fingerprint(system, cohorts, reactions, *settings), curate,
               print if verbose else (lambda *a, **k: None))
    if curator_model:
        run.curator = _Recorded(make_client(curator_model, curator_thinking or thinking_level, api_key), run)
    run.load()
    run.cohorts_by_id, run.reactions = {c.id: c for c in cohorts}, reactions
    todo = [c for c in cohorts if c.id not in run.results]
    run.log(f"{len(reactions)} reactions -> {len(cohorts)} cohorts ({len(run.results)} done, {len(todo)} to go); "
            f"{mode}, {model} {thinking_level}, curate={curate}"
            + (f" (curator {curator_model} {curator_thinking or thinking_level})" if curator_model else ""))
    if mode == "sequential":
        status = _run_sequential(run, todo, reactions, system, cohorts_per_call, budget_usd, deadline, len(cohorts))
    elif route:
        status = _run_routed(run, todo, reactions, cohorts_per_call, budget_usd, deadline, parallel, wave_batches,
                             len(cohorts), route_chunk, router_thinking, mode, poll_s, first_wave, preroute)
    else:
        status = _run_waves(run, todo, reactions, cohorts_per_call, budget_usd, deadline, mode, parallel,
                            wave_batches, poll_s, len(cohorts), first_wave)
    if status in ("complete", "budget"):  # nothing left to do: release the cache (records its storage cost)
        run.llm.close_cache()
    run.save()
    left = "skipped" if status == "budget" else "pending"
    out = [run.results.get(c.id) or CohortResult(c.id, c.key, len(c.members), left, "", "") for c in cohorts]
    return ClassificationResult(out, reaction_cohort, run.flat, run.added, run.rejected, run.llm.records,
                                round(time.time() - t0, 1), status, run.merges)


class _Recorded:
    """A curator client whose call records go into the run's own record list (which the
    checkpoint restores and the budget counts) instead of a list of its own."""

    def __init__(self, llm, run: "_Run") -> None:
        self.llm, self.run = llm, run

    def generate_json(self, *args, **kwargs):
        out = self.llm.generate_json(*args, **kwargs)
        self.run.llm.records.append(out[1])
        return out


class _Run:
    """Mutable state of one classification run, and its checkpoint."""

    def __init__(self, base, llm, checkpoint, fingerprint, curate, log):
        self.base, self.llm, self.checkpoint, self.fingerprint = base, llm, checkpoint, fingerprint
        self.curator = llm  # replaced by a _Recorded client when a separate curator model is used
        self.curate, self.log = curate, log
        self.results: dict[str, CohortResult] = {}
        self.added: dict[str, str] = {}
        self.rejected: list = []
        self.merges: list[dict] = []
        self.waves_done = 0
        self.inflight: dict | None = None
        self.cache: dict | None = None
        self.routes: dict[str, list] = {}  # routed mode: cohort id -> [level 2 code or None, reroutes]
        self.flat = dict(base)
        self.cohorts_by_id: dict[str, Cohort] = {}
        self.reactions: list[str] = []

    def examples(self, code: str, n: int = 3) -> list[str]:
        """Reactions of the cohorts assigned to `code` or below it (largest cohorts first)."""
        hits = sorted((r for r in self.results.values() if r.code and (r.code == code or r.code.startswith(code + "."))),
                      key=lambda r: -r.n_reactions)
        out = []
        for r in hits:
            c = self.cohorts_by_id.get(r.cohort_id)
            if c and c.shown:
                out.append(self.reactions[c.shown[0]])
            if len(out) == n:
                break
        return out

    def load(self) -> None:
        state = _load_checkpoint(self.checkpoint, self.fingerprint)
        self.results = {cid: CohortResult(**r) for cid, r in state["results"].items()}
        self.added, self.rejected = dict(state["added"]), [tuple(x) for x in state["rejected"]]
        self.llm.records = list(state["calls"])
        self.merges = list(state.get("merges") or [])
        self.waves_done = int(state.get("waves_done") or 0)
        self.inflight, self.cache = state.get("inflight"), state["cache"]
        self.routes = dict(state.get("routes") or {})
        self.flat = {**self.base, **self.added}

    def save(self) -> None:
        _save_checkpoint(self.checkpoint, self.fingerprint, self.results, self.added, self.rejected,
                         self.llm.records, self.llm.cache_state(), merges=self.merges, waves_done=self.waves_done,
                         inflight=self.inflight, routes=self.routes)

    def spent(self) -> float:
        return sum(r.get("cost_usd") or 0.0 for r in self.llm.records) + self.llm.storage_cost_so_far()

    def recent(self, n: int = 10) -> list[dict]:
        return [r for r in self.llm.records if r.get("kind") == "generate"
                and not str(r.get("label", "")).startswith(("curate", "router"))][-n:]

    def merge_answer(self, batch: list[Cohort], data: dict | None) -> list[str]:
        """Merge one call's proposed lines and assign its cohorts; returns the new codes."""
        lines = [(ln["code"], ln["label"]) for ln in (data or {}).get("new_lines", []) if ln.get("code") and ln.get("label")]
        self.flat, new, remap, rej = merge_lines(self.flat, lines)
        self.added.update(new)
        self.rejected += rej
        _assign(batch, data, self.flat, self.base, remap, self.results)
        return list(new)

    def clean(self, new_codes: list[str], cohort_ids: list[str]) -> None:
        """Cleaning pass over `new_codes`; cohorts in `cohort_ids` follow the merges."""
        n0 = len(self.merges)
        remap = clean(self.curator, self.flat, self.added, new_codes, self.curate, self.merges, examples=self.examples)
        if not remap:
            return
        for cid in cohort_ids:
            r = self.results.get(cid)
            if r and r.code and is_code(r.code):
                code = resolve(r.code, remap)
                if code != r.code:
                    r.code = code
                    r.decision = "existing" if code in self.base else "extend"
                    r.class_path = " > ".join(path_names(code, self.flat))
        self.log(f"  cleaning: {len(self.merges) - n0} merges")


def _interactive(run: _Run, system: str, batch: list[Cohort], reactions: list[str], additions: dict[str, str],
                 schema: dict = SCHEMA) -> tuple[list[tuple[list[Cohort], dict | None]], str | None]:
    """One call; an unparseable answer for several cohorts is retried as two halves."""
    text, rec = run.llm.generate_json(system, render_batch(batch, reactions, additions), schema,
                                      label=",".join(c.id for c in batch))
    if rec.get("error"):
        return [], rec["error"]
    data = _parse(text)
    if data is None and len(batch) > 1:
        run.log(f"  call for {len(batch)} cohorts failed ({rec.get('finish_reason')}), splitting")
        half = len(batch) // 2
        a, err = _interactive(run, system, batch[:half], reactions, additions, schema)
        if err:
            return a, err
        b, err = _interactive(run, system, batch[half:], reactions, additions, schema)
        return a + b, err
    return _complete(run, system, batch, data, reactions, additions, schema)


def _complete(run: _Run, system: str, batch: list[Cohort], data: dict | None, reactions: list[str],
              additions: dict[str, str], schema: dict = SCHEMA):
    """Keep the answered cohorts of a partial answer and ask again for the ones it left out (a
    long thinking phase can exhaust the output budget after a few cohorts)."""
    if data is None or len(batch) == 1:
        return [(batch, data)], None
    answered = {x.get("cohort_id") for x in data.get("cohorts", [])}
    keep = [c for k, c in enumerate(batch, 1) if f"K{k}" in answered]
    missing = [c for k, c in enumerate(batch, 1) if f"K{k}" not in answered]
    if not missing:
        return [(batch, data)], None
    run.log(f"  answer covered {len(keep)}/{len(batch)} cohorts, asking again for {len(missing)}")
    # keep the answered part as a sub-batch with renumbered cohort ids
    local = {f"K{k}": f"K{i}" for i, (k, c) in enumerate(((k, c) for k, c in enumerate(batch, 1)
                                                         if f"K{k}" in answered), 1)}
    sub = {"cohorts": [{**x, "cohort_id": local[x["cohort_id"]]} for x in data["cohorts"] if x.get("cohort_id") in local],
           "new_lines": data.get("new_lines", [])}
    out = [(keep, sub)] if keep else []
    more, err = _interactive(run, system, missing, reactions, additions, schema)
    return out + more, err


def _run_sequential(run: _Run, todo: list[Cohort], reactions: list[str], system: str, per_call: int,
                    budget: float | None, deadline: float | None, n_total: int) -> str:
    batches = [todo[i:i + per_call] for i in range(0, len(todo), per_call)]
    if batches and (len(batches) > 1 or run.cache):
        if not (run.cache and run.llm.attach_cache(run.cache, system, CACHE_TTL_S)):
            run.llm.open_cache(system, CACHE_TTL_S)
    for k, batch in enumerate(batches):
        recent = run.recent(5)
        est_cost = 1.5 * max(0.4, sum(r.get("cost_usd") or 0 for r in recent) / max(1, len(recent)))
        est_s = max(300.0, sum(r.get("latency_s") or 0 for r in recent) / max(1, len(recent)) * 1.5)
        if budget is not None and run.spent() + est_cost > budget:
            return "budget"
        if deadline is not None and time.time() + est_s > deadline:
            return "time"
        if run.llm.cache_name:
            run.llm.refresh_cache(CACHE_TTL_S)
        if not run.llm.cache_name and k < len(batches) - 1:
            run.llm.open_cache(system, CACHE_TTL_S)
        answers, err = _interactive(run, system, batch, reactions, run.added)
        new = []
        for sub, data in answers:
            new += run.merge_answer(sub, data)
        if err:
            run.save()
            run.log(f"  API error, stopping: {err}")
            return "error"
        run.clean(new, [c.id for c in batch])
        run.log(f"  {len(run.results)}/{n_total} cohorts, +{len(new)} lines (total ${run.spent():.2f})", flush=True)
        run.save()
    return "complete"


def _run_waves(run: _Run, todo: list[Cohort], reactions: list[str], per_call: int, budget: float | None,
               deadline: float | None, mode: str, parallel: int, wave_batches: int, poll_s: int,
               n_total: int, first_wave: int = 2) -> str:
    by_id = {c.id: c for c in todo}
    if run.inflight:  # a Batch API wave submitted by an earlier process
        status = _finish_batch_wave(run, by_id, reactions, per_call, poll_s, deadline, n_total)
        if status != "done":
            return status
        todo = [c for c in todo if c.id not in run.results]
    while todo:
        n = min(wave_batches, first_wave * 2 ** run.waves_done)
        recent = run.recent(10)
        if recent:  # measured; the 1.5x margin below covers variation
            per_batch = max(0.02, sum(r.get("cost_usd") or 0 for r in recent) / len(recent))
        else:
            per_batch = 0.2 if mode == "batch" else 0.4
        overhead = 0.3 + 0.05 * min(30, 3 * n)  # cache creation + curator calls
        if budget is not None:
            while n > 0 and run.spent() + 1.5 * n * per_batch + overhead > budget:
                n -= 1
            if n == 0:
                return "budget"
        lat = max(60.0, sum(r.get("latency_s") or 0 for r in recent if r.get("latency_s")) / max(1, len(recent)))
        if mode == "parallel" and deadline is not None and \
                time.time() + 1.5 * lat * -(-n // parallel) + 120 > deadline:
            return "time"
        wave = todo[:n * per_call]
        batches = [wave[i:i + per_call] for i in range(0, len(wave), per_call)]
        system = system_prompt(run.flat)  # the taxonomy with every earlier addition folded in
        if len(batches) > 1 or mode == "batch":
            run.llm.open_cache(system, BATCH_CACHE_TTL_S if mode == "batch" else CACHE_TTL_S)
        t_wave = time.time()
        if mode == "parallel":
            with ThreadPoolExecutor(max_workers=min(parallel, len(batches))) as ex:
                outs = list(ex.map(lambda b: _interactive(run, system, b, reactions, {}), batches))
            status = _merge_wave(run, batches, outs, system, reactions, n_total, t_wave)
        else:
            users = [render_batch(b, reactions, {}) for b in batches]
            jobs = run.llm.submit_batch(system, users, SCHEMA, label=f"arc-wave{run.waves_done + 1}")
            run.inflight = {"jobs": jobs, "batches": [[c.id for c in b] for b in batches], "submitted": t_wave}
            run.save()
            run.log(f"  wave {run.waves_done + 1}: {len(batches)} calls submitted as {len(jobs)} batch job(s)")
            status = _finish_batch_wave(run, by_id, reactions, per_call, poll_s, deadline, n_total)
        if status != "done":
            return status
        todo = [c for c in todo if c.id not in run.results]
    return "complete"


def _finish_batch_wave(run: _Run, by_id: dict[str, Cohort], reactions: list[str], per_call: int, poll_s: int,
                       deadline: float | None, n_total: int) -> str:
    inf = run.inflight
    batches = [[by_id[cid] for cid in ids] for ids in inf["batches"]]
    system = system_prompt(run.flat)
    if not run.llm.cache_name and run.cache:
        run.llm.attach_cache(run.cache, system, BATCH_CACHE_TTL_S)
    if run.llm.wait_batches(inf["jobs"], poll_s, deadline, BATCH_CACHE_TTL_S) == "time":
        return "time"
    results = run.llm.batch_results(inf["jobs"], label=f"wave{run.waves_done + 1}")
    if all(rec.get("error") for _t, rec in results):
        run.inflight = None
        run.save()
        run.log(f"  batch wave failed: {results[0][1]['error'] if results else 'no results'}")
        return "error"
    outs, retried = [], 0
    for batch, (text, rec) in zip(batches, results):
        data = _parse(text) if not rec.get("error") else None
        if data is None:  # failed or unusable batch answer: redo it as a normal call (schema enforced)
            retried += 1
            outs.append(_interactive(run, system, batch, reactions, {}))
        else:
            outs.append(_complete(run, system, batch, data, reactions, {}))
    if retried:
        run.log(f"  {retried}/{len(batches)} batch answers unusable, redone interactively")
    run.inflight = None
    return _merge_wave(run, batches, outs, system, reactions, n_total, inf["submitted"])


def _merge_wave(run: _Run, batches, outs, system, reactions, n_total, t_wave) -> str:
    new, ids, errors = [], [], 0
    for answers, err in outs:
        errors += bool(err)
        for sub, data in answers:
            new += run.merge_answer(sub, data)
            ids += [c.id for c in sub]
    run.clean(new, ids)
    run.llm.close_cache()
    run.waves_done += 1
    run.save()
    run.log(f"  wave {run.waves_done}: {len(batches)} calls, {len(ids)} cohorts, +{len(new)} lines, "
            f"{errors} failed calls, {time.time() - t_wave:.0f}s; {len(run.results)}/{n_total} cohorts, "
            f"total ${run.spent():.2f}", flush=True)
    if errors > len(batches) / 2:
        return "error"
    return "done"


def _run_routed(run: _Run, todo: list[Cohort], reactions: list[str], per_call: int, budget: float | None,
                deadline: float | None, parallel: int, wave_batches: int, n_total: int, chunk: int,
                router_level: str, mode: str = "parallel", poll_s: int = 60, first_wave: int = 2,
                preroute: int = 0) -> str:
    """Waves with routing (see `classify`); the classifier calls of a wave run in parallel or
    as Batch API jobs (one routed system prompt per request, no explicit cache)."""
    by_id = {c.id: c for c in todo}
    if run.inflight:  # a Batch API wave submitted by an earlier process
        status = _finish_routed_batch(run, by_id, reactions, poll_s, deadline, n_total)
        if status != "done":
            return status
        todo = [c for c in todo if c.id not in run.results]
    if preroute and any(c.id not in run.routes for c in todo[:preroute]):
        t = time.time()
        err = _route(run, todo[:preroute], reactions, chunk, router_level, parallel, mode, poll_s, deadline)
        run.save()
        if err:
            run.log(f"  pre-routing stopped: {err}")
            return "time" if err == "time" else "error"
        run.log(f"  pre-routed {min(preroute, len(todo))} cohorts in {time.time() - t:.0f}s, total ${run.spent():.2f}",
                flush=True)
    deferred: dict[str, int] = defaultdict(int)
    last_wave_s = 1800.0  # batch mode: a wave (routing + classification) takes about this long
    while todo:
        n = min(wave_batches, first_wave * 2 ** run.waves_done)
        recent = run.recent(10)
        per_batch = max(0.02, sum(r.get("cost_usd") or 0 for r in recent) / len(recent)) if recent \
            else (0.1 if mode == "batch" else 0.2)
        overhead = 0.1 + 0.05 * min(30, 3 * n) + 0.01 * n  # curator and router calls
        if budget is not None:
            while n > 0 and run.spent() + 1.5 * n * per_batch + overhead > budget:
                n -= 1
            if n == 0:
                return "budget"
        lat = max(60.0, sum(r.get("latency_s") or 0 for r in recent if r.get("latency_s")) / max(1, len(recent)))
        if mode == "parallel" and deadline is not None and time.time() + 3 * lat * -(-n // parallel) + 120 > deadline:
            return "time"
        if mode == "batch" and deadline is not None and time.time() + 1.5 * last_wave_s > deadline:
            return "time"
        t_wave = time.time()
        wave = todo[:n * per_call]
        err = _route(run, wave, reactions, chunk, router_level, parallel, mode, poll_s, deadline)
        if err == "time":
            run.save()
            return "time"
        if err:
            run.save()
            run.log(f"  routing failed, stopping: {err}")
            return "error"
        groups: dict[str, list[Cohort]] = defaultdict(list)
        for c in wave:
            l2 = run.routes[c.id][0]
            if l2 is None:
                run.results[c.id] = CohortResult(c.id, c.key, len(c.members), "failed", "", "",
                                                 note="the router gave no level 2 sub class")
            else:
                groups[l2].append(c)
        last = len(wave) == len(todo)
        batches, waiting = [], []
        for l2, cs in groups.items():
            full = len(cs) - len(cs) % per_call
            batches += [(l2, cs[i:i + per_call]) for i in range(0, full, per_call)]
            rest = cs[full:]
            if rest and (last or max(deferred[c.id] for c in rest) >= 2):
                batches.append((l2, rest))
            elif rest:
                waiting.append((l2, rest))
        if not batches:  # nothing filled up: send the partial calls anyway
            batches, waiting = waiting, []
        for _l2, rest in waiting:  # a sub class's partial call waits (at most twice) for more cohorts
            for c in rest:
                deferred[c.id] += 1
        if mode == "batch":
            systems = {l2: routed_prompt(run.flat, l2) for l2 in {b[0] for b in batches}}
            busy = _busy(batches, CACHE_MIN_CALLS["batch"])
            run.llm.open_caches([systems[l2] for l2 in busy], ROUTED_BATCH_CACHE_TTL_S)
            jobs = run.llm.submit_batch([systems[l2] for l2, _b in batches],
                                        [render_batch(b, reactions, {}) for _l2, b in batches], SCHEMA_ROUTED,
                                        label=f"arc-routed-wave{run.waves_done + 1}")
            run.inflight = {"jobs": jobs, "batches": [[l2, [c.id for c in b]] for l2, b in batches],
                            "submitted": time.time(),
                            "caches": {l2: run.llm.caches[systems[l2]] for l2 in busy if systems[l2] in run.llm.caches}}
            run.save()
            run.log(f"  wave {run.waves_done + 1}: {len(batches)} calls submitted as {len(jobs)} batch job(s)")
            status = _finish_routed_batch(run, by_id, reactions, poll_s, deadline, n_total)
        else:
            status = _routed_wave(run, batches, reactions, parallel, n_total)
        if status != "done":
            return status
        last_wave_s = time.time() - t_wave
        todo = [c for c in todo if c.id not in run.results]
    return "complete"


def _finish_routed_batch(run: _Run, by_id: dict[str, Cohort], reactions: list[str], poll_s: int,
                         deadline: float | None, n_total: int) -> str:
    inf = run.inflight
    batches = [(l2, [by_id[cid] for cid in ids]) for l2, ids in inf["batches"]]
    systems = {l2: routed_prompt(run.flat, l2) for l2 in {b[0] for b in batches}}
    if not run.llm.caches and inf.get("caches"):  # resumed: the wave's caches still exist (or expired)
        run.llm.attach_caches({systems[l2]: c for l2, c in inf["caches"].items()})
    if run.llm.wait_batches(inf["jobs"], poll_s, deadline) == "time":
        return "time"
    n0 = len(run.llm.records)
    results = run.llm.batch_results(inf["jobs"], label=f"routed-wave{run.waves_done + 1}")
    if all(rec.get("error") for _t, rec in results):
        run.llm.close_caches()
        run.inflight = None
        run.save()
        run.log(f"  batch wave failed: {results[0][1]['error'] if results else 'no results'}")
        return "error"
    parsed = [_parse(text) if not rec.get("error") else None for text, rec in results]
    bad = sum(d is None for d in parsed)
    redo = bad <= BATCH_REDO_MAX * len(batches)  # many failures (an expired job, lost caches): requeue instead
    outs = []
    for (l2, batch), data in zip(batches, parsed):
        if data is None:
            outs.append(_interactive(run, systems[l2], batch, reactions, {}, SCHEMA_ROUTED) if redo else ([], None))
        else:
            outs.append(_complete(run, systems[l2], batch, data, reactions, {}, SCHEMA_ROUTED))
    if bad:
        run.log(f"  {bad}/{len(batches)} batch answers unusable, " + ("redone as normal calls" if redo else
                                                                       "requeued for a later wave"))
    run.llm.close_caches()
    run.inflight = None
    return _merge_routed(run, batches, outs, inf["submitted"], n0, n_total, n_caches=len(inf.get("caches") or {}))


def _route(run: _Run, cohorts: list[Cohort], reactions: list[str], chunk: int, level: str, workers: int,
           mode: str = "parallel", poll_s: int = 60, deadline: float | None = None) -> str | None:
    """Gives every cohort without one a level 2 route (None if the router names no valid one).
    In batch mode the router calls go through the Batch API first (half price), and only the
    cohorts they leave out are asked interactively. Returns an API error, "time", or None."""
    need = [c for c in cohorts if c.id not in run.routes]
    if not need:
        return None
    system = router_prompt(run.flat)
    l2s = {k for k in run.flat if k.count(".") == 1}

    def user(batch: list[Cohort]) -> str:
        return render_batch([Cohort(c.id, c.key, c.members, c.shown[:3]) for c in batch], reactions, {})

    def parse(text: str, batch: list[Cohort]) -> dict[str, str]:
        try:
            data = json.loads(text) if text else {}
        except json.JSONDecodeError:
            data = {}
        got = {}
        for x in data.get("routes", []) if isinstance(data, dict) else []:
            k = str(x.get("cohort_id", "")).strip()
            l2 = ".".join(str(x.get("level2", "")).strip().split(".")[:2])
            if k[1:].isdigit() and 1 <= int(k[1:]) <= len(batch) and l2 in l2s:
                got[batch[int(k[1:]) - 1].id] = l2
        return got

    def ask(batch: list[Cohort]) -> tuple[dict[str, str], str | None]:
        text, rec = run.llm.generate_json(system, user(batch), ROUTE_SCHEMA, label=f"router {len(batch)}",
                                          thinking_level=level)
        return parse(text, batch), rec.get("error")

    errors = []
    sizes = (chunk, max(1, chunk // 4))  # cohorts a call left out are asked again in smaller calls
    if len(need) > chunk:
        run.llm.open_caches([system], ROUTED_BATCH_CACHE_TTL_S if mode == "batch" else CACHE_TTL_S)
    if mode == "batch" and len(need) > chunk:
        parts = [need[i:i + chunk] for i in range(0, len(need), chunk)]
        jobs = run.llm.submit_batch(system, [user(b) for b in parts], ROUTE_SCHEMA, label="arc-router",
                                    thinking_level=level)
        if run.llm.wait_batches(jobs, poll_s, deadline) == "time":
            run.llm.close_caches()
            return "time"
        for b, (text, rec) in zip(parts, run.llm.batch_results(jobs, label="router-batch")):
            run.routes.update({cid: [l2, 0] for cid, l2 in parse(text, b).items()} if not rec.get("error") else {})
        left = sum(c.id not in run.routes for c in need)
        if left > max(2 * chunk, 0.05 * len(need)):  # the job largely failed or expired: resubmit later
            run.llm.close_caches()
            return f"router batch left {left}/{len(need)} cohorts unrouted"
        sizes = sizes[1:]
    for size in sizes:
        todo = [c for c in need if c.id not in run.routes]
        if not todo:
            break
        parts = [todo[i:i + size] for i in range(0, len(todo), size)]
        with ThreadPoolExecutor(max_workers=min(workers, len(parts))) as ex:
            for got, err in ex.map(ask, parts):
                run.routes.update({cid: [l2, 0] for cid, l2 in got.items()})
                errors += [err] if err else []
    run.llm.close_caches()
    if errors and any(c.id not in run.routes for c in need):
        return errors[0]
    for c in need:
        run.routes.setdefault(c.id, [None, 0])
    return None


def _routed_wave(run: _Run, batches: list[tuple[str, list[Cohort]]], reactions: list[str], parallel: int,
                 n_total: int) -> str:
    t0, n0 = time.time(), len(run.llm.records)
    systems = {l2: routed_prompt(run.flat, l2) for l2 in {b[0] for b in batches}}
    run.llm.open_caches([systems[l2] for l2 in _busy(batches, CACHE_MIN_CALLS["parallel"])], CACHE_TTL_S)
    try:
        with ThreadPoolExecutor(max_workers=min(parallel, len(batches))) as ex:
            outs = list(ex.map(lambda b: _interactive(run, systems[b[0]], b[1], reactions, {}, SCHEMA_ROUTED),
                               batches))
    finally:
        run.llm.close_caches()
    return _merge_routed(run, batches, outs, t0, n0, n_total)


def _busy(batches: list[tuple[str, list[Cohort]]], min_calls: int) -> list[str]:
    """Sub classes with at least `min_calls` calls in this wave."""
    counts: dict[str, int] = defaultdict(int)
    for l2, _b in batches:
        counts[l2] += 1
    return [l2 for l2, k in counts.items() if k >= min_calls]


def _merge_routed(run: _Run, batches: list[tuple[str, list[Cohort]]], outs, t0: float, n0: int,
                  n_total: int, n_caches: int | None = None) -> str:
    """Merge a routed wave: keep new lines inside each call's sub class, requeue cohorts sent
    to another sub class, clean, checkpoint."""
    new, ids, errors, rerouted = [], [], 0, 0
    for (l2, _batch), (answers, err) in zip(batches, outs):
        errors += bool(err)
        for sub, data in answers:
            targets = _reroute_targets(sub, data, l2, run.flat)
            if data:
                lines = data.get("new_lines", [])
                keep = [ln for ln in lines if str(ln.get("code", "")).startswith(l2 + ".")]
                run.rejected += [(str(ln.get("code", "")), str(ln.get("label", "")), f"outside the routed sub class {l2}")
                                 for ln in lines if ln not in keep]
                data = {**data, "new_lines": keep}
            new += run.merge_answer(sub, data)
            for c in sub:
                if c.id in targets:
                    tgt, hops = targets[c.id], run.routes[c.id][1] + 1
                    if tgt and hops <= MAX_REROUTES:
                        run.results.pop(c.id, None)
                        run.routes[c.id] = [tgt, hops]
                        rerouted += 1
                        continue
                    r = run.results[c.id]
                    r.decision, r.code, r.class_path = "failed", "", ""
                    r.note = f"sent to another level 2 sub class ({tgt or 'none named'}) after {hops - 1} reroutes"
                if c.id in run.results:
                    run.results[c.id].branch = l2
                    ids.append(c.id)
    run.clean(new, ids)
    run.waves_done += 1
    run.save()
    recs = [r for r in run.llm.records[n0:] if r.get("kind") == "generate"
            and not str(r.get("label", "")).startswith(("curate", "router"))]
    prompt = sum(r.get("prompt_tokens") or 0 for r in recs)
    cached = sum(r.get("cached_tokens") or 0 for r in recs) / prompt if prompt else 0.0
    caches = n_caches if n_caches is not None else sum(r.get("kind") == "cache_create" for r in run.llm.records[n0:])
    run.log(f"  wave {run.waves_done}: {len(batches)} calls over {len({b[0] for b in batches})} sub classes "
            f"({caches} cached explicitly), {len(ids)} cohorts, "
            f"{rerouted} rerouted, +{len(new)} lines, {errors} failed calls, {cached:.0%} of input cached, "
            f"{time.time() - t0:.0f}s; {len(run.results)}/{n_total} cohorts, total ${run.spent():.2f}", flush=True)
    if errors > len(batches) / 2:
        return "error"
    return "done"


def _reroute_targets(sub: list[Cohort], data: dict | None, l2: str, flat: dict[str, str]) -> dict[str, str | None]:
    """Cohorts the classifier sent elsewhere ("other_branch", or a code outside the routed sub
    class) -> the level 2 code named (None if it is not a valid other level 2 code)."""
    out: dict[str, str | None] = {}
    by_local = {x.get("cohort_id"): x for x in (data or {}).get("cohorts", [])}
    for k, c in enumerate(sub, 1):
        x = by_local.get(f"K{k}")
        if not x:
            continue
        code, dec = str(x.get("assigned_code") or "").strip(), x.get("decision")
        outside = is_code(code) and not (code == l2 or code.startswith(l2 + "."))
        if dec == "other_branch" or (dec in ("existing", "extend") and outside):
            tgt = ".".join(code.split(".")[:2]) if is_code(code) else ""
            out[c.id] = tgt if tgt in flat and tgt.count(".") == 1 and tgt != l2 else None
    return out


def _fingerprint(system: str, cohorts: list[Cohort], reactions: list[str], *settings) -> str:
    h = hashlib.sha256(system.encode())
    h.update(json.dumps([settings, [(c.id, c.key, [reactions[i] for i in c.shown]) for c in cohorts]]).encode())
    return h.hexdigest()


def _load_checkpoint(path, fingerprint: str) -> dict:
    empty = {"results": {}, "added": {}, "rejected": [], "calls": [], "cache": None}
    if path is None or not Path(path).exists():
        return empty
    state = json.loads(Path(path).read_text())
    if state.get("fingerprint") != fingerprint:
        raise ValueError(f"checkpoint {path} belongs to a different input or settings; move it away to start over")
    return {**empty, **state}


def _save_checkpoint(path, fingerprint, results, added, rejected, calls, cache, **extra) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fingerprint": fingerprint, "results": {k: asdict(v) for k, v in results.items()},
                               "added": added, "rejected": rejected, "calls": calls, "cache": cache, **extra}))
    tmp.replace(p)


def _parse(text: str) -> dict | None:
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) and isinstance(data.get("cohorts"), list) else None
    except (json.JSONDecodeError, TypeError):
        return None


def _assign(batch: list[Cohort], data: dict | None, flat: dict, base: dict, remap: dict,
            results: dict[str, CohortResult]) -> None:
    by_local = {x.get("cohort_id"): x for x in (data or {}).get("cohorts", [])}
    for k, c in enumerate(batch, 1):
        x = by_local.get(f"K{k}")
        r = CohortResult(c.id, c.key, len(c.members), "failed", "", "")
        if x is None:
            r.note = "no answer for this cohort"
        elif x.get("decision") == "not_a_reaction":
            r.decision = "not_a_reaction"
            r.invalid_reason = str(x.get("invalid_reason", "") or "")
        else:
            raw = (x.get("assigned_code") or "").strip()
            # renumbering only concerns codes the model proposed as new, not existing ones they shadowed
            code = remap_code(raw, remap) if is_code(raw) and x.get("decision") == "extend" else raw
            r.raw_code = raw
            if code in flat and is_code(code):
                r.code = code
                r.decision = "existing" if code in base else "extend"
                r.class_path = " > ".join(path_names(code, flat))
            else:
                r.note = f"assigned code {raw!r} is not in the taxonomy"
        if x is not None:
            r.core_transformation = x.get("core_transformation", "")
            r.rationale = x.get("rationale", "")
        results[c.id] = r
