"""Cleaning of newly added taxonomy lines after each call (sequential mode) or
each wave (parallel / batch modes).

1. Deterministic: a new line whose label equals a sibling's (same parent),
   ignoring case, spacing and punctuation, is merged into that sibling,
   preferring an older line, then the lower code. Nothing fuzzier: in chemistry
   names one word is the class ("Boc sulfoximine" vs "Boc sulfonamide").
2. LLM curator (optional): one call per level-2 branch that received new lines.
   The model may only merge a new line into a same-level duplicate; it cannot
   rename, move or create anything.

A merge moves the new line's descendants under the surviving line (renumbered,
or merged again when a near-identical child already exists) and is recorded in
the returned remap (old code -> surviving code), so cohort assignments follow.
"""

from __future__ import annotations

import difflib
import json
from concurrent.futures import ThreadPoolExecutor
from importlib import resources

from .taxonomy import code_key, remap_code, same_label

DECISIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"code": {"type": "string"}, "duplicate_of": {"type": "string"},
                               "reason": {"type": "string"}},
                "required": ["code", "duplicate_of", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["decisions"],
    "additionalProperties": False,
}
MAX_SIBLINGS = 80     # all siblings when there are fewer, else the lexically closest ones
MAX_LOOKALIKES = 15   # same-level lines elsewhere in the branch, by lexical similarity


def _parent(code: str) -> str:
    return code.rsplit(".", 1)[0]


def _children(flat: dict[str, str], code: str) -> list[str]:
    depth = code.count(".") + 1
    return sorted((c for c in flat if c.startswith(code + ".") and c.count(".") == depth), key=code_key)


def _next_free(flat: dict[str, str], parent: str, retired=()) -> str:
    """Next integer under `parent`, never reusing a code that was merged away (`retired`):
    a reused number would make a later chain of merges ambiguous."""
    depth = parent.count(".") + 1
    used = [int(c.rsplit(".", 1)[1]) for c in list(_children(flat, parent)) + [r for r in retired
            if r.startswith(parent + ".") and r.count(".") == depth] if c.rsplit(".", 1)[1].isdigit()]
    return f"{parent}.{max(used, default=0) + 1}"


def merge_into(flat: dict[str, str], added: dict[str, str], src: str, dst: str, remap: dict[str, str],
               log: list[dict] | None = None) -> None:
    """Merge the new line `src` (and its subtree) into `dst`, in place. Children of `src` with
    an identically labelled child under `dst` are merged into it (logged as "cascade")."""
    for child in _children(flat, src):
        twin = next((d for d in _children(flat, dst) if same_label(flat[d], flat[child])), None)
        if twin:
            if log is not None:
                log.append({"from": child, "into": twin, "label": flat[child], "into_label": flat[twin],
                            "by": "cascade", "reason": f"identical child of {src}, merged into {dst}"})
            merge_into(flat, added, child, twin, remap, log)
        else:
            new = _next_free(flat, dst, remap)
            for c in sorted((c for c in flat if c == child or c.startswith(child + ".")), key=code_key):
                moved = new + c[len(child):]
                flat[moved] = flat.pop(c)
                if c in added:
                    added[moved] = added.pop(c)
                remap[c] = moved
    flat.pop(src, None)
    added.pop(src, None)
    remap[src] = dst


def dedupe(flat: dict[str, str], added: dict[str, str], new_codes: list[str], log: list[dict]) -> dict[str, str]:
    """Deterministic pass over `new_codes` (lines added by the last call or wave)."""
    remap: dict[str, str] = {}
    fresh = set(new_codes)
    for code in sorted(new_codes, key=lambda c: (c.count("."), code_key(c))):
        if code not in flat or code not in added:
            continue  # already merged away
        sibs = [s for s in _children(flat, _parent(code)) if s != code and same_label(flat[s], flat[code])]
        sibs = [s for s in sibs if s not in fresh or code_key(s) < code_key(code)]
        if sibs:
            dst = sorted(sibs, key=lambda s: (s in fresh, code_key(s)))[0]
            log.append({"from": code, "into": dst, "label": flat[code], "into_label": flat[dst],
                        "by": "deterministic", "reason": "identical sibling label"})
            merge_into(flat, added, code, dst, remap, log)
    return remap


def _system() -> str:
    p = resources.files("agentic_reaction_classifier.prompts")
    rules = p.joinpath("rules.md").read_text("utf-8").strip()
    return p.joinpath("curate.md").read_text("utf-8").strip().replace("{{TAXONOMY_RULES}}", rules)


def _is_cond(label: str) -> bool:
    return label.strip().lower().startswith("cond:")


def _candidates(flat: dict[str, str], code: str, l2: str, fresh: set[str]) -> list[str]:
    """Siblings of `code` plus its closest same-level look-alikes elsewhere in the branch."""
    depth = code.count(".")
    sibs = [c for c in _children(flat, _parent(code)) if c != code]
    label = flat[code].lower()
    score = lambda c: difflib.SequenceMatcher(None, label, flat[c].lower()).ratio()  # noqa: E731
    if len(sibs) > MAX_SIBLINGS:
        sibs = sorted(sibs, key=score, reverse=True)[:MAX_SIBLINGS]
    if _is_cond(flat[code]):  # a condition line only means something under its own parent: siblings only
        return sorted(sibs, key=code_key)
    pool = [c for c in flat if c.startswith(l2 + ".") and c.count(".") == depth and c != code
            and _parent(c) != _parent(code)]
    looks = sorted(pool, key=score, reverse=True)[:MAX_LOOKALIKES]
    return sorted(set(sibs) | set(looks), key=code_key)


def curate_llm(llm, flat: dict[str, str], added: dict[str, str], new_codes: list[str], log: list[dict],
               workers: int = 8, examples=None) -> dict[str, str]:
    """One curator call per level-2 branch with new lines: a decision for each new line.
    `examples(code)` returns reactions assigned to a line, shown to the model with it."""
    fresh = [c for c in new_codes if c in flat and c in added]
    branches = sorted({".".join(c.split(".")[:2]) for c in fresh}, key=code_key)
    if not branches:
        return {}
    system = _system()
    fresh_set = set(fresh)
    allowed: dict[str, set[str]] = {}

    def tag(c: str) -> str:
        return "[NEW]" if c in fresh_set else "[EXISTING]"

    def ask(l2: str):
        blocks = []
        for code in sorted((c for c in fresh if c.startswith(l2 + ".")), key=code_key):
            cands = _candidates(flat, code, l2, fresh_set)
            allowed[code] = set(cands)
            path = " > ".join(flat.get(".".join(code.split(".")[:n]), "?") for n in range(2, code.count(".") + 1))
            ex = "\n".join(f"R{i}: {r}" for i, r in enumerate((examples(code) if examples else [])[:3], 1))
            blocks.append(f'<new_line code="{code}" parent="{path}">{flat[code]}\n'
                          + (f"<examples>\n{ex}\n</examples>\n" if ex else "")
                          + "<candidates>\n" + "\n".join(f"{c} {flat[c]} {tag(c)}" for c in cands)
                          + "\n</candidates>\n</new_line>")
        return llm.generate_json(system, "\n".join(blocks), DECISIONS_SCHEMA, label=f"curate {l2}")

    with ThreadPoolExecutor(max_workers=min(workers, len(branches))) as ex:
        answers = list(ex.map(ask, branches))
    decisions = []
    for text, _rec in answers:
        try:
            decisions += [d for d in json.loads(text).get("decisions", []) if d.get("duplicate_of")]
        except (json.JSONDecodeError, AttributeError, TypeError):
            continue
    remap: dict[str, str] = {}
    for d in sorted(decisions, key=lambda d: (str(d.get("code", "")).count("."), code_key(str(d.get("code", "0"))))):
        orig, target = str(d["code"]).strip(), str(d["duplicate_of"]).strip()
        if target not in allowed.get(orig, set()):
            continue
        src, dst = remap_code(orig, remap), remap_code(target, remap)
        ok = (src in flat and src in added and dst in flat and src != dst and src.count(".") == dst.count(".")
              and not dst.startswith(src + ".") and not src.startswith(dst + ".")
              and not (_is_cond(flat[src]) and _parent(src) != _parent(dst)))  # cond: lines merge within a parent only
        if ok:
            log.append({"from": src, "into": dst, "label": flat[src], "into_label": flat[dst],
                        "by": "llm", "reason": str(d.get("reason", ""))})
            merge_into(flat, added, src, dst, remap, log)
    return remap


def clean(llm, flat: dict[str, str], added: dict[str, str], new_codes: list[str], mode: str,
          log: list[dict], examples=None) -> dict[str, str]:
    """Run the cleaning passes for `mode` ("off", "deterministic", "llm"); returns the combined remap."""
    if mode == "off" or not new_codes:
        return {}
    remap = dedupe(flat, added, new_codes, log)
    if mode == "llm":
        survivors = [remap_code(c, remap) for c in new_codes]
        for k, v in curate_llm(llm, flat, added, survivors, log, examples=examples).items():
            remap[k] = v
        remap = {k: resolve(v, remap) for k, v in remap.items()}
    return remap


def resolve(code: str, remap: dict[str, str]) -> str:
    """Follow merges until stable (a merge target may itself have been merged later)."""
    for _ in range(20):
        nxt = remap_code(code, remap)
        if nxt == code:
            break
        code = nxt
    return code
