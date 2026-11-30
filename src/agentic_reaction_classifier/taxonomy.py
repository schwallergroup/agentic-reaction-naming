"""The ReactionClassifier taxonomy: flat `code -> name` dict (the format of
`reactionclassifier/data/taxonomy.json`), its prompt rendering, and the merge
of model-proposed lines into it."""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

# Level-1 names (the flat taxonomy starts at level 2).
L1_NAMES = {
    "1": "Heteroatom alkylation and arylation",
    "2": "Acylation and related processes",
    "3": "C–C bond formation",
    "4": "Heterocycle formation",
    "5": "Protections",
    "6": "Reductions",
    "7": "Oxidations",
    "8": "Functional group interconversion (FGI)",
    "9": "Functional group addition (FGA)",
}


def load_taxonomy(path: str | Path | None = None) -> dict[str, str]:
    """The bundled RC taxonomy (14,060 codes), or a `code -> name` JSON at `path`."""
    if path is None:
        text = resources.files("agentic_reaction_classifier.data").joinpath("taxonomy.json").read_text("utf-8")
    else:
        text = Path(path).read_text("utf-8")
    return json.loads(text)


def code_key(code: str) -> tuple:
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in code.split("."))


def is_code(s: str) -> bool:
    parts = s.split(".")
    return len(parts) >= 2 and all(p.isdigit() for p in parts)


def render(flat: dict[str, str]) -> str:
    """Every `code name` line in code order, with a level-1 header per block."""
    out, current = [], None
    for code in sorted(flat, key=code_key):
        l1 = code.split(".")[0]
        if l1 != current:
            if out:
                out.append("")
            out.append(f"{l1} {L1_NAMES.get(l1, '')}".rstrip())
            current = l1
        out.append(f"{code} {flat[code]}")
    return "\n".join(out)


def path_names(code: str, flat: dict[str, str]) -> list[str]:
    """Names from level 1 down to `code`."""
    parts = code.split(".")
    names = [L1_NAMES.get(parts[0], parts[0])]
    for n in range(2, len(parts) + 1):
        names.append(flat.get(".".join(parts[:n]), "?"))
    return names


def same_label(a: str, b: str) -> bool:
    """Equal apart from case, spacing and punctuation."""
    norm = lambda x: " ".join(re.sub(r"[^a-z0-9+>]+", " ", x.lower()).split())  # noqa: E731
    return norm(a) == norm(b)


def remap_code(code: str, remap: dict[str, str]) -> str:
    """Apply renumberings to a code and to codes below it."""
    best = max((k for k in remap if code == k or code.startswith(k + ".")), key=len, default=None)
    return code if best is None else remap[best] + code[len(best):]


def _next_free(flat: dict[str, str], parent: str) -> str:
    depth = parent.count(".") + 1
    used = [int(c.rsplit(".", 1)[1]) for c in flat
            if c.startswith(parent + ".") and c.count(".") == depth and c.rsplit(".", 1)[1].isdigit()]
    return f"{parent}.{max(used, default=0) + 1}"


def merge_lines(flat: dict[str, str], lines: list[tuple[str, str]]):
    """Add proposed `(code, label)` lines to a copy of `flat`.

    - Levels 1-2 are fixed: a proposed level-2 code is rejected.
    - A line whose code already exists with the same label (ignoring case,
      spacing and punctuation) is a re-listed line: a no-op. Similar-looking
      labels are NOT treated as the same: "Boc Sulfoximine" vs "Boc Sulfonamide"
      differ by one word and are different classes.
    - A code that already exists with a different label is renumbered to the
      next free integer under its parent; its descendants follow (`remap`).
    - A line whose parent is not in the taxonomy is rejected.

    Returns (new_flat, added, remap, rejected).
    """
    new = dict(flat)
    prefixes = {".".join(c.split(".")[:n]) for c in new for n in range(1, c.count(".") + 2)}
    added: dict[str, str] = {}
    remap: dict[str, str] = {}
    rejected: list[tuple[str, str, str]] = []
    for code, label in sorted(lines, key=lambda x: (x[0].count("."), code_key(x[0]))):
        orig, label = code.strip(), " ".join(label.split())
        if not is_code(orig) or not label:
            rejected.append((orig, label, "malformed"))
            continue
        if orig.count(".") < 2:
            rejected.append((orig, label, "levels 1-2 are fixed"))
            continue
        code = remap_code(orig, remap)
        parent = code.rsplit(".", 1)[0]
        if parent not in prefixes:
            rejected.append((orig, label, f"parent {parent} not in taxonomy"))
            continue
        if code in new:
            if same_label(new[code], label):  # a re-listed line, not a new class
                continue
            code = _next_free(new, parent)
        if code != orig:
            remap[orig] = code
        new[code] = label
        added[code] = label
        prefixes.add(code)
    return new, added, remap, rejected
