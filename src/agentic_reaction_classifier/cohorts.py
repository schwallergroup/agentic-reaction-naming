"""Reaction cleaning, grouping into reaction-centre cohorts, and prompt rendering."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

_MAP_RE = re.compile(r"(\[[^\]:]+):\d+\]")


def split_reaction(rxn: str) -> tuple[str, str, str]:
    """(reactants, agents, products) from `a>b>c` or `a>>c`, with atom maps and
    any CXSMILES block (` |...|`) removed."""
    core = rxn.strip().split(" |")[0].strip()
    parts = core.split(">")
    if len(parts) != 3:
        raise ValueError(f"not a reaction SMILES: {rxn[:80]!r}")
    return tuple(_MAP_RE.sub(r"\1]", p) for p in parts)  # type: ignore[return-value]


def format_reaction(rxn: str) -> str:
    reactants, agents, products = split_reaction(rxn)
    return f"reactants: {reactants}\nreagents: {agents}\nproduct: {products}"


def heresi_key(rxn: str) -> str | None:
    """Heresi radius-2, detail-1 reaction-centre key of reactants>>products."""
    import heresi

    reactants, _agents, products = split_reaction(rxn)
    try:
        return heresi.encode(f"{reactants}>>{products}", radius=2, detail=1).key
    except Exception:  # noqa: BLE001 - unencodable reactions become singleton cohorts
        return None


@dataclass
class Cohort:
    id: str
    key: str
    members: list[int] = field(default_factory=list)  # input indices
    shown: list[int] = field(default_factory=list)    # up to `max_shown` distinct members sent to the model


def build_cohorts(reactions: list[str], keys: list[str | None] | None = None, max_shown: int = 10) -> list[Cohort]:
    """Group reactions by `keys` (computed with heresi when not given).

    Reactions without a key are their own cohort. Cohorts are ordered by size
    (largest first), then by first appearance. Each cohort shows the model up
    to `max_shown` reactions with distinct reactants>>products, in input order.
    """
    if keys is None:
        try:
            import heresi  # noqa: F401
            keys = [heresi_key(r) for r in reactions]
        except ImportError:
            warnings.warn("heresi is not installed and no cohort keys were given: "
                          "every reaction is classified on its own.", stacklevel=2)
            keys = [None] * len(reactions)
    groups: dict[str, Cohort] = {}
    for i, k in enumerate(keys):
        key = str(k) if k not in (None, "") and str(k) != "nan" else f"single-{i}"
        groups.setdefault(key, Cohort(id="", key=key)).members.append(i)
    cohorts = sorted(groups.values(), key=lambda c: (-len(c.members), c.members[0]))
    for n, c in enumerate(cohorts, 1):
        c.id = f"C{n:05d}"
        seen: set[str] = set()
        for i in c.members:
            try:
                r, _a, p = split_reaction(reactions[i])
            except ValueError:
                continue
            if f"{r}>>{p}" not in seen:
                seen.add(f"{r}>>{p}")
                c.shown.append(i)
            if len(c.shown) == max_shown:
                break
    return cohorts


def render_batch(batch: list[Cohort], reactions: list[str], additions: dict[str, str]) -> str:
    """User message for one call: earlier additions, then the cohorts as K1..Kn
    (reactions with reagents, no template)."""
    parts = []
    if additions:
        parts += ["<taxonomy_additions>",
                  "These lines were added to the taxonomy earlier in this run. Treat them as part of the taxonomy."]
        parts += [f"{c} {n}" for c, n in additions.items()]
        parts += ["</taxonomy_additions>", ""]
    parts.append("<cohorts>")
    for k, c in enumerate(batch, 1):
        rx = "\n".join(f"R{i}:\n{format_reaction(reactions[j])}" for i, j in enumerate(c.shown, 1))
        parts += [f'<cohort id="K{k}">', "<reactions>", rx, "</reactions>", "</cohort>"]
    parts.append("</cohorts>")
    return "\n".join(parts)
