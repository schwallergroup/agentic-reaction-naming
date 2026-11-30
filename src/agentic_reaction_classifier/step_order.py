"""Step-order judge: for a reaction record that hides two steps (one-pot, or one step left out of
the record), ask the LLM which of two step orders is chemically right.

    agentic-rxn-step-order records.jsonl -o verdicts.jsonl --budget-usd 5

Input: JSON lines, one record each:
    {"id": "...", "reaction": "<recorded reaction SMILES, reagents included>",
     "routes": [{"steps": ["<step 1 SMILES>", "<step 2 SMILES>"], "names": ["<step 1 name>", "<step 2 name>"]},
                {"steps": [...], "names": [...]}]}
The two routes hold the same two steps in the two orders. Names are optional hints (they may
come from a noisy labeller; the prompt says to trust the structures).

Output: one JSON line per record with "verdict" ("0", "1", "either", "artifact", or "error"),
"reason", the route orders' names, the cost, and, when the answer cannot be parsed, the full
raw answer. Records already in the output are skipped, so a rerun resumes. Full prompts and
responses go to ARC_TRACE_DIR when it is set.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

SCHEMA = {"type": "object", "properties": {
    "verdict": {"type": "string", "enum": ["0", "1", "either", "artifact"]},
    "reason": {"type": "string"}}, "required": ["verdict", "reason"]}


def system_prompt() -> str:
    return resources.files("agentic_reaction_classifier.prompts").joinpath("step_order.md").read_text("utf-8").strip()


def unmap(rxn: str) -> str:
    """Canonical SMILES of each side without atom maps (the input unchanged if RDKit cannot read it)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for side in rxn.split(">"):
        if not side:
            out.append("")
            continue
        mol = Chem.MolFromSmiles(side)
        if mol is None:
            return rxn
        for a in mol.GetAtoms():
            a.SetAtomMapNum(0)
        out.append(Chem.MolToSmiles(mol))
    return ">".join(out)


def render(record: dict) -> str:
    rx = record.get("reaction") or ""
    user = f"Recorded reaction (all listed reactants and reagents):\n{unmap(rx) if rx else '(not available)'}\n\n"
    for i, r in enumerate(record["routes"]):
        steps, names = r["steps"], list(r.get("names") or []) + ["", ""]
        user += (f"Route {i}:\n  step 1 ({names[0]}): {steps[0]}\n"
                 f"  step 2 ({names[1]}): {steps[1]}\n\n")
    user += "The step names come from a noisy automatic labeller; trust the structures."
    return user


def judge(llm, record: dict, system: str | None = None) -> dict:
    """The verdict for one record (see the module docstring), with the call's cost."""
    if len(record.get("routes") or []) != 2:
        raise ValueError(f"record {record.get('id')!r} needs exactly two routes")
    text, rec = llm.generate_json(system or system_prompt(), render(record), SCHEMA,
                                  label=f"step-order {record.get('id', '')}")
    out: dict = {"id": record.get("id")}
    try:
        ans = json.loads(text)
        out.update(verdict=str(ans["verdict"]), reason=str(ans.get("reason", "")))
    except Exception:  # noqa: BLE001
        out.update(verdict="error", reason=rec.get("error") or "unparseable answer", raw=text)
    out["orders"] = [" > ".join(r.get("names") or []) for r in record["routes"]]
    out["cost_usd"] = rec.get("cost_usd")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="JSON lines, one record each")
    ap.add_argument("-o", "--output", type=Path, required=True, help="JSON lines, appended")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--thinking", default="LOW", choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"])
    ap.add_argument("--limit", type=int, default=0, help="first N records only")
    ap.add_argument("--budget-usd", type=float, default=5.0)
    ap.add_argument("--parallel", type=int, default=16)
    args = ap.parse_args()

    from .llm import make_client
    records = [json.loads(ln) for ln in args.input.open(encoding="utf-8") if ln.strip()]
    if args.limit:
        records = records[:args.limit]
    done = {json.loads(ln)["id"] for ln in args.output.open(encoding="utf-8")} if args.output.exists() else set()
    todo = [r for r in records if r.get("id") not in done and len(r.get("routes") or []) == 2]
    llm = make_client(args.model, args.thinking)
    system = system_prompt()
    lock = threading.Lock()
    state = {"spent": 0.0, "n": 0}
    print(f"{len(done)} done earlier; {len(todo)} to go; budget ${args.budget_usd}", flush=True)

    def one(r: dict) -> None:
        with lock:
            if state["spent"] > args.budget_usd - 0.05:
                return
        out = judge(llm, r, system)
        with lock:
            state["spent"] += out["cost_usd"] or 0.0
            state["n"] += 1
            with args.output.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out) + "\n")
            if state["n"] % 100 == 0:
                print(f"{state['n']} ${state['spent']:.2f}", flush=True)

    with ThreadPoolExecutor(max(1, args.parallel)) as ex:
        list(ex.map(one, todo))
    print(f"done {state['n']} calls, ${state['spent']:.2f}", flush=True)


if __name__ == "__main__":
    main()
