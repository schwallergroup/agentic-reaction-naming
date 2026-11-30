"""Command line: classify a table of reaction SMILES.

    agentic-rxn-classify reactions.csv -o out/
    agentic-rxn-classify reactions.parquet -o out/ --smiles-col rxn --cohort-col template_hash
    agentic-rxn-classify reactions.txt -o out/          # one reaction SMILES per line

Writes to OUTDIR: reactions.csv (input + cohort_id, rc_code, rc_decision,
rc_class_path), cohorts.csv, taxonomy_expanded.json, added_lines.tsv,
calls.jsonl (usage, cost, latency per call) and summary.json.

Long runs: OUTDIR/checkpoint.json is written after every batch and a rerun with
the same arguments resumes from it. --budget-usd stops before the spend would
exceed it; --max-minutes stops before the run would exceed it.
Exit status: 0 finished (complete or budget reached), 3 time limit reached
(run again to continue), 4 API error (run again later to continue).

Modes: --mode sequential (default; one call at a time), parallel (waves of
--wave-batches calls, --parallel at a time) or batch (the same waves through the
Gemini Batch API at half price). --curate cleans the lines each call/wave added:
off, deterministic (identical labels only) or llm (default: plus a curator call).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classifier import DEFAULT_MODEL, DEFAULT_THINKING, classify


def _read(path: Path, smiles_col: str):
    import pandas as pd
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".txt", ".smi"):
        return pd.DataFrame({smiles_col: [ln.split()[0] for ln in path.read_text().splitlines() if ln.strip()]})
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype=str)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--outdir", type=Path, required=True)
    ap.add_argument("--smiles-col", default="reaction_smiles")
    ap.add_argument("--cohort-col", default=None, help="precomputed cohort keys; default: heresi r=2 keys")
    ap.add_argument("--taxonomy", default=None, help="code -> name JSON; default: bundled RC taxonomy")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--thinking", default=DEFAULT_THINKING, choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"],
                    help="Gemini thinking level, or the effort of a claude-* model (which also takes XHIGH, MAX)")
    ap.add_argument("--cohorts-per-call", type=int, default=10)
    ap.add_argument("--reactions-per-cohort", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="first N rows only")
    ap.add_argument("--budget-usd", type=float, default=None, help="hard spend cap for the whole run")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop this invocation after about N minutes")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: OUTDIR/checkpoint.json")
    ap.add_argument("--mode", default="sequential", choices=["sequential", "parallel", "batch"])
    ap.add_argument("--parallel", type=int, default=8, help="concurrent calls in parallel mode")
    ap.add_argument("--wave-batches", type=int, default=50, help="max calls per wave (sizes ramp up 2, 4, 8, ...)")
    ap.add_argument("--curate", default=None, choices=["off", "deterministic", "llm"])
    ap.add_argument("--poll-seconds", type=int, default=60, help="Batch API polling interval")
    ap.add_argument("--route", action="store_true",
                    help="parallel mode: route cohorts to a level 2 sub class first; each call sees only that subtree")
    ap.add_argument("--router-thinking", default=None, choices=["LOW", "MEDIUM", "HIGH", "XHIGH", "MAX"],
                    help="default: --thinking (LOW routing misroutes more)")
    ap.add_argument("--route-chunk", type=int, default=40, help="cohorts per router call")
    ap.add_argument("--first-wave", type=int, default=2, help="calls in the first wave (then doubling)")
    ap.add_argument("--preroute", type=int, default=0, help="route the first N cohorts before the first wave")
    ap.add_argument("--curator-model", default=None, help="Gemini model for the curator (default: --model)")
    ap.add_argument("--curator-thinking", default=None, choices=["LOW", "MEDIUM", "HIGH"],
                    help="curator thinking level (default: --thinking)")
    args = ap.parse_args()

    df = _read(args.input, args.smiles_col)
    if args.limit:
        df = df.head(args.limit)
    keys = df[args.cohort_col].tolist() if args.cohort_col else None
    res = classify(df[args.smiles_col].astype(str).tolist(), keys, args.taxonomy, args.model, args.thinking,
                   args.cohorts_per_call, args.reactions_per_cohort, budget_usd=args.budget_usd,
                   max_minutes=args.max_minutes, checkpoint=args.checkpoint or args.outdir / "checkpoint.json",
                   mode=args.mode, parallel=args.parallel, wave_batches=args.wave_batches, curate=args.curate,
                   poll_s=args.poll_seconds, route=args.route, router_thinking=args.router_thinking,
                   route_chunk=args.route_chunk, first_wave=args.first_wave, preroute=args.preroute,
                   curator_model=args.curator_model, curator_thinking=args.curator_thinking)
    res.save(args.outdir)
    if res.status in ("complete", "budget"):  # the per-reaction table only once the run is over
        out = df.reset_index(drop=True).copy()
        for col, vals in zip(("cohort_id", "rc_code", "rc_decision", "rc_class_path"),
                             zip(*[tuple(r.values()) for r in res.reactions()])):
            out[col] = vals
        out.to_csv(args.outdir / "reactions.csv", index=False)
    print(json.dumps(json.loads((args.outdir / "summary.json").read_text()), indent=1))
    sys.exit({"complete": 0, "budget": 0, "time": 3, "error": 4}[res.status])


if __name__ == "__main__":
    main()
