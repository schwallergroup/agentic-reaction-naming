# agentic-reaction-classifier

LLM agents that sort chemical reactions into a reaction taxonomy, add classes where none fits,
and write rules (SMIRKS) that check each label.

What it does:

- **Classify.** Reactions are grouped by reaction centre. One LLM call handles up to 10 groups
  and either puts each group in an existing class, adds new class lines, or marks it as not a
  real reaction. New lines are merged into the taxonomy by fixed rules, then a curator call
  merges duplicates.
- **Consolidate.** Merge and review the lines that one or more runs added.
- **Write rules.** For each class, the model writes SMIRKS (and ring SMARTS for classes that
  close a ring). RDKit tests them on held-out reactions of the class and on a background of
  other classes, and the model gets the misses and false positives back.
- **Check labels.** Run the rules over labelled reactions: does a rule of the class fire?
- **Order steps.** For a record that hides two steps, ask which order is chemically right.

The bundled taxonomy is the 14,060-class taxonomy of
[ReactionClassifier](https://github.com/schwallergroup/ReactionClassifier) (`code -> name`).
You can pass your own.

## Install

```bash
pip install -e .                 # Gemini models; Python 3.10+
pip install -e ".[claude]"       # also Claude models
pip install -e ".[free]"         # error flags in name_reactions / arc name (drfp, torch)
pip install -e ".[rxn-insight]"  # to name reactions with a generalize database
```

Two parts need [heresi](https://github.com/schwallergroup/heresi), which is not on PyPI:
grouping reactions by reaction centre (without it, pass your own group keys, or every
reaction is its own group) and exact templates for the rule writers (without it, pass a
template column). Install it with `pip install git+https://github.com/schwallergroup/heresi`.

Set your key: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or `ANTHROPIC_API_KEY` for Claude.

## Quickstart

Name reactions for free first: the ordered USPTO v2 rule set (13,175 SMIRKS, first match
wins; ring rules as a fallback for atom-mapped reactions) and a small error model that flags
records that are not one real step (needs the `free` extra).

```python
from agentic_reaction_classifier import name_reactions

df = name_reactions(["[NH2:1][CH2:2][CH2:3][NH2:4].Cl[CH2:5][c:6]1[n:7][cH:8][cH:9][s:10]1>>"
                     "[NH2:1][CH2:2][CH2:3][NH:4][CH2:5][c:6]1[n:7][cH:8][cH:9][s:10]1"])
print(df[["code", "name", "source", "flag", "p_error", "confidence"]])
```

Columns: `reaction`, `code`, `name`, `source` (`rule` / `llm` / `none`), `flag` (empty, or
`multi_step`, `not_derivable`, `mapping_or_record_error`, `salt_or_protonation`,
`no_net_change`), `p_error` and `confidence`. Then let the LLM take what the rules miss or
the error model flags (paid; set a budget):

```python
df = name_reactions(reactions, llm=True, budget_usd=5.0)
```

From the shell: `arc name in.csv -o out.tsv` (add `--llm --budget 5` for the LLM step).
Rules run in 4 processes by default (`n_jobs`); in a script, call `name_reactions` under
`if __name__ == "__main__":`.

To classify into the taxonomy directly (and grow it):

```python
from agentic_reaction_classifier import classify

res = classify(["CC(=O)O.NCc1ccccc1>CN(C)C=O>CC(=O)NCc1ccccc1"], budget_usd=1.0)
print(res.cohorts[0].code, res.cohorts[0].class_path)
print(f"${res.cost_usd}")
res.save("out/")
```

Reactions may be `reactants>agents>products` or `reactants>>products`. Atom maps and
CXSMILES blocks are removed before the model sees them.

## Command line

| Command | What it does |
|---|---|
| `arc name IN -o OUT.tsv [--llm --budget 5]` | name reactions: free rules and error flags, the LLM for the rest |
| `agentic-rxn-classify IN -o OUT` | classify a table (csv, tsv, parquet, or one SMILES per line) |
| `agentic-rxn-consolidate --run a=OUT_A --run b=OUT_B -o DIR` | merge and review the lines several runs added |
| `agentic-rxn-generalize OUT/reactions.csv -o DIR` | SMIRKS per class, as an ordered Rxn-INSIGHT naming database |
| `agentic-rxn-order --db A.json B.json --reactions R.parquet -o DB.json` | reorder SMIRKS databases for first-match naming (no LLM) |
| `agentic-rxn-rules spec.json -o DIR` | confirmation rules per class (the D2 design, below) |
| `agentic-rxn-confirm IN --rules DIR/rules.json -o checked.tsv` | check each label against its class's rules (no LLM) |
| `agentic-rxn-step-order records.jsonl -o verdicts.jsonl` | judge the step order of two-step records |

Every command has `--help`. The most used options of `agentic-rxn-classify`:

```bash
agentic-rxn-classify rxns.parquet -o out/ --smiles-col rxn --cohort-col my_key \
    --model gemini-3.8-flash --thinking MEDIUM --budget-usd 20 --max-minutes 60
```

- `--mode sequential` (default) runs one call at a time. `parallel` runs waves of calls;
  `batch` sends the waves through the Gemini Batch API at half price, but it can take hours.
- `--route` (with `parallel` or `batch`) first picks each group's level-2 branch, so each
  call sees only that part of the taxonomy. Use it when the taxonomy grows too big for one prompt.
- `--curate off|deterministic|llm` sets how new lines are cleaned (default `llm`).
- `out/checkpoint.json` is written after every call or wave. Run the same command again to
  resume. Exit status: 0 done (or budget reached), 3 time limit reached, 4 API error.

Outputs in `out/`: `reactions.csv` (your input plus `rc_code`, `rc_decision`,
`rc_class_path`), `cohorts.csv` (decision, code, the model's summary and reasons),
`taxonomy_expanded.json`, `added_lines.tsv`, `merges.tsv`, `calls.jsonl` and `summary.json`.

### Rule writing input

`agentic-rxn-rules` reads one JSON file:

```json
{"classes": [{"code": "7.1.1", "name": "Primary alcohol to aldehyde",
              "train": ["<mapped reaction>", "..."], "val": ["..."], "size": 1200}],
 "background": {"reactions": ["<mapped reaction>", "..."], "codes": ["2.1.1", "..."],
                "corpus_size": 970000}}
```

Reactions must carry atom maps. `background` is a labelled random sample of your corpus,
used to find false positives. Optional per class: `templates` (exact template per training
reaction; else heresi) and `single_centre` (true where a reaction has one reaction centre;
the prompt then uses those). Output: `rules.json` (`{code: [rules]}`, ring rules start with
`ring:`) and `classes.jsonl` with every attempt and the model's reasoning.
`rules.precision_filter` drops rules by estimated precision afterwards, with no LLM calls.

## Models

| Model | Use |
|---|---|
| `gemini-3.8-flash` | default for everything |
| `gemini-3.1-pro-preview` | optional curator or judge |
| `claude-opus-5-5`, `claude-opus-5`, `claude-opus-4-8` | any command via `--model`; `--thinking` sets the effort (`LOW` ... `MAX`) |

Any other Gemini or Claude model name works, but its cost shows as unknown unless you add its
prices to `PRICES` in `llm.py`. Claude models have no batch mode; use `--mode sequential` so
the cached system prompt stays the same between calls. A request Claude declines is re-run on
Anthropic's fallback model, and `calls.jsonl` names the model that answered.

**What leaves your machine:** reaction SMILES, the taxonomy and the prompts go to Google or
Anthropic. If your data is licensed, check that you may send it.

## Cost

Every call is costed from the token counts the API returns and the prices in
`llm.PRICES` (USD per million tokens, checked 2026-10; prices change, so check yours).
Cached input, cache writes, cache storage, batch discounts and Claude fallback hops are each
billed at their own rate.

- `res.cost_usd` and `summary.json` give the total; `calls.jsonl` has one line per call
  with tokens (input, cached, output, thinking), latency, retries and cost.
- `--budget-usd` stops before the next call or wave would pass the cap. The next call's cost is
  estimated from recent calls; groups not reached are marked `skipped`.
- The cost is an estimate from public prices, not your bill.

Measured on Gemini 3.8 Flash (prices of 2026-10): about $0.25-0.50 per call of 10 groups with
the full taxonomy; about $0.02-0.07 per class for rule writing (D2).

## Full traces

Set `ARC_TRACE_DIR` to keep every prompt and every raw answer, in full:

```bash
ARC_TRACE_DIR=traces/ agentic-rxn-classify reactions.csv -o out/
```

`traces/calls.jsonl` gets one line per request and per response: the user prompt, the schema,
the settings, the full raw response (answer, thought summaries, usage) and the full error text.
Each system prompt is stored once in `traces/systems/<hash>.txt`. Nothing is cut short. Batch
requests and answers share `(batch_job, index)`. With Claude, tracing also asks for thought
summaries (this changes what is shown, not how the model thinks). Traces can be large: the
full taxonomy prompt alone is about 1 MB.

## Results so far

These numbers come from our own runs; they are small samples, so read them as rough guides.

- Classification, 187 groups judged blind by Gemini 3.1 Pro: 135-155 judged correct with the
  full taxonomy ($6.40-6.46), 139 when routed ($4.34). Two identical runs differed by about 20,
  so routed and full are equal here. LOW thinking cut the correct share from about 70 % to 49 %.
- Rule writing (D2), held-out reactions of 50 classes: the rules' own change was found in 80 %
  of reactions, against 25 % for the first design, at about $0.07 per class.
- The consolidator must be checked against the reactions: an early names-only version got
  most of its merges and renames wrong.

## USPTO v2 data

Every unique cleaned USPTO reaction (1,185,383), each with a class or an LLM noise flag, is on
Zenodo (DOI: to be added on upload), under CC BY 4.0.

`uspto_v2.tsv.gz` has one row per reaction: the id, patent number and year of its earliest
record, the atom-mapped reaction SMILES, the number of records, the full class code, the full
class name (every level, joined by ` | `) and the LLM noise flag (`multi_step`,
`not_derivable`, `mapping_or_record_error`, `no_net_change` or `salt_or_protonation`).
`data/uspto_v2/README.md` gives the columns and counts.

## Tests

```bash
pip install -e ".[test]" && pytest
```

The tests make no API calls and need no key; they use a stand-in model. Tests that need heresi
or Rxn-INSIGHT are skipped when those are missing.

## Cite

If you use this package, please cite:

```bibtex
@article{armstrong2026agentic,
  title   = {Agentic generation of verifiable rules for deterministic, self-expanding reaction classification},
  author  = {Armstrong, Daniel and Dobbelaere, Maarten and Olikauskas, Valentas and Avila, Helena and Susanu, Octavian and Waser, J{\'e}r{\^o}me and Schwaller, Philippe},
  journal = {arXiv preprint arXiv:2607.01061},
  year    = {2026}
}
```

## License

The code is MIT; see `LICENSE`. The USPTO v2 data is CC BY 4.0.
