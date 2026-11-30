# USPTO v2: every unique USPTO reaction, classified or flagged

Reaction data from patents is noisy: wrong atom maps, missing reactants, two steps written as one.
This table gives every unique cleaned USPTO reaction a reaction class, or a flag that says why it
is not a valid one-step reaction.

## File

`uspto_v2.tsv.gz`: tab-separated, 1,185,383 rows, one per unique reaction. USPTO holds 3,245,908
cleaned records of these reactions; records with the same reactants and product are one row. `counts.json` holds every count quoted here.

| Column | Meaning |
|---|---|
| `ID` | USPTO id of the earliest record of the reaction, e.g. `US03930836;;2` |
| `PatentNumber` | that record's patent, e.g. `US03930836` |
| `Year` | year of that patent, 1976 to 2016 |
| `ReactionSmiles` | atom-mapped reaction SMILES, `reactants>reagents>product` |
| `PseudoHash` | sorted reactant InChIKeys `>>` product InChIKey; the key the rows are unique on |
| `n_records` | number of USPTO records of this reaction |
| `class_code` | the full class code, e.g. `5.1.4.1.1.1`; 2 to 7 levels deep, most have 4 or 5 |
| `class_name` | the name of every level of `class_code`, top level first, joined by ` \| ` |
| `llm_noise_flag` | blank, or why the LLM judged the record not a valid one-step reaction |

Example `class_name`:
`Protections | Deprotections | Cleavage of Carboxylic Acid Protecting Groups | Cleavage of Methyl and Ethyl Esters | Cleavage to Carboxylic Acid | Via base-mediated hydrolysis (saponification) (e.g., LiOH, NaOH)`

## Counts

| | Reactions |
|---|---|
| classified | 1,081,981 (91.3%) |
| flagged by the LLM | 102,767 (8.7%) |
| no verdict | 635 (0.05%) |

| `llm_noise_flag` | Reactions | Meaning |
|---|---|---|
| `not_derivable` | 46,156 | the product cannot be made from the listed reactants |
| `mapping_or_record_error` | 32,044 | wrong atom map or a broken record |
| `multi_step` | 23,106 | the record hides two or more steps |
| `no_net_change` | 1,245 | reactants and product are the same compound |
| `salt_or_protonation` | 216 | only a salt form or protonation state changes |

A reaction has a class or a flag, never both. In 7 reactions one level of the class has no name, so
`class_name` has an empty slot there.

## How the classes were made

The taxonomy and the earlier template tools come from
[ReactionClassifier](https://github.com/schwallergroup/ReactionClassifier). Template tools named
922,244 reactions. An agentic LLM classifier (Gemini Flash, the `agentic-reaction-classifier`
package) judged the 263,126 unique reactions the templates could not name: it named 159,724 of
them, adding classes where none fit, and flagged the rest. The flag counts are therefore a floor:
the LLM did not judge reactions the templates had already named.

The LLM work cost about $3,240, or 1.2 cents per reaction judged.

## Licence and citation

The data is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
reactions come from the USPTO patent set of Lowe (CC0). If you use the data, please cite:

```bibtex
@article{armstrong2026agentic,
  title   = {Agentic generation of verifiable rules for deterministic, self-expanding reaction classification},
  author  = {Armstrong, Daniel and Dobbelaere, Maarten and Olikauskas, Valentas and Avila, Helena and Susanu, Octavian and Waser, J{\'e}r{\^o}me and Schwaller, Philippe},
  journal = {arXiv preprint arXiv:2607.01061},
  year    = {2026}
}
```
