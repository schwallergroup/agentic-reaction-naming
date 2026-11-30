"""Offline tests of the generalize mode and the ordering (no API calls; RDKit and heresi)."""

import json
import re

import pandas as pd
import pytest

from agentic_reaction_classifier import order as od
from agentic_reaction_classifier.generalize import generalize, prepare, smirks_class
from agentic_reaction_classifier.smirks import Compiled, check, exact_template, fires, match, parse

TAX = {"7.1": "Oxidations of alcohols", "7.1.1": "Primary alcohol to aldehyde",
       "1.1": "N-alkylation", "1.1.1": "Secondary amine + alkyl halide", "1.1.1.1": "cond: Base-mediated",
       "2.1": "Amide formation", "2.1.1": "Acyl chloride + primary amine",
       "6.1": "Nitro reductions", "6.1.1": "Nitropyridine to aminopyridine", "6.1.2": "Nitrobenzene to aniline"}

RXNS = {
    "7.1.1": ["CCCCO>>CCCC=O", "OCc1ccccc1>>O=Cc1ccccc1", "CC(C)CO>>CC(C)C=O", "OCC1CCCCC1>>O=CC1CCCCC1",
              "OCCc1ccccc1>>O=CCc1ccccc1", "CCCCCCO>>CCCCCC=O", "OCc1ccncc1>>O=Cc1ccncc1", "COCCO>>COCC=O",
              "OCC1CC1>>O=CC1CC1", "ClCCCO>>ClCCC=O"],
    "1.1.1.1": ["C1CCNCC1.CCBr>>CCN1CCCCC1", "C1COCCN1.BrCc1ccccc1>>c1ccc(CN2CCOCC2)cc1", "CNC.CCCCBr>>CCCCN(C)C",
                "C1CCNC1.ClCCC>>CCCN1CCCC1", "CN1CCNCC1.BrCC(=O)OC>>COC(=O)CN1CCN(C)CC1",
                "C1CCNCC1.BrCCO>>OCCN1CCCCC1", "CCNCC.ICC>>CCN(CC)CC", "C1COCCN1.CCCBr>>CCCN1CCOCC1",
                "C1CCNCC1.BrCc1ccccc1>>c1ccc(CN2CCCCC2)cc1", "C1CCNC1.BrCC#N>>N#CCN1CCCC1"],
    "2.1.1": ["CC(=O)Cl.NCc1ccccc1>>CC(=O)NCc1ccccc1", "O=C(Cl)c1ccccc1.CCN>>CCNC(=O)c1ccccc1",
              "CCC(=O)Cl.NC1CCCCC1>>CCC(=O)NC1CCCCC1", "O=C(Cl)c1ccccc1.NCCO>>O=C(NCCO)c1ccccc1",
              "CC(=O)Cl.Nc1ccccc1>>CC(=O)Nc1ccccc1", "O=C(Cl)C1CC1.NCC>>CCNC(=O)C1CC1",
              "CC(C)C(=O)Cl.NCc1ccccc1>>CC(C)C(=O)NCc1ccccc1", "O=C(Cl)c1ccco1.NC>>CNC(=O)c1ccco1",
              "CC(=O)Cl.NCCC>>CCCNC(C)=O", "O=C(Cl)CC.NCc1ccco1>>CCC(=O)NCc1ccco1"],
    "6.1.1": ["O=[N+]([O-])c1ccncc1>>Nc1ccncc1", "O=[N+]([O-])c1cccnc1>>Nc1cccnc1", "O=[N+]([O-])c1ccccn1>>Nc1ccccn1",
              "Cc1ccc([N+](=O)[O-])cn1>>Cc1ccc(N)cn1", "Clc1ccc([N+](=O)[O-])cn1>>Nc1ccc(Cl)nc1",
              "COc1ccc([N+](=O)[O-])cn1>>COc1ccc(N)cn1", "O=[N+]([O-])c1ccnc(C)c1>>Cc1cc(N)ccn1",
              "O=[N+]([O-])c1cnccc1C>>Cc1ccncc1N", "Brc1cncc([N+](=O)[O-])c1>>Nc1cncc(Br)c1",
              "O=[N+]([O-])c1ccc(C#N)nc1>>N#Cc1ccc(N)cn1"],
    "6.1.2": ["O=[N+]([O-])c1ccccc1>>Nc1ccccc1", "Cc1ccc([N+](=O)[O-])cc1>>Cc1ccc(N)cc1",
              "Clc1ccc([N+](=O)[O-])cc1>>Nc1ccc(Cl)cc1", "COc1ccc([N+](=O)[O-])cc1>>COc1ccc(N)cc1",
              "O=[N+]([O-])c1cccc(C)c1>>Cc1cccc(N)c1", "FC(F)(F)c1ccc([N+](=O)[O-])cc1>>Nc1ccc(C(F)(F)F)cc1",
              "O=C(O)c1ccc([N+](=O)[O-])cc1>>Nc1ccc(C(=O)O)cc1", "CC(=O)c1cccc([N+](=O)[O-])c1>>CC(=O)c1cccc(N)c1",
              "O=[N+]([O-])c1ccc2ccccc2c1>>Nc1ccc2ccccc2c1", "Brc1ccccc1[N+](=O)[O-]>>Nc1ccccc1Br"],
}
OXIDATION = "[C;H2;D2;+0:1]-[O;H1;D1;+0:2]>>[C;H1;D2;+0:1]=[O;H0;D1;+0:2]"
ALKYLATION = ("[#6;+0:1]-[N;H1;D2;+0:2]-[#6;+0:3].[C;H2;D2;+0:4]-[Cl,Br,I;H0;+0]"
              ">>[#6;+0:1]-[N;H0;D3;+0:2](-[C;H2;D2;+0:4])-[#6;+0:3]")
AMIDE = ("[#6;+0:1]-[C;H0;D3;+0:2](=[O;H0;D1;+0:3])-[Cl;H0;D1;+0].[N;H2;D1;+0:4]-[#6;+0:5]"
         ">>[#6;+0:1]-[C;H0;D3;+0:2](=[O;H0;D1;+0:3])-[N;H1;D2;+0:4]-[#6;+0:5]")
NITRO = "[c;H0;+0:1]-[N;H0;D3;+1:2](=[O;H0;+0])-[O;H0;-1]>>[c;H0;+0:1]-[N;H2;D1;+0:2]"
PYRIDINE = "$(c:n),$(c:c:n),$(c:c:c:n)"
NITRO_PYRIDINE = NITRO.replace("[c;H0;+0:1]-[N;H0", f"[c;H0;+0;{PYRIDINE}:1]-[N;H0", 1)
OXIDATION_WRONG = "[C;H3;D1;+0:1]-[O;H1;D1;+0:2]>>[C;H2;D1;+0:1]=[O;H0;D1;+0:2]"  # methanol only
NITRO_BENZENE = NITRO.replace("[c;H0;+0:1]-[N;H0", "[c;H0;+0;!$(c:n);!$(c:c:n);!$(c:c:c:n):1]-[N;H0", 1)
ALL_RXNS = [r for rs in RXNS.values() for r in rs]


def test_check_catches_what_rxn_insight_cannot_use():
    assert check(OXIDATION) is None and check(AMIDE) is None
    assert "one product" in check(OXIDATION + ".[O;H2;+0]")
    assert "parse" in check("[C;H2:1]-[O>>[C:1]")
    assert "do not appear" in check("[C;H2;D2;+0:1]-[O;H1;D1;+0:2]>>[C:1]=[O:3]")
    assert "reactants>>product" in check("CCO")


def test_fires_agrees_with_rxn_insight():
    test_smirks = pytest.importorskip("rxn_insight.naming").test_smirks
    pool = [OXIDATION, ALKYLATION, AMIDE, NITRO, NITRO_PYRIDINE, NITRO_BENZENE,
            "[C;H2;D2;+0:1]-[O;H1;D1;+0:2]>>[C;H2;D2;+0:1]-[O;H0;D2;+0:2]-[C;H3]"]
    for s in pool:
        c = Compiled(s)
        for r in ALL_RXNS:
            assert fires(parse(r), c) == test_smirks(r, s)["correct"], (s, r)


def test_match_fires_what_rxn_insight_fires_even_if_check_rejects_it():
    two_products = OXIDATION + ".[O;H2;+0]"  # rejected for new SMIRKS, but Rxn-INSIGHT uses the first product
    assert check(two_products) is not None
    test_smirks = pytest.importorskip("rxn_insight.naming").test_smirks
    want = [i for i, r in enumerate(ALL_RXNS) if test_smirks(r, two_products)["correct"]]
    assert want and match(ALL_RXNS, [two_products], n_jobs=1)[two_products] == want


def test_without_heresi_generalize_says_so(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "heresi", None)  # import fails as if not installed
    codes = [c for c, rs in RXNS.items() for _ in rs]
    with pytest.raises(ImportError, match="heresi"):
        generalize(ALL_RXNS, codes, tmp_path, TAX, llm=object(), n_jobs=1, verbose=False)


def test_exact_templates_reproduce_their_reaction():
    pytest.importorskip("heresi")
    for r in ALL_RXNS[::3]:
        t = exact_template(r)
        assert t and check(t) is None and fires(parse(r), Compiled(t)), r


def test_match_is_the_same_in_parallel():
    smirks = [OXIDATION, ALKYLATION, AMIDE, NITRO]
    assert match(ALL_RXNS, smirks, n_jobs=1) == match(ALL_RXNS, smirks, n_jobs=2, chunk=7)


def test_cond_lines_roll_up_and_split_is_stratified():
    assert smirks_class("1.1.1.1", TAX) == "1.1.1"
    assert smirks_class("2.1.1", TAX) == "2.1.1" and smirks_class("9.9.9.9", TAX, max_level=3) == "9.9.9"
    codes = [c for c, rs in RXNS.items() for _ in rs]
    d = prepare(ALL_RXNS + ALL_RXNS[:3], codes + codes[:3], TAX, test_frac=0.2, seed=1)
    assert len(d.rxns) == len(ALL_RXNS) and d.weight[:3] == [2, 2, 2]
    for u in set(d.unit):
        assert sum(1 for i, x in enumerate(d.unit) if x == u and not d.train[i]) == 2
    assert prepare(ALL_RXNS + ALL_RXNS[:3], codes + codes[:3], TAX, seed=1).train == d.train


def test_order_worked_example():
    # A fires on 100 of B's reactions, B on 20 of A's, C on 50 of B's  ->  B, A, C
    w = {"A": {"B": 100}, "B": {"A": 20}, "C": {"B": 50}}
    order = od.order_classes(["A", "B", "C", "D"], w)
    assert order == ["B", "A", "C", "D"]
    assert od.fp_stats(order, w) == {"total_fps": 170, "eliminated_fps": 150, "remaining_fps": 20,
                                     "reduction_pct": 88.24}
    assert od.residual(order, w) == {"B": {"A": 20}}


def test_finer_class_goes_before_its_ancestor_and_counts_as_related():
    entries = [{"name": "parent", "smirks": NITRO, "class": "6.1"},
               {"name": "child", "smirks": NITRO_PYRIDINE, "class": "6.1.1"}]
    rxns = RXNS["6.1.1"] + RXNS["6.1.2"]
    truth = ["6.1.1"] * 10 + ["6.1"] * 10
    ordered, meta, fp, hits = od.order_db(entries, rxns, truth, n_jobs=1)
    assert [e["class"] for e in ordered] == ["6.1.1", "6.1"] and fp == {}
    assert meta["first_match"]["exact"] == 20 and meta["fp_stats"]["total_fps"] == 0
    named = od.name_first(list(reversed(ordered)), hits, len(rxns))  # parent first: it names everything
    ev = od.evaluate(truth, named, [1] * 20)
    assert (ev["exact"], ev["related"], ev["pct_correct"]) == (10, 10, 100.0)


def test_class_resolver():
    resolve = od.class_resolver({"1.3.1", "2.1.2.1"})
    assert resolve("1.3.1.4.2") == "1.3.1" and resolve("2.1.2") == "2.1.2" and resolve("7.1") == ""


class FakeLLM:
    """Writes known SMIRKS per class; the first oxidation answer fits methanol only, to exercise the
    feedback, and both nitro classes start with the same broad SMIRKS so ordering leaves false positives."""

    def __init__(self):
        self.records, self.prompts = [], []

    def generate_json(self, system, user, schema, max_output_tokens=65536, label=""):
        self.prompts.append((label, user))
        code = re.search(r"Reaction class: (\S+) - ", user).group(1)
        if label.startswith("refine"):
            smirks = [NITRO_PYRIDINE if code == "6.1.1" else NITRO_BENZENE]
        elif code == "7.1.1":
            smirks = [OXIDATION] if "<previous_answer>" in user else [OXIDATION_WRONG]
        else:
            smirks = [{"1.1.1": ALKYLATION, "2.1.1": AMIDE}.get(code, NITRO)]
        self.records.append({"kind": "generate", "label": label, "cost_usd": 0.01, "error": None})
        return json.dumps({"reasoning": "fake", "smirks": smirks}), self.records[-1]


@pytest.fixture
def run_fake(tmp_path):
    pytest.importorskip("heresi")
    codes = [c for c, rs in RXNS.items() for _ in rs]
    agents = [r.replace(">>", ">CCO>") for r in ALL_RXNS]  # classify input carries agents
    llm = FakeLLM()
    summary = generalize(agents, codes, tmp_path, TAX, llm=llm, n_jobs=1, parallel=2, seed=3)
    return tmp_path, summary, llm


def test_generalize_end_to_end(run_fake):
    out, summary, llm = run_fake
    assert summary["status"] == "complete" and summary["classes_planned"] == 5
    assert summary["class_status"] == {"done": 5} and summary["classes_valid"] == 5
    ox = [p for lab, p in llm.prompts if lab.startswith("generalize 7.1.1")]
    assert len(ox) == 2 and "<previous_answer>" in ox[1] and "template:" in ox[1]
    refined = [lab for lab, _p in llm.prompts if lab.startswith("refine")]
    assert len(refined) == 1 and summary["refinements_kept"] == 1
    assert summary["fp_stats"]["remaining_fps"] == 0
    assert summary["first_match_test"]["pct_exact"] == 100.0 and summary["first_match_test"]["n"] == 10
    db = od.load_db(out / "final_ordered_smirks_db.json")
    assert {e["class"] for e in db} == {"7.1.1", "1.1.1", "2.1.1", "6.1.1", "6.1.2"}
    assert next(e["name"] for e in db if e["class"] == "1.1.1") == \
        "1.1.1 - N-alkylation: Secondary amine + alkyl halide"
    assert json.loads((out / "structured_mapping.json").read_text())["6.1.2"] == "Nitrobenzene to aniline"
    rows = pd.read_csv(out / "classes.csv")
    assert set(rows.source) == {"new"} and rows.refined.sum() == 1


def test_database_names_the_same_in_rxn_insight(run_fake, monkeypatch):
    naming = pytest.importorskip("rxn_insight.naming")
    out, _summary, _llm = run_fake
    monkeypatch.setenv("RXN_INSIGHT_DATA", str(out))
    db = naming._load_smirks_db()
    assert len(db) == len(od.load_db(out / "final_ordered_smirks_db.json"))
    names = naming.name_reactions_batch(ALL_RXNS, n_jobs=1, smirks_db=db, progress=False)
    want = [c for c, rs in RXNS.items() for _ in rs]
    assert [n.split(" - ")[0] for n in names] == [smirks_class(c, TAX) for c in want]
    assert naming.get_class_name("6.1.1", tier=3) == "Nitropyridine to aminopyridine"


def test_generalize_resumes_without_calls_and_extends_a_base(run_fake, tmp_path_factory):
    out, summary, llm = run_fake
    codes = [c for c, rs in RXNS.items() for _ in rs]
    again = FakeLLM()
    assert generalize(ALL_RXNS, codes, out, TAX, llm=again, n_jobs=1, seed=3)["first_match_test"] == \
        summary["first_match_test"]
    assert again.prompts == []
    # a base database that already names the amide and oxidation classes: only the other three are generalized
    base = [{"name": "base amide", "smirks": AMIDE, "class": "2.1.1"},
            {"name": "base oxidation", "smirks": OXIDATION, "class": "7.1.1"}]
    other = tmp_path_factory.mktemp("based")
    s = generalize(ALL_RXNS, codes, other, TAX, base_db=base, llm=FakeLLM(), n_jobs=1, seed=3)
    assert s["classes_planned"] == 3 and s["classes_kept_from_base"] == 2
    names = {e["class"]: e["name"] for e in od.load_db(other / "final_ordered_smirks_db.json")}
    assert names["2.1.1"] == "base amide" and s["first_match_test"]["pct_exact"] == 100.0


def test_order_cli_merges_databases(run_fake, tmp_path, monkeypatch):
    out, _summary, _llm = run_fake
    db = od.load_db(out / "final_ordered_smirks_db.json")
    (tmp_path / "a.json").write_text("".join(json.dumps(e) + "\n" for e in db[:3]))
    (tmp_path / "b.json").write_text("".join(json.dumps(e) + "\n" for e in db))  # overlaps a.json
    codes = [c for c, rs in RXNS.items() for _ in rs]
    pd.DataFrame({"SANITIZED_REACTION": ALL_RXNS, "tier_3": [smirks_class(c, TAX) for c in codes]}).to_parquet(
        tmp_path / "r.parquet")
    monkeypatch.setattr("sys.argv", ["agentic-rxn-order", "--db", str(tmp_path / "a.json"), str(tmp_path / "b.json"),
                                     "--reactions", str(tmp_path / "r.parquet"), "-o", str(tmp_path / "o.json"),
                                     "--n-jobs", "1"])
    od.main()
    meta = json.loads((tmp_path / "o.meta.json").read_text())
    assert meta["n_smirks"] == len(db) and meta["first_match"]["pct_exact"] == 100.0
