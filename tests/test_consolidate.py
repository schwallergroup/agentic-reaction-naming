"""Offline tests of the consolidator (fake Gemini)."""

import json

import pytest

import agentic_reaction_classifier.consolidate as K

BASE = {"2.2": "N-sulfonylation", "2.2.1": "Sulfonamide formation", "2.2.1.1": "Primary amine + sulfonyl chloride",
        "3.1": "Suzuki coupling", "3.1.1": "With boronic acids", "3.1.1.1": "Heteroaryl Chloride + Aryl Boronic Acid"}


def run(name, added, results, start=None):
    return {"name": name, "added": added, "results": results, "start": start or dict(BASE), "cost": 0.0}


def res(code, n=5, key="k"):
    return {"key": key, "n_reactions": n, "decision": "extend", "code": code}


def test_reconcile_renumbers_collisions_and_keeps_shared_lines():
    a = run("a", {"2.2.13": "Sulfamide formation from Sulfonyldiimidazoles"}, {"C1": res("2.2.13")})
    start_b = {**BASE, "2.2.13": "Sulfamide formation from Sulfonyldiimidazoles"}  # b started after a's first line
    b = run("b", {"2.2.14": "Sulfamide formation from Sulfamoyl Pyridinium Salts",
                  "2.2.13.1": "cond: Base-mediated"}, {"C9": res("2.2.14")}, start=start_b)
    a["added"]["2.2.14"] = "Sulfamide formation from Sulfamoyl Imidazolium Salts"  # a kept going: same code, other class
    flat, origin, remaps, rejected = K.reconcile(BASE, [a, b])
    assert flat["2.2.14"] == "Sulfamide formation from Sulfamoyl Imidazolium Salts"
    assert remaps["b"] == {"2.2.14": "2.2.15"} and flat["2.2.15"].endswith("Pyridinium Salts")
    assert origin["2.2.15"] == {"b"} and "2.2.13.1" in flat


class FakeReviewer:
    """Level 3: rename 2.2.13 to the reagent-free name, merge 2.2.14 into it.
    Level 4: merge the spectator-named Suzuki line into the existing base class."""

    def __init__(self, model, thinking, key=None):
        self.records = []

    def generate_json(self, system, user, schema, label=""):
        self.records.append({"cost_usd": 0.01})
        if '<line code="2.2.13"' in user:
            d = [{"code": "2.2.13", "action": "rename", "into": "", "new_label": "Sulfamide formation from amines",
                  "reason": "names the reagent"},
                 {"code": "2.2.14", "action": "merge", "into": "2.2.13", "new_label": "", "reason": "same, other reagent"}]
        elif '<line code="3.1.1.2"' in user:
            d = [{"code": "3.1.1.2", "action": "merge", "into": "3.1.1.1", "new_label": "", "reason": "spectator Boc"},
                 {"code": "3.1.1.3", "action": "merge", "into": "2.2.1.1", "new_label": "", "reason": "not a candidate"}]
        else:
            d = []
        return json.dumps({"decisions": d}), {"cost_usd": 0.01}


def test_consolidate_reviews_and_remaps(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "make_client", FakeReviewer)
    a = run("a", {"2.2.13": "Sulfamide formation from Sulfonyldiimidazoles",
                  "2.2.14": "Sulfamide formation from Sulfamoyl Imidazolium Salts",
                  "2.2.14.1": "cond: Base-mediated",
                  "3.1.1.2": "N-Boc-Amino Heteroaryl Chloride + Aryl Boronic Acid to Amino-Heteroaryl Arene",
                  "3.1.1.3": "Vinyl Chloride + Aryl Boronic Acid"},
            {"C1": res("2.2.13"), "C2": res("2.2.14.1"), "C3": res("3.1.1.2"), "C4": res("3.1.1.3")})
    s = K.consolidate([a], dict(BASE), tmp_path, verbose=False)
    tax = json.loads((tmp_path / "taxonomy_consolidated.json").read_text())
    assert tax["2.2.13"] == "Sulfamide formation from amines" and "2.2.14" not in tax
    assert tax["2.2.13.1"] == "cond: Base-mediated"            # child moved under the survivor
    assert "3.1.1.2" not in tax and tax["3.1.1.3"] == "Vinyl Chloride + Aryl Boronic Acid"  # invalid merge ignored
    rows = {r["cohort_id"]: r for r in __import__("csv").DictReader((tmp_path / "class_assignments.csv").open())}
    assert rows["C2"]["code"] == "2.2.13.1" and rows["C3"]["code"] == "3.1.1.1" and rows["C3"]["status"] == "existing"
    assert s["lines_before_review"] == 5 and s["lines_after"] == 3 and s["missing_codes"] == 0
    assert all(BASE[c] == tax[c] for c in BASE)               # base lines untouched


def test_reconcile_remap_is_not_chained():
    """b's 2.2.13 collides -> 2.2.15; b's own 2.2.15 then collides -> 2.2.16. A class on b's
    2.2.13.1 must land on 2.2.15.1, not be chained on to 2.2.16.1."""
    a = run("a", {"2.2.13": "A one", "2.2.14": "A two", "2.2.15": "A three"}, {})
    b = run("b", {"2.2.13": "B one", "2.2.13.1": "cond: B one child", "2.2.15": "B three"},
            {"C1": res("2.2.13.1"), "C2": res("2.2.15")})
    flat, _origin, remaps, _ = K.reconcile(BASE, [a, b])
    assert flat[K.remap_code("2.2.13.1", remaps["b"])] == "cond: B one child"
    assert flat[K.remap_code("2.2.15", remaps["b"])] == "B three"


def test_merges_never_reuse_retired_codes():
    from agentic_reaction_classifier.curate import _next_free
    flat = {"5.1": "x", "5.1.1": "a", "5.1.2": "b"}
    assert _next_free(flat, "5.1", {"5.1.3": "5.1.1"}) == "5.1.4"


class FakeRestorer:
    def __init__(self, model, thinking, key=None):
        self.records = []

    def generate_json(self, system, user, schema, label=""):
        # the cohort whose reactions remove the Boc group belongs to the merged tandem class (M1)
        return json.dumps({"choices": [{"group": "C1", "choice": "M1", "reason": "Boc is removed"},
                                       {"group": "C2", "choice": "target", "reason": "plain"}]}), {}


def test_restore_moves_contradicted_cohorts_back(tmp_path):
    r = run("b", {"2.2.1.2": "Primary amine + sulfonyl chloride (target)"},
            {"C1": {**res("2.2.1.2", key="k1"), "core_transformation": "sulfonylation and Boc removal"},
             "C2": {**res("2.2.1.2", key="k2"), "core_transformation": "sulfonylation"}})
    r["merges"] = [{"from": "2.2.1.3", "label": "N-Boc amine + sulfonyl chloride to amino sulfonamide",
                    "into": "2.2.1.2", "into_label": "...", "by": "llm", "reason": "detail"}]
    r["rx"] = {"k1": ["A>>B"], "k2": ["C>>D"]}
    log = K.restore_merges(r, FakeRestorer("m", "t"), 2, tmp_path, lambda *a, **k: None)
    new = [c for c, l in r["added"].items() if l.startswith("N-Boc")]
    assert len(new) == 1 and new[0] != "2.2.1.3"            # restored under a fresh code, not the retired one
    assert r["results"]["C1"]["code"] == new[0] and r["results"]["C2"]["code"] == "2.2.1.2"
    assert [e["action"] for e in log] == ["restore", "reassign"]


class FakeGate:
    def __init__(self, model, thinking, key=None):
        self.records = []

    def generate_json(self, system, user, schema, label=""):
        import re
        if label == "gate":  # approve merges, reject renames
            js = [{"id": i, "verdict": "incorrect" if "RENAME" in block else "correct", "error_type": "none", "reason": ""}
                  for i, block in re.findall(r"edit (\S+) (RENAME|MERGE)", user)]
            return json.dumps({"judgments": js}), {}
        return FakeReviewer(None, None).generate_json(system, user, schema, label)


def test_gate_applies_only_approved_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "make_client", FakeGate)
    a = run("a", {"2.2.13": "Sulfamide formation from Sulfonyldiimidazoles",
                  "2.2.14": "Sulfamide formation from Sulfamoyl Imidazolium Salts",
                  "3.1.1.2": "N-Boc-Amino Heteroaryl Chloride + Aryl Boronic Acid to Amino-Heteroaryl Arene"},
            {"C1": res("2.2.13"), "C3": res("3.1.1.2")})
    s = K.consolidate([a], dict(BASE), tmp_path, verbose=False, gate=True)
    tax = json.loads((tmp_path / "taxonomy_consolidated.json").read_text())
    assert tax["2.2.13"] == "Sulfamide formation from Sulfonyldiimidazoles"   # rename rejected
    assert "2.2.14" not in tax and "3.1.1.2" not in tax                        # merges approved
    assert s["gate"]["proposed"] == 3 and s["gate"]["verdicts"] == {"incorrect": 1, "correct": 2}
