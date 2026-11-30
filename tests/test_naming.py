"""name_reactions and `arc name` (offline: no API calls; a fake model for the LLM step)."""

import json
import re
import sys

import pandas as pd
import pytest

import agentic_reaction_classifier.classifier as C
from agentic_reaction_classifier.naming import COLUMNS, cli, load_rules, name_reactions

# USPTO v2 records whose rule check was "exact": (record class, reaction)
NAMED = [
    ("2.4.1.2.2", "[NH:6]1[CH2:7][CH:8]1[C:9]#[N:10].Cl[C:4]([O:3][CH2:2][CH3:1])=[O:5]>>"
                  "[CH3:1][CH2:2][O:3][C:4](=[O:5])[N:6]1[CH2:7][CH:8]1[C:9]#[N:10]"),
    ("1.1.1.2", "[NH2:1][CH2:2][CH2:3][NH2:4].Cl[CH2:5][c:6]1[n:7][cH:8][cH:9][s:10]1>>"
                "[NH2:1][CH2:2][CH2:3][NH:4][CH2:5][c:6]1[n:7][cH:8][cH:9][s:10]1"),
    ("1.3.6.1", "Br[c:6]1[n:7][n:8][cH:9][s:10]1.[NH2:1][CH2:2][CH2:3][CH2:4][NH2:5]>>"
                "[NH2:1][CH2:2][CH2:3][CH2:4][NH:5][c:6]1[n:7][n:8][cH:9][s:10]1"),
    ("2.1.5.17", "[CH2:1]=[C:2]1[O:3][C:5](=[O:6])[CH2:4]1.[NH2:7][CH2:8][C:9]#[N:10]>CO>"
                 "[CH3:1][C:2](=[O:3])[CH2:4][C:5](=[O:6])[NH:7][CH2:8][C:9]#[N:10]"),
]
# no SMIRKS fires; a ring rule does (record class 4.1.4.2.61, a quinoline synthesis)
RING = ("O=[N+:5]([O-])[c:4]1[cH:3][cH:2][cH:1][cH:10][cH:9]1.[CH3:6][CH:7]=[CH2:8]>>"
        "[cH:1]1[cH:2][cH:3][c:4]2[n:5][cH:6][cH:7][cH:8][c:9]2[cH:10]1")
# a two-step record (Gabriel amine + alkylation written as one step), error_type multi_step
MULTI_STEP = ("[NH2:5][c:6]1[n:7][s:8][cH:9][n:10]1.O=C1c2ccccc2C(=O)[N:1]1[CH2:2][CH2:3][CH2:4]Br>>"
              "[NH2:1][CH2:2][CH2:3][CH2:4][NH:5][c:6]1[n:7][s:8][cH:9][n:10]1")


def test_rules_are_ordered_and_bundled():
    rules = load_rules()
    assert len(rules) == 13175 and {"name", "smirks", "class", "source"} <= set(rules[0])


def test_free_rules_name_known_reactions_without_maps():
    rx = [r for _c, r in NAMED]
    unmapped = [re.sub(r":\d+\]", "]", r) for r in rx]
    df = name_reactions(rx + unmapped + [RING], n_jobs=1, error_model=False)
    assert list(df.columns) == COLUMNS and len(df) == 2 * len(NAMED) + 1
    for k, (code, _r) in enumerate(NAMED):
        for row in (df.iloc[k], df.iloc[k + len(NAMED)]):  # the rules need no atom maps
            assert row.code == code and row.source == "rule" and row.confidence == "medium" and row["name"]
    ring = df.iloc[-1]
    assert ring.code == "4.1.4.2" and ring.source == "rule" and ring.confidence == "low"


def test_rules_in_parallel_give_the_same_names():
    rx = [r for _c, r in NAMED] * 3 + [RING, MULTI_STEP]
    a = name_reactions(rx, n_jobs=1, error_model=False)
    b = name_reactions(rx, n_jobs=2, error_model=False)
    pd.testing.assert_frame_equal(a, b)


def test_error_model_flags_a_multi_step_record():
    pytest.importorskip("drfp")
    pytest.importorskip("torch")
    df = name_reactions([NAMED[0][1], MULTI_STEP], n_jobs=1)
    assert df.flag.tolist() == ["", "multi_step"]
    assert df.p_error[0] < 0.1 and df.p_error[1] > 0.9
    assert df.source.tolist() == ["rule", "none"]


def test_error_model_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "drfp", None)  # import fails as if not installed
    with pytest.raises(ImportError, match=r"\[free\]"):
        name_reactions([NAMED[0][1]], n_jobs=1)


class FakeGemini:
    """Sequential classifier: the multi-step record is not a reaction, everything else 4.1.4.2."""
    calls: list = []

    def __init__(self, model, thinking_level, key=None):
        self.records, self.cache_name = [], None

    def open_cache(self, *a): pass
    def close_cache(self): pass
    def refresh_cache(self, *a): pass
    def cache_state(self): return None
    def storage_cost_so_far(self): return 0.0

    def generate_json(self, system, user, schema, label="", thinking_level=None, **kw):
        FakeGemini.calls.append(user)
        res = []
        for k, rx in re.findall(r'<cohort id="(K\d+)">\s*<reactions>\s*R1:\s*reactants: (\S+)', user):
            if "Br" in rx:
                res.append({"cohort_id": k, "core_transformation": "", "decision": "not_a_reaction",
                            "assigned_code": "", "rationale": "", "invalid_reason": "multi_step"})
            else:
                res.append({"cohort_id": k, "core_transformation": "", "decision": "existing",
                            "assigned_code": "4.1.4.2", "rationale": "", "invalid_reason": "none"})
        rec = {"kind": "generate", "label": label, "cost_usd": 0.01, "latency_s": 1.0, "error": None,
               "prompt_tokens": 1, "cached_tokens": 0}
        self.records.append(rec)
        return json.dumps({"cohorts": res, "new_lines": []}), rec


def test_llm_step_takes_what_the_rules_miss(monkeypatch):
    monkeypatch.setattr(C, "Gemini", FakeGemini)
    FakeGemini.calls = []
    rx = [NAMED[0][1], MULTI_STEP, "CC(C)(C)C>>CC(C)(C)CC"]  # rule hit, no rule (error), no rule
    df = name_reactions(rx, llm=True, budget_usd=1.0, n_jobs=1, error_model=False)
    assert df.source.tolist() == ["rule", "llm", "llm"]
    assert df.flag.tolist() == ["", "multi_step", ""]
    assert df.code.tolist() == ["2.4.1.2.2", "", "4.1.4.2"] and df.confidence[2] == "high"
    sent = "".join(FakeGemini.calls)
    assert "reactants: CC(C)(C)C\n" in sent and "[CH]1[C]#[N]" not in sent  # the rule hit is not sent


def test_arc_name_cli(tmp_path, capsys):
    pd.DataFrame({"reaction": [r for _c, r in NAMED]}).to_csv(tmp_path / "in.csv", index=False)
    cli(["name", str(tmp_path / "in.csv"), "-o", str(tmp_path / "out.tsv"), "--no-error-model", "--n-jobs", "1"])
    out = pd.read_csv(tmp_path / "out.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert list(out.columns) == COLUMNS and out.code.tolist() == [c for c, _r in NAMED]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["by_source"] == {"rule": 4}
