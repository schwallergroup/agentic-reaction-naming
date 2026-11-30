"""Offline tests of rule writing, the precision filter, rule checks, the step-order judge and
full traces. The LLM is a stand-in: no API key and no network."""

import json
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest

from agentic_reaction_classifier import centre, confirm, rules, step_order

OX = "[C;H2;D2;+0:1]-[O;H1;D1;+0:2]>>[C;H1;D2;+0:1]=[O;H0;D1;+0:2]"
RING = "[#7]1~[#6]~[#6]~[#6]~[#6]1"
OXIDATIONS = [  # atom-mapped primary alcohol -> aldehyde
    "[CH3:1][CH2:2][CH2:3][OH:4]>>[CH3:1][CH2:2][CH:3]=[O:4]",
    "[CH3:1][CH2:2][CH2:3][CH2:4][OH:5]>>[CH3:1][CH2:2][CH2:3][CH:4]=[O:5]",
    "[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[CH2:7][OH:8]>>[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[CH:7]=[O:8]",
    "[CH3:1][CH:2]([CH3:3])[CH2:4][OH:5]>>[CH3:1][CH:2]([CH3:3])[CH:4]=[O:5]",
    "[Cl:1][CH2:2][CH2:3][CH2:4][OH:5]>>[Cl:1][CH2:2][CH2:3][CH:4]=[O:5]",
]
# oxidation plus an ester hydrolysis elsewhere in the same record
TWO_STEP = "[CH3:1][O:2][C:3](=[O:4])[CH2:5][CH2:6][OH:7]>>[OH:2][C:3](=[O:4])[CH2:5][CH:6]=[O:7]"
RING_CLOSURES = [
    "[NH2:1][CH2:2][CH2:3][CH2:4][CH2:5][Br:6]>>[NH:1]1[CH2:2][CH2:3][CH2:4][CH2:5]1",
    "[NH2:1][CH2:2][CH2:3][CH2:4][CH:5]([CH3:7])[Br:6]>>[NH:1]1[CH2:2][CH2:3][CH2:4][CH:5]1[CH3:7]",
    "[NH2:1][CH:2]([CH3:7])[CH2:3][CH2:4][CH2:5][Cl:6]>>[NH:1]1[CH:2]([CH3:7])[CH2:3][CH2:4][CH2:5]1",
]
AMIDE = "[CH3:1][C:2](=[O:3])[Cl:4].[NH2:5][CH3:6]>>[CH3:1][C:2](=[O:3])[NH:5][CH3:6]"


class FakeLLM:
    def __init__(self, answers):
        self.answers, self.prompts, self.records = list(answers), [], []

    def generate_json(self, system, user, schema, max_output_tokens=65536, label="", thinking_level=None):
        self.prompts.append((system, user, label, thinking_level))
        a = self.answers[min(len(self.prompts), len(self.answers)) - 1]
        rec = {"kind": "generate", "label": label, "cost_usd": 0.01, "error": None}
        self.records.append(rec)
        return (a if isinstance(a, str) else json.dumps(a)), rec


def test_strict_and_centre_matching():
    m = centre.match(OXIDATIONS + [TWO_STEP, AMIDE], [OX], n_jobs=1)[OX]
    assert m["strict"] == [0, 1, 2, 3, 4]              # the two-step record is not reproduced whole
    assert m["centre"] == [0, 1, 2, 3, 4, 5]           # but the oxidation's own change is in it
    assert centre.match(OXIDATIONS * 3, [OX], n_jobs=2, chunk=4) == centre.match(OXIDATIONS * 3, [OX], n_jobs=1)


def test_ring_rules():
    assert all(centre.forms_ring(r) for r in RING_CLOSURES) and not centre.forms_ring(OXIDATIONS[0])
    hits = centre.match_rings(RING_CLOSURES + OXIDATIONS, [RING], n_jobs=1)[RING]
    assert hits == [0, 1, 2]
    mixed = centre.match_rules(RING_CLOSURES, [OX, "ring:" + RING], n_jobs=1)
    assert mixed["ring:" + RING] == {"strict": [], "centre": [0, 1, 2]} and mixed[OX]["centre"] == []


def cls(**kw):
    return rules.RuleClass("7.1.1", "Primary alcohol to aldehyde", OXIDATIONS, OXIDATIONS, size=100,
                           templates=[OX] * len(OXIDATIONS), **kw)


def test_write_rules_feeds_back_false_positives():
    bg = rules.Background([OXIDATIONS[0], OXIDATIONS[1], AMIDE], ["7.2.1", "9.9.9", "2.1.1"], corpus_size=3)
    llm = FakeLLM([{"reasoning": "r", "smirks": [OX]}])
    rec = rules.write_rules(cls(), bg, llm, n_jobs=1)
    assert rec["smirks"] == [OX] and len(llm.prompts) == 3      # a false positive keeps the loop going
    system, user, _label, level = llm.prompts[1]
    assert "<false_positives>" in user and "fires on 1 of 3" in user and level == "LOW"
    assert "second, unrelated change" in system                   # centre-mode note
    assert rec["attempts"][0]["fp"] == 1 and rec["attempts"][0]["reasoning"] == "r"


def test_write_rules_drops_imprecise_rules_and_stops_early():
    bg = rules.Background([OXIDATIONS[1], AMIDE], ["9.9.9", "2.1.1"], corpus_size=1_000_000)
    rec = rules.write_rules(cls(), bg, FakeLLM([{"reasoning": "", "smirks": [OX]}]), n_jobs=1)
    assert rec["smirks"] == []                                    # est. precision 100 / (100 + 500k)
    clean = rules.Background([AMIDE], ["2.1.1"], corpus_size=1_000_000)
    llm = FakeLLM([{"reasoning": "", "smirks": [OX]}])
    assert rules.write_rules(cls(), clean, llm, n_jobs=1)["smirks"] == [OX] and len(llm.prompts) == 1


def test_ring_forming_classes_get_ring_rules():
    c = rules.RuleClass("4.1.1", "Pyrrolidine formation", RING_CLOSURES, RING_CLOSURES, templates=[None] * 3)
    bg = rules.Background([AMIDE], ["2.1.1"], corpus_size=10)
    llm = FakeLLM([{"reasoning": "", "smirks": [RING, "not a smarts (("]}])
    rec = rules.write_rules(c, bg, llm, {"attempts": 0}, n_jobs=1)
    assert rec["smirks"] == ["ring:" + RING] and rec["ring_frac"] == 1.0
    assert "ring SMARTS" in llm.prompts[0][0]


def test_precision_filter():
    bg = rules.Background([OXIDATIONS[0], AMIDE], ["9.9.9", "2.1.1"], corpus_size=10)
    rs = {"7.1.1": [OX], "4.1.1": ["ring:" + RING]}
    own = {"7.1.1": OXIDATIONS, "4.1.1": RING_CLOSURES}
    kept, stats = rules.precision_filter(rs, own, {"7.1.1": 100, "4.1.1": 50}, bg, t=0.5, n_jobs=1)
    assert kept == rs and stats[("7.1.1", OX)] == (100.0, 5.0)
    bg.corpus_size = 10_000
    kept, _ = rules.precision_filter(rs, own, {"7.1.1": 100, "4.1.1": 50}, bg, t=0.5, n_jobs=1)
    assert kept == {"7.1.1": [], "4.1.1": ["ring:" + RING]}
    kept, _ = rules.precision_filter(rs, own, {"7.1.1": 100, "4.1.1": 50}, bg, equivalent={"7.1.1": ["9.9"]}, n_jobs=1)
    assert kept["7.1.1"] == [OX]                                  # a judged duplicate is not a false positive


def test_confirm_verdicts():
    rs = {"7.1.1": [OX], "4.1.1": ["ring:" + RING]}
    rx = [OXIDATIONS[0], TWO_STEP, RING_CLOSURES[0], AMIDE, AMIDE]
    codes = ["7.1.1.3", "7.1.1", "4.1.1", "7.1.1", "1.1"]
    want = ["whole_product", "change_only", "ring", "no", "no_rules"]
    assert confirm.confirm(rx, codes, rs, n_jobs=1) == want
    assert confirm.confirm(rx * 3, codes * 3, rs, n_jobs=2, chunk=1) == want * 3
    assert confirm.rule_class("7.1.1.3.2", rs) == "7.1.1" and confirm.rule_class("7.1", rs) is None


RECORD = {"id": "r1", "reaction": "[CH3:1][OH:2]>>[CH2:1]=[O:2]",
          "routes": [{"steps": ["A>>B", "B>>C"], "names": ["Oxidation", "Hydrolysis"]},
                     {"steps": ["A>>D", "D>>C"], "names": ["Hydrolysis", "Oxidation"]}]}


def test_step_order_judge():
    llm = FakeLLM([{"verdict": "1", "reason": "the aldehyde would not survive"}])
    out = step_order.judge(llm, RECORD)
    assert out["verdict"] == "1" and out["orders"] == ["Oxidation > Hydrolysis", "Hydrolysis > Oxidation"]
    user = llm.prompts[0][1]
    assert "CO>>C=O" in user and ":1]" not in user and "Route 1:" in user
    long = "x" * 5000
    out = step_order.judge(FakeLLM([long]), RECORD)
    assert out["verdict"] == "error" and out["raw"] == long        # kept whole
    with pytest.raises(ValueError):
        step_order.judge(llm, {"id": "bad", "routes": []})


def test_traces_are_complete(tmp_path, monkeypatch):
    from agentic_reaction_classifier import llm as L
    monkeypatch.setenv("ARC_TRACE_DIR", str(tmp_path))
    usage = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0,
               cache_creation=None, iterations=None)
    msg = NS(content=[NS(type="thinking", thinking="t" * 20000), NS(type="text", text='{"ok": 1}')],
             usage=usage, stop_reason="end_turn", model="claude-opus-5-5")
    seen = {}

    class Stream:
        def get_final_message(self):
            return msg

    @contextmanager
    def stream(**kw):
        seen.update(kw)
        yield Stream()

    c = object.__new__(L.Claude)
    c.model, c.thinking_level, c.records, c.caches = "claude-opus-5-5", "MEDIUM", [], {}
    c.cache_name = c.cache_system = None
    c.client = NS(beta=NS(messages=NS(stream=stream)))
    system, user = "S" * 50_000, "U" * 100_000
    text, rec = c.generate_json(system, user, {"type": "object"}, label="t")
    assert text == '{"ok": 1}' and rec["cost_usd"] == pytest.approx((10 * 4 + 5 * 20) / 1e6)
    assert seen["thinking"] == {"type": "adaptive", "display": "summarized"}
    line = json.loads((tmp_path / "calls.jsonl").read_text())
    assert line["user"] == user and "t" * 20000 in line["response"]
    assert (tmp_path / "systems" / f"{line['system_sha']}.txt").read_text() == system
    monkeypatch.delenv("ARC_TRACE_DIR")
    c.generate_json(system, user, {"type": "object"})
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1   # off: nothing written
