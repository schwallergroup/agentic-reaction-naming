"""Offline tests (no API calls)."""

import json

import pytest

from agentic_reaction_classifier import load_taxonomy, merge_lines, system_prompt
from agentic_reaction_classifier.classifier import _assign, _parse
from agentic_reaction_classifier.cohorts import Cohort, build_cohorts, render_batch, split_reaction
from agentic_reaction_classifier.taxonomy import remap_code

TAX = {"5.1": "Deprotections", "5.1.2": "Amine PG cleavage", "5.1.2.1": "Carbamate Cleavage",
       "5.1.2.1.1": "Cleavage of Boc Carbamate", "5.1.2.1.1.1": "cond: Acidic cleavage"}


def test_bundled_taxonomy():
    t = load_taxonomy()
    assert len(t) == 14060 and t["2.1.2.1"]


def test_split_reaction_strips_maps_and_cxsmiles():
    assert split_reaction("[CH3:1][OH:2]>CO>[CH2:1]=[O:2] |f:0.1|") == ("[CH3][OH]", "CO", "[CH2]=[O]")
    assert split_reaction("CCO>>CC=O") == ("CCO", "", "CC=O")
    with pytest.raises(ValueError):
        split_reaction("CCO")


def test_merge_adds_and_skips_existing():
    new, added, remap, rej = merge_lines(TAX, [("5.1.2.1.2", "Deprotection of N-Boc Sulfoximine"),
                                               ("5.1.2.1.2.1", "cond: Acidic cleavage"),
                                               ("5.1.2.1", "Carbamate cleavage")])  # re-listed parent
    assert added == {"5.1.2.1.2": "Deprotection of N-Boc Sulfoximine", "5.1.2.1.2.1": "cond: Acidic cleavage"}
    assert remap == {} and rej == [] and new["5.1.2.1"] == "Carbamate Cleavage"


def test_merge_renumbers_collisions_with_descendants():
    new, added, remap, rej = merge_lines(TAX, [("5.1.2.1.1", "Deprotection of N-Boc Sulfoximine"),
                                               ("5.1.2.1.1.1", "cond: TFA-mediated")])
    assert remap == {"5.1.2.1.1": "5.1.2.1.2", "5.1.2.1.1.1": "5.1.2.1.2.1"}
    assert added == {"5.1.2.1.2": "Deprotection of N-Boc Sulfoximine", "5.1.2.1.2.1": "cond: TFA-mediated"}
    assert TAX["5.1.2.1.1"] == "Cleavage of Boc Carbamate"  # input untouched
    assert remap_code("5.1.2.1.1.1", remap) == "5.1.2.1.2.1"


def test_merge_rejects_level2_and_orphans():
    _new, added, _remap, rej = merge_lines(TAX, [("5.9", "New sub class"), ("5.1.7.1", "Orphan")])
    assert added == {} and {r[0] for r in rej} == {"5.9", "5.1.7.1"}


def test_build_cohorts_groups_dedupes_and_orders():
    rx = ["A>>B", "C>x>D", "A>y>B", "E>>F", "G>>H"]
    cs = build_cohorts(rx, ["k1", "k2", "k1", "k2", None], max_shown=10)
    assert [c.members for c in cs] == [[0, 2], [1, 3], [4]]
    assert cs[0].shown == [0]  # A>>B twice: shown once
    assert cs[2].key == "single-4"


def test_render_batch_is_the_I3_format():
    cs = build_cohorts(["CCO>O>CC=O"], ["k"])
    text = render_batch(cs, ["CCO>O>CC=O"], {"5.1.2.1.2": "X"})
    assert "<retro_template>" not in text and "reagents: O" in text and '<cohort id="K1">' in text
    assert text.index("<taxonomy_additions>") < text.index("<cohorts>")


def test_system_prompt_is_filled_in():
    s = system_prompt(load_taxonomy())
    assert s.startswith("You are an expert organic chemist curating a hierarchical reaction taxonomy.")
    assert "{{" not in s and "1.1 N-substitution with alkyl-X" in s


def test_assign_maps_codes_decisions_and_remaps():
    base = dict(TAX)
    flat, _added, remap, _ = merge_lines(base, [("5.1.2.1.1", "Deprotection of N-Boc Sulfoximine")])
    batch = [Cohort("C00001", "k1", [0]), Cohort("C00002", "k2", [1]), Cohort("C00003", "k3", [2]),
             Cohort("C00004", "k4", [3])]
    data = _parse(json.dumps({"cohorts": [
        {"cohort_id": "K1", "core_transformation": "", "decision": "extend", "assigned_code": "5.1.2.1.1",
         "rationale": ""},
        {"cohort_id": "K2", "core_transformation": "", "decision": "existing", "assigned_code": "5.1.2.1.1.1",
         "rationale": ""},
        {"cohort_id": "K3", "core_transformation": "", "decision": "not_a_reaction", "assigned_code": "",
         "rationale": ""},
    ], "new_lines": []}))
    results = {}
    _assign(batch, data, flat, base, remap, results)
    assert results["C00001"].code == "5.1.2.1.2" and results["C00001"].decision == "extend"
    assert results["C00002"].decision == "existing"
    assert results["C00003"].decision == "not_a_reaction"
    assert results["C00004"].decision == "failed"


# ---------------------------------------------------------------- long runs (fake Gemini)

class FakeGemini:
    """Answers every cohort with an existing code; each call costs $0.10."""
    calls = 0
    fail = False

    def __init__(self, model, thinking_level, key=None):
        self.records, self.cache_name, self.cache_system = [], None, None

    def open_cache(self, system, ttl_s):
        self.cache_name = "cachedContents/fake"
        self.records.append({"kind": "cache_create", "cost_usd": 0.05})

    def attach_cache(self, state, system, ttl_s):
        self.cache_name = state["name"]
        return True

    def refresh_cache(self, ttl_s):
        pass

    def cache_state(self):
        return {"name": self.cache_name, "created_at": 0, "tokens": 0} if self.cache_name else None

    def storage_cost_so_far(self):
        return 0.0

    def close_cache(self):
        self.cache_name = None

    def generate_json(self, system, user, schema, label=""):
        FakeGemini.calls += 1
        if FakeGemini.fail:
            rec = {"kind": "generate", "cost_usd": 0.0, "latency_s": 1.0, "error": "ServerError: 503"}
            self.records.append(rec)
            return "", rec
        n = user.count('<cohort id="K')
        out = {"cohorts": [{"cohort_id": f"K{k}", "core_transformation": "", "decision": "existing",
                            "assigned_code": "2.1.2.1", "rationale": ""} for k in range(1, n + 1)], "new_lines": []}
        rec = {"kind": "generate", "cost_usd": 0.10, "latency_s": 1.0, "error": None}
        self.records.append(rec)
        return json.dumps(out), rec


@pytest.fixture
def fake(monkeypatch):
    import agentic_reaction_classifier.classifier as C
    monkeypatch.setattr(C, "Gemini", FakeGemini)
    FakeGemini.calls, FakeGemini.fail = 0, False
    return C


RX = [f"C{'C' * i}O>>C{'C' * i}=O" for i in range(30)]  # 30 distinct reactions
KEYS = [f"k{i}" for i in range(30)]                     # 30 singleton cohorts -> 3 batches of 10


def test_budget_stops_before_overspending(fake):
    res = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, budget_usd=0.70)
    # cache 0.05 + one call 0.10 = 0.15; next estimate 1.5 * max(0.4, 0.10) = 0.60 -> 0.75 > 0.70: stop
    assert res.status == "budget" and FakeGemini.calls == 1
    assert sum(c.decision == "existing" for c in res.cohorts) == 10
    assert sum(c.decision == "skipped" for c in res.cohorts) == 20
    assert res.cost_usd <= 0.70


def test_checkpoint_resume_finishes_the_rest(fake, tmp_path):
    ck = tmp_path / "ck.json"
    first = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, budget_usd=0.70, checkpoint=ck)
    assert first.status == "budget" and ck.exists()
    second = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, checkpoint=ck)
    assert second.status == "complete" and FakeGemini.calls == 3
    assert all(c.decision == "existing" for c in second.cohorts)
    assert len([r for r in second.calls if r["kind"] == "generate"]) == 3  # history carried over


def test_checkpoint_refuses_other_inputs(fake, tmp_path):
    ck = tmp_path / "ck.json"
    fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, budget_usd=0.70, checkpoint=ck)
    with pytest.raises(ValueError):
        fake.classify(RX[:20], KEYS[:20], cohorts_per_call=10, verbose=False, checkpoint=ck)


def test_api_error_stops_without_marking_failures(fake, tmp_path):
    FakeGemini.fail = True
    res = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, checkpoint=tmp_path / "ck.json")
    assert res.status == "error" and FakeGemini.calls == 1
    assert all(c.decision == "pending" for c in res.cohorts)


class PartialGemini(FakeGemini):
    """First call answers only K1; later calls answer everything."""
    def generate_json(self, system, user, schema, label=""):
        FakeGemini.calls += 1
        n = user.count('<cohort id="K')
        k = 1 if FakeGemini.calls == 1 else n
        out = {"cohorts": [{"cohort_id": f"K{i}", "core_transformation": "", "decision": "existing",
                            "assigned_code": "2.1.2.1", "rationale": ""} for i in range(1, k + 1)], "new_lines": []}
        rec = {"kind": "generate", "cost_usd": 0.10, "latency_s": 1.0, "error": None}
        self.records.append(rec)
        return json.dumps(out), rec


def test_partial_answer_is_completed(monkeypatch):
    import agentic_reaction_classifier.classifier as C
    monkeypatch.setattr(C, "Gemini", PartialGemini)
    FakeGemini.calls = 0
    res = C.classify(RX[:10], KEYS[:10], cohorts_per_call=10, verbose=False, curate="off")
    assert FakeGemini.calls == 2 and all(c.decision == "existing" for c in res.cohorts)


def test_claude_record_costs_every_hop():
    from types import SimpleNamespace as NS

    from agentic_reaction_classifier.llm import _claude_record
    u = NS(input_tokens=1000, cache_read_input_tokens=800_000, cache_creation_input_tokens=0, output_tokens=5000,
           cache_creation=None, iterations=None)
    rec = _claude_record(NS(usage=u, stop_reason="end_turn", model="claude-opus-5-5"), "claude-opus-5-5")
    assert rec["prompt_tokens"] == 801_000 and rec["cached_tokens"] == 800_000 and "served_model" not in rec
    assert rec["cost_usd"] == pytest.approx((1000 * 4 + 800_000 * 0.2 + 5000 * 20) / 1e6)
    hop = dict(cache_read_input_tokens=0, cache_creation_input_tokens=0, cache_creation=None)
    hops = [NS(model="claude-opus-5-5", type="message", input_tokens=100, output_tokens=10, **hop),
            NS(model="claude-opus-4-8", type="fallback_message", input_tokens=100, output_tokens=10, **hop)]
    rec = _claude_record(NS(usage=NS(iterations=hops), stop_reason="end_turn", model="claude-opus-4-8"), "claude-opus-5-5")
    assert rec["served_model"] == "claude-opus-4-8" and rec["prompt_tokens"] == 200
    assert rec["cost_usd"] == pytest.approx((100 * 4 + 10 * 20 + 100 * 5 + 10 * 25) / 1e6)


def test_claude_models_use_the_claude_client(monkeypatch):
    import agentic_reaction_classifier.classifier as C

    class FakeClaude(FakeGemini):
        pass
    monkeypatch.setattr(C, "Claude", FakeClaude)
    monkeypatch.setattr(C, "Gemini", None)
    FakeGemini.calls, FakeGemini.fail = 0, False
    res = C.classify(RX[:10], KEYS[:10], model="claude-opus-5-5", verbose=False, curate="off")
    assert FakeGemini.calls == 1 and all(c.decision == "existing" for c in res.cohorts)
    with pytest.raises(ValueError):
        C.classify(RX[:10], KEYS[:10], model="claude-opus-5-5", mode="batch", verbose=False)
