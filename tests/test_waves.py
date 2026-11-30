"""Offline tests for cleaning and the parallel / batch wave modes (fake Gemini)."""

import json

import pytest

from agentic_reaction_classifier.curate import curate_llm, dedupe, merge_into, resolve

TAX = {"5.1": "Deprotections", "5.1.2": "Amine PG cleavage", "5.1.2.1": "Carbamate Cleavage",
       "5.1.2.1.1": "Cleavage of Boc Carbamate", "5.1.2.1.1.1": "cond: Acidic cleavage"}


def test_dedupe_merges_new_twins_and_moves_children():
    flat = {**TAX, "5.1.2.1.2": "Deprotection of N-Boc Sulfoximine", "5.1.2.1.2.1": "cond: Acidic cleavage",
            "5.1.2.1.3": "Deprotection of N-Boc sulfoximine", "5.1.2.1.3.1": "cond: Basic cleavage"}
    added = {k: v for k, v in flat.items() if k not in TAX}
    log = []
    remap = dedupe(flat, added, list(added), log)
    assert remap["5.1.2.1.3"] == "5.1.2.1.2"
    assert flat["5.1.2.1.2.2"] == "cond: Basic cleavage"  # child moved and renumbered
    assert remap["5.1.2.1.3.1"] == "5.1.2.1.2.2"
    assert "5.1.2.1.3" not in flat and "5.1.2.1.3" not in added
    assert [m["by"] for m in log] == ["deterministic"]


def test_dedupe_never_merges_different_chemistry():
    """Regression: 'sulfoximine' vs 'sulfonamide' look alike as strings but are different classes."""
    flat = {**TAX, "5.1.2.1.9": "Deprotection of N-tert-Butoxycarbonyl (Boc) Sulfonamide",
            "5.1.2.1.31": "Deprotection of N-tert-Butoxycarbonyl (Boc) Sulfoximine"}
    added = {"5.1.2.1.31": flat["5.1.2.1.31"]}
    assert dedupe(flat, added, ["5.1.2.1.31"], []) == {} and "5.1.2.1.31" in added


def test_merge_lines_renumbers_lookalike_collisions():
    from agentic_reaction_classifier import merge_lines
    base = {**TAX, "5.1.2.1.9": "Deprotection of N-Boc Sulfonamide"}
    _new, added, remap, _ = merge_lines(base, [("5.1.2.1.9", "Deprotection of N-Boc Sulfoximine")])
    assert remap == {"5.1.2.1.9": "5.1.2.1.10"} and added == {"5.1.2.1.10": "Deprotection of N-Boc Sulfoximine"}


def test_dedupe_prefers_existing_line():
    flat = {**TAX, "5.1.2.1.2": "Cleavage of BOC carbamate"}
    added = {"5.1.2.1.2": flat["5.1.2.1.2"]}
    remap = dedupe(flat, added, ["5.1.2.1.2"], [])
    assert remap == {"5.1.2.1.2": "5.1.2.1.1"} and added == {}


def test_merge_into_merges_twin_children():
    flat = {**TAX, "5.1.2.1.2": "Boc carbamate removal", "5.1.2.1.2.1": "cond: Acidic Cleavage"}
    added = {k: v for k, v in flat.items() if k not in TAX}
    remap = {}
    merge_into(flat, added, "5.1.2.1.2", "5.1.2.1.1", remap)
    assert remap == {"5.1.2.1.2.1": "5.1.2.1.1.1", "5.1.2.1.2": "5.1.2.1.1"} and added == {}
    assert resolve("5.1.2.1.2.1", remap) == "5.1.2.1.1.1"


class FakeCurator:
    def __init__(self, decisions):
        self.decisions, self.users = decisions, []

    def generate_json(self, system, user, schema, label=""):
        self.users.append(user)
        return json.dumps({"decisions": self.decisions}), {"kind": "generate", "label": label, "cost_usd": 0.01}


def test_curator_applies_only_valid_decisions():
    flat = {**TAX, "5.1.2.1.2": "N-Boc sulfoximine deprotection", "5.1.2.1.3": "Removal of Boc from sulfoximines",
            "5.1.2.1.4": "Boc sulfonimidamide deprotection"}
    added = {k: v for k, v in flat.items() if k not in TAX}
    llm = FakeCurator([{"code": "5.1.2.1.3", "duplicate_of": "5.1.2.1.2", "reason": "same"},
                       {"code": "5.1.2.1.4", "duplicate_of": "", "reason": "distinct"},
                       {"code": "5.1.2.1.2", "duplicate_of": "5.1.2", "reason": "not a candidate: refused"}])
    log = []
    remap = curate_llm(llm, flat, added, list(added), log)
    assert remap == {"5.1.2.1.3": "5.1.2.1.2"} and [m["by"] for m in log] == ["llm"]
    assert '<new_line code="5.1.2.1.3"' in llm.users[0] and "5.1.2.1.1 Cleavage of Boc Carbamate [EXISTING]" in llm.users[0]
    assert "5.1.2.1.4" in added


# ---------------------------------------------------------------- wave orchestration

class FakeWaveGemini:
    """Every call answers all its cohorts with a NEW class under 5.1.2.1, always proposed as code
    5.1.2.1.31 with label variants, so parallel calls collide and cleaning must merge them."""
    calls = 0
    batch_state = "done"
    jobs: dict = {}  # server side: survives across "processes", like real batch jobs

    def __init__(self, model, thinking_level, key=None):
        self.records, self.cache_name, self.cache_system = [], None, None

    def open_cache(self, system, ttl_s):
        self.cache_name, self.cache_system = f"cachedContents/{len(self.records)}", system
        self.records.append({"kind": "cache_create", "cost_usd": 0.05})

    def attach_cache(self, state, system, ttl_s):
        self.cache_name, self.cache_system = state["name"], system
        return True

    def refresh_cache(self, ttl_s):
        pass

    def cache_state(self):
        return {"name": self.cache_name, "created_at": 0, "tokens": 0} if self.cache_name else None

    def storage_cost_so_far(self):
        return 0.0

    def close_cache(self):
        self.cache_name = self.cache_system = None

    def _answer(self, user):
        FakeWaveGemini.calls += 1
        n = user.count('<cohort id="K')
        variant = ["Deprotection of N-Boc Sulfoximine", "Deprotection of N-Boc sulfoximine"][FakeWaveGemini.calls % 2]
        return json.dumps({
            "cohorts": [{"cohort_id": f"K{k}", "core_transformation": "", "decision": "extend",
                         "assigned_code": "5.1.2.1.31", "rationale": ""} for k in range(1, n + 1)],
            "new_lines": [{"code": "5.1.2.1.31", "label": variant, "for_cohorts": ["K1"]}]})

    def generate_json(self, system, user, schema, label=""):
        if label.startswith("curate"):
            rec = {"kind": "generate", "label": label, "cost_usd": 0.01}
            self.records.append(rec)
            return json.dumps({"merges": []}), rec
        rec = {"kind": "generate", "label": label, "cost_usd": 0.10, "latency_s": 1.0, "error": None}
        self.records.append(rec)
        return self._answer(user), rec

    def submit_batch(self, system, users, schema, label):
        name = f"batches/{len(self.jobs)}"
        self.jobs[name] = users
        return [{"name": name, "n": len(users)}]

    def wait_batches(self, jobs, poll_s=60, deadline=None, cache_ttl_s=3600):
        return FakeWaveGemini.batch_state

    def batch_results(self, jobs, label):
        out = []
        for j in jobs:
            for u in self.jobs.get(j["name"], [None] * j["n"]):
                rec = {"kind": "generate", "label": label, "cost_usd": 0.05, "batch": True, "error": None}
                self.records.append(rec)
                out.append((self._answer(u) if u else "", rec))
        return out


@pytest.fixture
def fake(monkeypatch):
    import agentic_reaction_classifier.classifier as C
    monkeypatch.setattr(C, "Gemini", FakeWaveGemini)
    FakeWaveGemini.calls, FakeWaveGemini.batch_state, FakeWaveGemini.jobs = 0, "done", {}
    return C


RX = [f"C{'C' * i}O>>C{'C' * i}=O" for i in range(30)]
KEYS = [f"k{i}" for i in range(30)]


def test_parallel_waves_merge_colliding_classes(fake):
    res = fake.classify(RX, KEYS, cohorts_per_call=5, verbose=False, mode="parallel", parallel=4,
                        wave_batches=4, curate="deterministic")
    assert res.status == "complete" and FakeWaveGemini.calls == 6  # waves of 2 and 4 calls
    codes = {c.code for c in res.cohorts}
    assert codes == {"5.1.2.1.31"}  # every parallel duplicate was merged into one class
    assert sum(1 for c in res.added if c.startswith("5.1.2.1.")) == 1


def test_batch_wave_resumes_after_time_stop(fake, tmp_path):
    ck = tmp_path / "ck.json"
    FakeWaveGemini.batch_state = "time"
    first = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, mode="batch", wave_batches=8,
                          curate="off", checkpoint=ck)
    assert first.status == "time" and json.loads(ck.read_text())["inflight"]["jobs"]
    assert FakeWaveGemini.calls == 0  # submitted, nothing answered yet
    FakeWaveGemini.batch_state = "done"
    second = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, mode="batch", wave_batches=8,
                           curate="off", checkpoint=ck)  # a new process picks the job up
    assert second.status == "complete" and json.loads(ck.read_text())["inflight"] is None
    assert len(FakeWaveGemini.jobs) == 2  # the first wave was not resubmitted; one more wave for the rest
    gen = [r for r in second.calls if r.get("kind") == "generate"]
    assert len(gen) == 3 and all(r.get("batch") for r in gen)  # no interactive re-runs


def test_batch_mode_completes(fake, tmp_path):
    res = fake.classify(RX, KEYS, cohorts_per_call=10, verbose=False, mode="batch", wave_batches=8,
                        curate="deterministic", checkpoint=tmp_path / "ck.json")
    assert res.status == "complete" and {c.decision for c in res.cohorts} == {"extend"}
    assert all(r.get("batch") for r in res.calls if r.get("kind") == "generate")


def test_sequential_fingerprint_unchanged_by_new_options(fake, tmp_path):
    """The sequential checkpoint fingerprint must not depend on the wave options."""
    import agentic_reaction_classifier.classifier as C
    a = C._fingerprint("s", [], [], "m", "MEDIUM", 10)
    b = C._fingerprint("s", [], [], "m", "MEDIUM", 10, "parallel")
    assert a != b
