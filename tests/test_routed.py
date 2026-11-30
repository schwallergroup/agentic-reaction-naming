"""Routed mode (offline, fake Gemini)."""

import json
import re

import pytest

import agentic_reaction_classifier.classifier as C

RX = [f"C{'C' * i}O>>C{'C' * i}=O" for i in range(25)]
KEYS = [f"k{i}" for i in range(25)]


class FakeRouted:
    """Router: every cohort -> 2.1. Classifier: "existing" 2.1.2.1 (5.1.2.1 in branch 5.1);
    the reaction CCCO>>CCC=O is sent from 2.1 to 5.1, and every call proposes a line
    outside its branch."""
    calls: list = []

    opened: list = []

    def __init__(self, model, thinking_level, key=None):
        self.records, self.cache_name, self.caches = [], None, {}

    def open_caches(self, systems, ttl_s):
        for sy in systems:
            FakeRouted.opened.append(sy)
            self.caches[sy] = {"name": f"cachedContents/{len(FakeRouted.opened)}", "t0": 0, "tokens": 0}
            self.records.append({"kind": "cache_create", "cost_usd": 0.0})

    def attach_caches(self, states): self.caches.update(states)
    def refresh_caches(self, ttl_s): pass
    def close_caches(self): self.caches = {}
    def open_cache(self, *a): pass
    def close_cache(self): pass
    def refresh_cache(self, *a): pass
    def cache_state(self): return None
    def storage_cost_so_far(self): return 0.0

    def generate_json(self, system, user, schema, label="", thinking_level=None):
        FakeRouted.calls.append((label, system, user, thinking_level))
        cohorts = re.findall(r'<cohort id="(K\d+)">\s*<reactions>\s*R1:\s*reactants: (\S+)', user)
        if "routes" in schema["properties"]:
            out = {"routes": [{"cohort_id": k, "level2": "2.1"} for k, _rx in cohorts]}
        else:
            branch = re.search(r"<subtree>\s*\d+ [^\n]*\n(\d+\.\d+) ", system).group(1)
            res = []
            for k, rx in cohorts:
                if rx == "CCCO" and branch == "2.1":
                    res.append({"cohort_id": k, "core_transformation": "", "decision": "other_branch",
                                "assigned_code": "5.1", "rationale": ""})
                else:
                    code = {"2.1": "2.1.2.1", "5.1": "5.1.2.1"}[branch]
                    res.append({"cohort_id": k, "core_transformation": "", "decision": "existing",
                                "assigned_code": code, "rationale": ""})
            out = {"cohorts": res, "new_lines": [{"code": "7.1.1.99", "label": "Outside", "for_cohorts": []}]}
        rec = {"kind": "generate", "label": label, "cost_usd": 0.01, "latency_s": 1.0, "error": None,
               "prompt_tokens": len(system) // 3, "cached_tokens": 0}
        self.records.append(rec)
        return json.dumps(out), rec


@pytest.fixture
def routed(monkeypatch):
    monkeypatch.setattr(C, "Gemini", FakeRouted)
    FakeRouted.calls, FakeRouted.opened = [], []
    return C


def test_routed_run_classifies_in_branch_and_reroutes(routed, tmp_path):
    res = routed.classify(RX, KEYS, mode="parallel", route=True, verbose=False, curate="off",
                          checkpoint=tmp_path / "ck.json")
    assert res.status == "complete"
    by_rx = {RX[int(c.key[1:])]: c for c in res.cohorts}
    assert by_rx["CCCO>>CCC=O"].code == "5.1.2.1" and by_rx["CCCO>>CCC=O"].branch == "5.1"
    others = [c for r, c in by_rx.items() if r != "CCCO>>CCC=O"]
    assert all(c.code == "2.1.2.1" and c.branch == "2.1" and c.decision == "existing" for c in others)
    assert res.added == {} and any("outside the routed sub class" in r[2] for r in res.rejected)
    routers = [c for c in FakeRouted.calls if c[0].startswith("route")]
    assert routers and all(c[3] == "MEDIUM" for c in routers)
    full = len(C.system_prompt(C.load_taxonomy()))
    for label, system, _u, _l in FakeRouted.calls:
        if not label.startswith("route"):
            assert len(system) < full / 3 and "<subtree>" in system
    ck = json.loads((tmp_path / "ck.json").read_text())
    assert ck["routes"][by_rx["CCCO>>CCC=O"].cohort_id] == ["5.1", 1]
    # the first wave sends sub class 2.1 two calls: its prompt gets an explicit cache
    assert any("<subtree>" in sy and "\n2.1.2.1 " in sy for sy in FakeRouted.opened)


def test_routed_prompts_share_the_outline_prefix():
    t = C.load_taxonomy()
    a, b = C.routed_prompt(t, "2.1"), C.routed_prompt(t, "5.1")
    first_diff = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    assert "</taxonomy_outline>" in a[:first_diff]
    assert "\n2.1.2.1 " in a and "\n2.1.2.1 " not in b and "\n5.1.2.1.1 " in b


def test_route_needs_parallel_mode(routed):
    with pytest.raises(ValueError):
        routed.classify(RX, KEYS, mode="sequential", route=True, verbose=False)


class FakeRoutedBatch(FakeRouted):
    """Batch API: answers every request like the interactive fake, one job per submission."""
    jobs: dict = {}

    def submit_batch(self, system, users, schema, label, thinking_level=None):
        systems = system if isinstance(system, list) else [system] * len(users)
        name = f"batches/{len(FakeRoutedBatch.jobs)}"
        FakeRoutedBatch.jobs[name] = [self.generate_json(sy, u, schema, label=label) for sy, u in zip(systems, users)]
        return [{"name": name, "n": len(users)}]

    def wait_batches(self, jobs, poll_s=60, deadline=None, cache_ttl_s=3600):
        return "done"

    def batch_results(self, jobs, label):
        return [r for j in jobs for r in FakeRoutedBatch.jobs[j["name"]]]


def test_routed_batch_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "Gemini", FakeRoutedBatch)
    FakeRouted.calls, FakeRouted.opened, FakeRoutedBatch.jobs = [], [], {}
    res = C.classify(RX, KEYS, mode="batch", route=True, verbose=False, curate="off", checkpoint=tmp_path / "ck.json")
    assert res.status == "complete" and FakeRoutedBatch.jobs
    by_rx = {RX[int(c.key[1:])]: c for c in res.cohorts}
    assert by_rx["CCCO>>CCC=O"].code == "5.1.2.1"
    assert all(c.code == "2.1.2.1" for r, c in by_rx.items() if r != "CCCO>>CCC=O")
    assert json.loads((tmp_path / "ck.json").read_text())["inflight"] is None


def test_routed_batch_routes_through_the_batch_api(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "Gemini", FakeRoutedBatch)
    FakeRouted.calls, FakeRouted.opened, FakeRoutedBatch.jobs = [], [], {}
    res = C.classify(RX, KEYS, mode="batch", route=True, verbose=False, curate="off", route_chunk=5, first_wave=4)
    assert res.status == "complete"
    router_jobs = [c for c in FakeRouted.calls if c[0] == "arc-router"]
    interactive_router = [c for c in FakeRouted.calls if c[0].startswith("router ")]
    assert router_jobs and not interactive_router
    assert all(c.code in ("2.1.2.1", "5.1.2.1") for c in res.cohorts)


def test_preroute_routes_everything_in_one_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "Gemini", FakeRoutedBatch)
    FakeRouted.calls, FakeRouted.opened, FakeRoutedBatch.jobs = [], [], {}
    res = C.classify(RX, KEYS, mode="batch", route=True, verbose=False, curate="off", route_chunk=5, preroute=25)
    assert res.status == "complete"
    router_calls = [c for c in FakeRouted.calls if c[0] == "arc-router"]
    assert len(router_calls) == 5   # 25 cohorts / 5 per call, all in the first (and only) router job


class FlakyBatch(FakeRoutedBatch):
    """The first classification job loses half of its answers."""
    failed_once = False

    def batch_results(self, jobs, label):
        out = super().batch_results(jobs, label)
        if label.startswith("routed-wave") and not FlakyBatch.failed_once:
            FlakyBatch.failed_once = True
            out = [("", {**rec, "error": "JOB_STATE_EXPIRED"}) if i % 2 == 0 else (t, rec)
                   for i, (t, rec) in enumerate(out)]
        return out


def test_batch_failures_are_requeued_not_redone(monkeypatch):
    monkeypatch.setattr(C, "Gemini", FlakyBatch)
    FakeRouted.calls, FakeRouted.opened, FakeRoutedBatch.jobs, FlakyBatch.failed_once = [], [], {}, False
    res = C.classify(RX, KEYS, mode="batch", route=True, verbose=False, curate="off", first_wave=4)
    assert res.status == "complete" and all(c.decision == "existing" for c in res.cohorts)
    interactive = [c for c in FakeRouted.calls if c[0].startswith("C0")]  # normal calls carry cohort-id labels
    assert not interactive
