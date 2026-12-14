"""Contracts for the isolated LP-BTS S1/S2/S3 candidate-selector study."""
import os
import sys
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.coverage_selector_experiment import CoverageSelectorStrategy  # noqa: E402
from lpbts.coverage_selectors import collapse_equal_coverage, select_candidates  # noqa: E402
from scripts.run_coverage_selector_s123 import _alive_auc_value  # noqa: E402


def _candidate(name, members, *, travel=1.0, dwell=2.0, rate=1.0):
    return SimpleNamespace(
        canonical_action_id=name,
        member_sensor_ids=tuple(members),
        travel_time=float(travel),
        estimated_charging_duration=float(dwell),
        min_recipient_rate=float(rate),
        travel_distance=float(travel),
    )


def _state():
    return SimpleNamespace(
        sensor_ids=np.asarray([10, 11, 12, 13]),
        sensor_alive=np.asarray([True, True, True, True]),
        sensor_energies=np.asarray([5.0, 10.0, 20.0, 40.0]),
        sensor_consumption_rate=1.0,
        metadata={"sensor_consumption_rates": [1.0, 1.0, 1.0, 1.0]},
    )


def test_equal_coverage_collapse_is_deterministic_and_physics_aware():
    state = _state()
    slow = _candidate("slow", (10, 11), travel=4, dwell=5, rate=2)
    fast = _candidate("fast", (11, 10), travel=1, dwell=2, rate=1)
    other = _candidate("other", (12, 13), travel=3)
    kept, report = collapse_equal_coverage(state, [slow, other, fast])
    assert [candidate.canonical_action_id for candidate in kept] == ["fast", "other"]
    reversed_kept, _ = collapse_equal_coverage(state, [fast, other, slow])
    assert [candidate.canonical_action_id for candidate in reversed_kept] == [
        candidate.canonical_action_id for candidate in kept
    ]
    assert report["duplicate_signature_candidates_removed"] == 1


def test_s1_s2_s3_contracts_on_same_universe():
    state = _state()
    candidates = [
        _candidate("a", (10, 11)),
        _candidate("b", (11, 12)),
        _candidate("c", (12, 13)),
        _candidate("d", (10,)),
        _candidate("e", (13,)),
    ]
    outputs = {
        method: select_candidates(state, list(reversed(candidates)), method, cap=2)[0]
        for method in ("S1", "S2", "S3")
    }
    assert set().union(*(set(c.member_sensor_ids) for c in outputs["S1"])) == {10, 11, 12, 13}
    assert len(outputs["S2"]) <= 2
    assert len(outputs["S3"]) == 2
    for method in outputs:
        again = select_candidates(state, candidates, method, cap=2)[0]
        assert [c.canonical_action_id for c in outputs[method]] == [
            c.canonical_action_id for c in again
        ]


def test_each_selector_runs_through_unchanged_lpbts_search_contract():
    torch.set_num_threads(1)
    policy = E.load_policy()
    critic = E.load_critic()
    policy_sha = E.sha256_of(E.DEFAULT_POLICY)
    critic_sha = E.sha256_of(E.DEFAULT_CRITIC)
    for method in ("S1", "S2", "S3"):
        world = W.generate_world(1700, f"coverage-selector-test-{method}", {"sensor_count": 30})
        sim = W.build_world_simulator(world, CoverageSelectorStrategy, {
            "policy": policy,
            "critic": critic,
            "policy_sha": policy_sha,
            "critic_sha": critic_sha,
            "selector_method": method,
            "edge_budget": 32,
        }, horizon=100.0)
        sim.route_strategy.select_next_sensor_to_charge(sim.charger, sim.sensors)
        trace = sim.route_strategy.traces[0]
        assert trace["policy_sha"] == policy_sha
        assert trace["critic_sha"] == critic_sha
        assert trace["config"]["edge_budget"] == 32
        assert trace["search"]["edge_tokens"] >= 32
        assert trace["coverage_selector"]["method"] == method
        assert trace["coverage_selector"]["root"]["coverage_fraction"] > 0
        assert sim.route_strategy.fallback_count == 0


def test_structured_alive_auc_is_reduced_only_at_summary_boundary():
    payload = {"schema_version": "alive_auc_v1", "alive_auc": 0.75}
    assert _alive_auc_value(payload) == 0.75
    assert _alive_auc_value(0.5) == 0.5
