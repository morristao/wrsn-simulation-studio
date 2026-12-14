"""Scientific contracts for the opt-in A/B/C/D experiment."""
import os
import sys
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from lpbts import episodes as E, worlds as W
from lpbts.candidate_experiment import (
    CoverageGenerator, ExperimentalPlanner, ExperimentalStrategy, compress_coverage, tree_diagnostics,
)
from lpbts.search import Node
from lpbts.strategy import LPBTSStrategy
from mcts.az_region_search_env import RegionPlanningAction


def test_compression_preserves_coverage_not_just_nearby_coordinates():
    def candidate(key, members, travel, distances):
        return SimpleNamespace(canonical_action_id=key, canonical_stop_point_key=key,
                               member_sensor_ids=members, travel_distance=travel,
                               recipient_distances=distances)
    full = [candidate("a", (1, 2), 1, (9, 9)), candidate("b", (1, 2), 3, (1, 2)),
            candidate("c", (1, 2), 2, (8, 7)), candidate("d", (2, 3), 4, (2, 3)),
            candidate("e", (1,), 5, (0,))]
    kept = compress_coverage(full)
    assert [c.canonical_action_id for c in kept] == ["a", "b", "d", "e"]
    assert {c.member_sensor_ids for c in kept} == {c.member_sensor_ids for c in full}
    assert [c.canonical_action_id for c in compress_coverage(list(reversed(full)))] == [
        c.canonical_action_id for c in kept]


def test_diagnostics_count_cached_stops_and_traversals():
    root = Node(SimpleNamespace(current_time=0), 0)
    child = Node(SimpleNamespace(current_time=10), 1, parent=root)
    grandchild = Node(SimpleNamespace(current_time=30), 2, parent=child)
    root.visit_count = 3
    child.visit_count = 2  # one cached endpoint was not backed up into the node
    grandchild.visit_count = 1
    root.edges = [{"i": 7, "N": 3}]; child.edges = [{"i": 8, "N": 1}]
    root.children = {7: child}; child.children = {8: grandchild}
    diagnostic = tree_diagnostics(root, 3)
    assert diagnostic["traversal_depth_hist"] == {1: 3, 2: 1}
    assert diagnostic["simulation_endpoint_depth_hist"] == {1: 2, 2: 1}
    assert diagnostic["simulation_depth_mean"] == 4 / 3
    assert diagnostic["simulation_horizon_seconds_mean"] == 50 / 3


def build(seed=703, variant="A", budget=64):
    torch.set_num_threads(1)
    world = W.generate_world(seed, f"experiment-contract-{seed}", {"sensor_count": 30})
    sim = W.build_world_simulator(world, ExperimentalStrategy, {
        "policy": E.load_policy(), "critic": E.load_critic(),
        "variant": variant, "edge_budget": budget,
    }, horizon=30000)
    return sim


def test_variant_a_matches_release_actions_values_and_energy():
    experimental = build()
    world = W.generate_world(703, "experiment-contract-703", {"sensor_count": 30})
    release = W.build_world_simulator(world, LPBTSStrategy, {
        "policy": E.load_policy(), "critic": E.load_critic(), "edge_budget": 64,
    }, horizon=30000)
    a = release.route_strategy.select_next_sensor_to_charge(release.charger, release.sensors)
    b = experimental.route_strategy.select_next_sensor_to_charge(experimental.charger, experimental.sensors)
    assert a.get_position() == b.get_position()
    original = release.route_strategy.traces[0]
    measured = experimental.route_strategy.traces[0]
    for key in ("state_hash", "selected_canonical_action_id", "pi_search", "root_V", "sampled", "search"):
        assert original[key] == measured[key]
    assert measured["experiment"]["new_node_depth_mean"] == measured["search"]["effective_depth_mean"]
    assert sum(measured["experiment"]["traversal_depth_hist"].values()) == measured["search"]["edge_tokens"]


def test_retained_actions_use_unchanged_transitions_and_recipients():
    sim = build(variant="B")
    strategy = sim.route_strategy
    state = strategy.state_adapter.extract_state(sim.charger, sim.sensors)
    original = strategy.generator.original.generate(state)
    retained = strategy.generator.generate(state)
    assert {tuple(c.member_sensor_ids) for c in original} == {tuple(c.member_sensor_ids) for c in retained}
    by_id = {c.canonical_action_id: c for c in original}
    for candidate in retained:
        assert by_id[candidate.canonical_action_id] is not None
        assert candidate.position == by_id[candidate.canonical_action_id].position
        action = RegionPlanningAction(charger_id=state.charger_id, target_kind="charging_point",
            target_id=candidate.candidate_id, target_index=None, target_position=candidate.position,
            member_sensor_ids=candidate.member_sensor_ids)
        first = strategy.search_env.step(state, action)
        strategy.search_env.candidate_generator = strategy.generator.original
        second = strategy.search_env.step(state, action)
        strategy.search_env.candidate_generator = strategy.generator
        assert first.current_time == second.current_time
        assert first.charger_energy == second.charger_energy
        np.testing.assert_array_equal(first.sensor_energies, second.sensor_energies)
        np.testing.assert_array_equal(first.sensor_alive, second.sensor_alive)


def test_progressive_unpruning_is_deterministic_and_accounts_for_all_tokens():
    traces = []
    for _ in range(2):
        sim = build(variant="D", budget=128)
        strategy = sim.route_strategy
        strategy.select_next_sensor_to_charge(sim.charger, sim.sensors)
        trace = strategy.traces[0]
        diagnostic = trace["experiment"]
        assert sum(diagnostic["traversal_depth_hist"].values()) == trace["search"]["edge_tokens"]
        assert sum(diagnostic["simulation_endpoint_depth_hist"].values()) == trace["search"]["simulations"]
        assert abs(sum(e["P_eff"] for e in trace["sampled"]) - 1) < 1e-12
        assert trace["search"]["edge_tokens"] >= 128
        planner = strategy._last_planner
        counts = [planner.active_count(n, 32) for n in (0, 4, 16, 100, 1000, 10000)]
        assert counts == sorted(counts)
        assert counts[0] == 2 and counts[-1] == 32
        traces.append(trace)
    for key in ("selected_canonical_action_id", "pi_search", "root_V", "sampled", "search"):
        assert traces[0][key] == traces[1][key]
