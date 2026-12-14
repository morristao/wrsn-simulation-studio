"""Node-local reselection contracts and release compatibility."""
import os
import sys
from dataclasses import replace
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pytest
from lpbts import episodes as E, worlds as W
from lpbts.node_local import NodeLocalPlanner
from lpbts.search import Node
from lpbts.strategy import LPBTSStrategy


class ContextSelector:
    name = "test_distance_context"
    def __init__(self):
        self.calls = []
    def scores(self, state, candidates):
        self.calls.append(state)
        return -np.linalg.norm(np.asarray([c.position for c in candidates]) - state.charger_position, axis=1)


def build():
    torch.set_num_threads(1)
    sim = W.build_world_simulator(W.generate_world(1703, "node-local-contract", {"sensor_count": 30}),
        LPBTSStrategy, {"policy": E.load_policy(), "critic": E.load_critic()}, horizon=30000)
    st = sim.route_strategy
    return st, st.state_adapter.extract_state(sim.charger, sim.sensors)


def test_child_reselects_from_child_state_and_can_add_nonroot_position():
    st, state = build()
    selector = ContextSelector()
    planner = NodeLocalPlanner(st.search_env, st.generator, st.policy, st.critic,
        selector=selector, pool_size=2, edge_budget=16)
    planner.diagnostics = {"generation_calls": 0, "selector_calls": 0,
        "full_candidates_total": 0, "retained_candidates_total": 0,
        "generation_seconds": 0., "selector_seconds": 0., "policy_seconds": 0.}
    root = Node(state, 0)
    planner._expand(root)
    original_ids = {e["action"].canonical_action_id for e in root.edges}
    candidates = st.generator.generate(state)
    far = max(candidates, key=lambda c: c.travel_distance)
    child_state = replace(state, charger_position=far.position, current_time=10.)
    child = Node(child_state, 1, parent=root, action=root.edges[0]["action"])
    planner._expand(child)
    assert selector.calls == [state, child_state]
    assert any(e["action"].canonical_action_id not in original_ids for e in child.edges)
    assert root.edges[0]["action"].canonical_action_id not in {e["action"].canonical_action_id for e in child.edges}
    planner._expand(child)
    assert len(selector.calls) == 2  # cached visits don't rescore unchanged states


def test_node_local_cap_tokens_determinism_and_original_energy_accounting():
    selected = []
    for _ in range(2):
        st, state = build()
        selector = ContextSelector()
        planner = NodeLocalPlanner(st.search_env, st.generator, st.policy, st.critic,
            selector=selector, pool_size=8, edge_budget=128, max_depth=5)
        action, root = planner.search(state)
        selected.append(action.canonical_action_id())
        d = planner.last_root_record["node_local"]
        assert d["generation_calls"] == d["selector_calls"] == len(selector.calls)
        assert sum(d["traversal_depth_hist"].values()) == planner.edge_tokens
        assert sum(d["simulation_endpoint_depth_hist"].values()) == planner.sims_run
        stack = [(root, set())]
        while stack:
            node, used = stack.pop()
            assert len(node.edges) <= 8
            for edge in node.edges:
                identity = edge["action"].canonical_action_id
                assert identity not in used
                if edge["i"] in node.children:
                    child = node.children[edge["i"]]
                    expected = st.search_env.step(node.state, edge["planning_action"])
                    assert child.state.current_time == expected.current_time
                    assert child.state.charger_energy == expected.charger_energy
                    np.testing.assert_array_equal(child.state.sensor_energies, expected.sensor_energies)
                    stack.append((child, used | {identity}))
    assert selected[0] == selected[1]


def test_experiment_stall_guard_requires_a_full_low_progress_window():
    from scripts.run_node8_comparison import stalled_window
    assert not stalled_window([i*.5 for i in range(24)])
    assert stalled_window([i*.5 for i in range(25)])
    assert not stalled_window([i*100 for i in range(25)])
    # Early useful moves do not hide a subsequent persistent micro-service loop.
    assert stalled_window([0., 100., 200.] + [1000.+i*.5 for i in range(25)])


def test_live_guard_reads_simulator_clock_without_altering_selected_actions(monkeypatch):
    from scripts.run_node8_comparison import ComparisonStrategy, ExperimentIncomplete
    torch.set_num_threads(1)
    sim = W.build_world_simulator(W.generate_world(1704, "live-guard-contract", {"sensor_count":20}),
        ComparisonStrategy, {"policy":E.load_policy(),"critic":E.load_critic(),
                             "selector":ContextSelector(),"variant":"node8"},horizon=30000)
    st = sim.route_strategy
    def marker():
        raise RuntimeError("planner reached")
    monkeypatch.setattr(st,"_new_planner",marker)
    with pytest.raises(RuntimeError,match="planner reached"):
        st.select_next_sensor_to_charge(sim.charger,sim.sensors)
    st.traces = [{"sim_time":i*.5} for i in range(24)]
    st.decision_count=24
    sim.current_time=12.
    with pytest.raises(ExperimentIncomplete) as exc:
        st.select_next_sensor_to_charge(sim.charger,sim.sensors)
    assert exc.value.reason["kind"] == "stalled"
    assert len(st.traces)==24 and st.decision_count==24
