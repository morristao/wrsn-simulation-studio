"""Contracts for root-frozen geometry, state-local recipients and label safety."""
import os
import sys
import json
from dataclasses import replace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch
from lpbts import episodes as E, worlds as W
from lpbts.root_pool import (RootPoolPlanner, RootPoolStrategy, CandidateSelector,
                            FEATURE_NAMES, selector_features)
from lpbts.search import Node
from lpbts.strategy import LPBTSStrategy
from scripts.train_candidate_selector import labelled_loss


class Selector:
    name = "test_only_distance"
    def __init__(self):
        self.calls = 0
    def scores(self, state, candidates):
        self.calls += 1
        return np.asarray([-c.travel_distance for c in candidates])


def build():
    torch.set_num_threads(1)
    world = W.generate_world(1700, "root-pool-contract", {"sensor_count": 30})
    sim = W.build_world_simulator(world, LPBTSStrategy,
        {"policy": E.load_policy(), "critic": E.load_critic()}, horizon=30000)
    st = sim.route_strategy
    state = st.state_adapter.extract_state(sim.charger, sim.sensors)
    return sim, st, state


def test_one_generation_per_search_shared_pool_and_unchanged_transitions():
    _, st, state = build()
    original = st.generator.generate
    generated = []
    def counted(s):
        generated.append(s)
        return original(s)
    st.generator.generate = counted
    selector = Selector()
    planner = RootPoolPlanner(st.search_env, st.generator, st.policy, st.critic,
        selector=selector, pool_size=4, edge_budget=128, max_depth=4)
    action, root = planner.search(state)
    assert action is not None
    assert len(generated) == selector.calls == 1
    pool_ids = {c.canonical_action_id for c in planner.pool}
    stack = [(root, set())]
    for_child = []
    while stack:
        node, used = stack.pop()
        assert len(node.edges) <= 4 - len(used)
        assert abs(sum(e["P_eff"] for e in node.edges) - 1) < 1e-6 if node.edges else True
        for edge in node.edges:
            identity = edge["action"].canonical_action_id
            assert identity in pool_ids and identity not in used
            if edge["i"] in node.children:
                child = node.children[edge["i"]]
                expected = st.search_env.step(node.state, edge["planning_action"])
                assert child.state.current_time == expected.current_time
                assert child.state.charger_energy == expected.charger_energy
                np.testing.assert_array_equal(child.state.sensor_energies, expected.sensor_energies)
                np.testing.assert_array_equal(child.state.sensor_alive, expected.sensor_alive)
                stack.append((child, used | {identity}))
                for_child.append(child)
    assert any(n.depth >= 3 for n in for_child)
    diagnostic = planner.last_root_record["root_pool"]
    assert sum(diagnostic["traversal_depth_hist"].values()) == planner.edge_tokens
    assert sum(diagnostic["simulation_endpoint_depth_hist"].values()) == planner.sims_run
    # Reusing the planner for a new real decision must generate/select again.
    next_state = st.search_env.step(state, action)
    planner.search(next_state)
    assert len(generated) == selector.calls == 2
    assert generated[-1] is next_state


def test_stale_recipients_refresh_and_empty_points_drop_without_new_candidates():
    _, st, state = build()
    planner = RootPoolPlanner(st.search_env, st.generator, st.policy, st.critic,
        selector=Selector(), pool_size=4, node_prior="uniform", no_repeat=False)
    root = Node(state, 0)
    planner._expand(root)
    alive = np.asarray(state.sensor_alive).copy()
    c = planner.pool[0]
    dead = state.sensor_ids.index(c.member_sensor_ids[0])
    alive[dead] = False
    child_state = replace(state, sensor_alive=alive)
    node = Node(child_state, 1, parent=root, action=c)
    planner._expand(node)
    for edge in node.edges:
        assert state.sensor_ids[dead] not in edge["planning_action"].member_sensor_ids
        st.search_env.step(child_state, edge["planning_action"])
    empty = Node(replace(state, sensor_alive=np.zeros_like(alive)), 1, parent=root, action=c)
    planner._expand(empty)
    assert not empty.edges
    assert not empty.terminal  # restricted pool exhaustion is not a physical terminal flag


def test_pool_exhaustion_keeps_critic_value_and_allows_repeat_option():
    _, st, state = build()
    for repeat in (False, True):
        planner = RootPoolPlanner(st.search_env, st.generator, st.policy, st.critic,
            selector=Selector(), pool_size=1, no_repeat=not repeat, node_prior="uniform")
        root = Node(state, 0)
        planner._expand(root)
        candidate = planner.pool[0]
        node = Node(state, 1, parent=root, action=candidate)
        node.V = .37
        planner._expand(node)
        assert bool(node.edges) == repeat
        assert node.V == .37 and not node.terminal


def test_selector_set_equivariance_features_and_unknown_label_mask():
    _, st, state = build()
    cands = st.generator.generate(state)[:12]
    x = selector_features(state, cands)
    assert x.shape == (12, len(FEATURE_NAMES)) and np.isfinite(x).all()
    np.testing.assert_array_equal(selector_features(state, list(reversed(cands))), x[::-1])
    torch.manual_seed(1710)
    model = CandidateSelector()
    t = torch.from_numpy(x)
    torch.testing.assert_close(model(t.flip(0)).flip(0), model(t), rtol=1e-5, atol=1e-6)
    z = torch.tensor([0., 0., 0.], requires_grad=True)
    loss = labelled_loss(z, torch.tensor([1., 0., float("nan")]), torch.tensor([True, True, False]))
    loss.backward()
    assert z.grad[0] < 0 and z.grad[1] > 0 and z.grad[2] == 0


def test_live_strategy_rebuilds_and_requires_explicit_selector():
    torch.set_num_threads(1)
    world = W.generate_world(1701, "root-pool-live", {"sensor_count": 30})
    kwargs = {"policy": E.load_policy(), "critic": E.load_critic(), "selector": Selector(),
              "pool_size": 4, "edge_budget": 16, "max_depth": 3}
    sim = W.build_world_simulator(world, RootPoolStrategy, kwargs, horizon=30000)
    st = sim.route_strategy
    for _ in range(2):
        st.select_next_sensor_to_charge(sim.charger, sim.sensors)
    assert st.selector.calls == 2 and st.decision_count == 2
    assert len(st.traces) == 2 and all(t["root_pool"]["sampling"] == "none" for t in st.traces)
    kwargs.pop("selector")
    with pytest.raises(ValueError, match="explicit selector"):
        W.build_world_simulator(world, RootPoolStrategy, kwargs, horizon=30000)


def test_training_contract_checkpoint_roundtrip_and_episode_split(tmp_path, monkeypatch):
    from scripts.train_candidate_selector import main, load_records
    from lpbts.root_pool import FEATURE_SCHEMA, LearnedSelector
    _, st, state = build()
    candidates = st.generator.generate(state)[:6]
    features = selector_features(state, candidates).tolist()
    rows = [{"feature_schema": FEATURE_SCHEMA, "episode_id": f"synthetic-plumbing-{i}",
        "split": split, "features": features, "candidate_ids": [c.canonical_action_id for c in candidates],
        "targets": [1, 0, 0, 0, 0, 0], "observed": [True] * 6,
        "teacher_provenance": {"source_commit": "synthetic-test-only", "config": {"synthetic": True},
                               "label_definition": "synthetic plumbing; no scientific training"}}
        for i, split in enumerate(("train", "validation"))]
    data = tmp_path / "labels.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "trained"
    monkeypatch.setattr(sys, "argv", ["train_candidate_selector.py", "--data", str(data),
                                     "--out", str(out), "--epochs", "2"])
    main()
    selector = LearnedSelector(out / "selector.pt")
    assert np.isfinite(selector.scores(state, candidates)).all()
    rows[1]["episode_id"] = rows[0]["episode_id"]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="leakage"):
        load_records(data)
