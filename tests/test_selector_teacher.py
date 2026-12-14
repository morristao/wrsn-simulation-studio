"""Offline teacher supervision semantics; no optimal-action guarantees."""
import os
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from lpbts import episodes as E, worlds as W
from lpbts.strategy import LPBTSStrategy
from lpbts.selector_teacher import BeamTeacher, Route, action_at, elite_targets


def test_empirical_membership_is_not_next_action_classification():
    routes = [Route(None, (0, 1, 2), .8), Route(None, (0, 3, 2), .79)]
    np.testing.assert_array_equal(elite_targets(routes, 5), [1, .5, 1, .5, 0])


def test_teacher_evaluates_every_root_and_routes_keep_root_geometry():
    torch.set_num_threads(1)
    world = W.generate_world(1799, "teacher-contract", {"sensor_count": 20})
    sim = W.build_world_simulator(world, LPBTSStrategy,
        {"policy": E.load_policy(), "critic": E.load_critic()}, horizon=30000)
    st = sim.route_strategy
    state = st.state_adapter.extract_state(sim.charger, sim.sensors)
    candidates = st.generator.generate(state)
    teacher = BeamTeacher(st.search_env, st.critic,
        {"depth": 3, "beam_width": 3, "elite_routes": 3, "expansion_width": 6})
    result = teacher.search(state, candidates)
    assert result["root_actions_evaluated"] == len(candidates)
    assert result["observed"].all()
    assert result["transitions"] >= len(candidates)
    for route in result["routes"]:
        assert len(route["indices"]) <= 3
        assert len(set(route["indices"])) == len(route["indices"])
        nxt = state
        for index in route["indices"]:
            action = action_at(nxt, candidates[index])
            assert action is not None
            nxt = st.search_env.step(nxt, action)
        assert nxt.current_time == route["end_time"]
        assert np.count_nonzero(nxt.sensor_alive) == route["alive"]
    expected = elite_targets([Route(None, tuple(r["indices"]), r["value"])
                              for r in result["routes"]], len(candidates))
    np.testing.assert_array_equal(result["targets"], expected)
