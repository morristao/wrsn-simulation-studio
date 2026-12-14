"""Contracts for S1 sampled-32/all-open fixed-simulation PUCT."""
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.s1_simulation_experiment import S1FixedSimulationStrategy  # noqa: E402
from lpbts.simulation_search import FixedSimulationPUCTPlanner  # noqa: E402


def test_selfplay_sampling_stays_finite_at_low_temperature():
    planner = object.__new__(FixedSimulationPUCTPlanner)
    planner.np_rng = np.random.RandomState(603)
    root = SimpleNamespace(edges=[{'N': n, 'planning_action': i}
                                  for i, n in enumerate([2048, 1024, 0])])
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        action, index, probabilities = planner.select_root_action(root, temperature=0.01)
    assert action == index == 0
    assert np.isfinite(probabilities).all()
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities[1] / probabilities[0] == pytest.approx(0.5 ** 100, abs=0)
    assert probabilities[2] == 0
    for edge in root.edges:
        edge['N'] = 0
    _, _, probabilities = planner.select_root_action(root, temperature=1.0)
    assert probabilities == pytest.approx([1 / 3] * 3)


@pytest.mark.parametrize('temperature', [float('nan'), float('inf'), -1.0])
def test_selfplay_rejects_invalid_temperature(temperature):
    planner = object.__new__(FixedSimulationPUCTPlanner)
    with pytest.raises(ValueError, match='finite and non-negative'):
        planner.select_root_action(SimpleNamespace(edges=[]), temperature=temperature)


def test_both_support_modes_complete_the_exact_same_simulation_budget():
    torch.set_num_threads(1)
    policy = E.load_policy()
    critic = E.load_critic()
    traces = {}
    for support_mode in ("sampled32", "all_open"):
        world = W.generate_world(
            1710,
            f"s1-fixed-simulation-{support_mode}",
            {"sensor_count": 30},
        )
        simulator = W.build_world_simulator(
            world,
            S1FixedSimulationStrategy,
            {
                "policy": policy,
                "critic": critic,
                "simulation_budget": 48,
                "support_mode": support_mode,
            },
            horizon=100.0,
        )
        simulator.route_strategy.select_next_sensor_to_charge(
            simulator.charger, simulator.sensors
        )
        trace = simulator.route_strategy.traces[0]
        traces[support_mode] = trace
        assert trace["coverage_selector"]["method"] == "S1"
        assert trace["coverage_selector"]["root"]["coverage_fraction"] == 1.0
        assert trace["search"]["budget_mode"] == "completed_simulations"
        assert trace["search"]["simulation_budget"] == 48
        assert trace["search"]["simulations"] == 48
        assert trace["search"]["edge_tokens"] >= 48
        assert trace["search"]["step_calls"] <= 48
    assert traces["sampled32"]["unique_k"] <= 32
    assert traces["all_open"]["unique_k"] == traces["all_open"]["M"]
    assert traces["all_open"]["M"] == traces["all_open"]["coverage_selector"]["root"]["retained_candidates"]


def test_deeper_paths_cost_edges_but_not_additional_simulations():
    torch.set_num_threads(1)
    world = W.generate_world(1711, "s1-fixed-simulation-depth", {"sensor_count": 30})
    simulator = W.build_world_simulator(
        world,
        S1FixedSimulationStrategy,
        {
            "policy": E.load_policy(),
            "critic": E.load_critic(),
            "simulation_budget": 96,
            "support_mode": "sampled32",
        },
        horizon=30000.0,
    )
    simulator.route_strategy.select_next_sensor_to_charge(simulator.charger, simulator.sensors)
    search = simulator.route_strategy.traces[0]["search"]
    assert search["simulations"] == 96
    assert search["max_depth"] >= 2
    assert search["edge_tokens"] > search["simulations"]
