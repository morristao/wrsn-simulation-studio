"""Contracts for corrected unified self-play supervision and exploration."""
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.return_targets import future_alive_auc_return  # noqa: E402
from lpbts.unified_experiment import UnifiedS1FixedSimulationStrategy  # noqa: E402
from lpbts.unified_model import UnifiedPolicyValueNetwork  # noqa: E402


def test_future_alive_auc_return_is_time_sensitive_reward_to_go():
    # Alive fraction falls linearly from one to zero over the two-second horizon.
    times = [0.0, 1.0, 2.0]
    alive = [10, 5, 0]
    assert future_alive_auc_return(
        times, alive, sensor_count=10, horizon=2.0, start_time=0.0
    ) == 0.5
    assert future_alive_auc_return(
        times, alive, sensor_count=10, horizon=2.0, start_time=1.0
    ) == 0.125
    assert future_alive_auc_return(
        times, alive, sensor_count=10, horizon=2.0, start_time=2.0
    ) == 0.0


def test_unified_selfplay_records_root_noise_action_sampling_and_value_targets():
    torch.set_num_threads(1)
    model = UnifiedPolicyValueNetwork()
    model.initialize_policy_branch(E.load_policy())
    world = W.generate_world(1720, "unified-selfplay-contract", {"sensor_count": 30})
    simulator = W.build_world_simulator(
        world,
        UnifiedS1FixedSimulationStrategy,
        {
            "unified_model": model,
            "simulation_budget": 32,
            "support_mode": "all_open",
            "root_dirichlet_epsilon": 0.25,
            "root_dirichlet_total_concentration": 10.0,
            "selfplay_temperature": 1.0,
            "selfplay_temperature_decisions": 3,
        },
        horizon=100.0,
    )
    simulator.run()
    traces = simulator.route_strategy.get_selection_trace()
    assert traces
    for trace in traces[:3]:
        noise = trace["search"]["root_noise"]
        assert noise["enabled"] is True
        assert noise["per_action_alpha"] > 0.0
        assert trace["search"]["selfplay_action_temperature"] == 1.0
        distribution = np.asarray(trace["search"]["selfplay_action_distribution"])
        assert np.isclose(distribution.sum(), 1.0)
    source = simulator.data_logger.total
    from lpbts.return_targets import attach_future_alive_auc_targets
    attach_future_alive_auc_targets(
        traces, times=source.cost_time_history, alive_counts=source.live_sensor_num_history,
        sensor_count=len(simulator.sensors), horizon=100.0,
        terminal_survival=simulator.data_logger.get_summary(simulator)["sensor_survival_rate"],
    )
    values = [trace["training_targets"]["value"] for trace in traces]
    assert all(0.0 <= value <= 1.0 for value in values)
    assert values[0] >= values[-1]
