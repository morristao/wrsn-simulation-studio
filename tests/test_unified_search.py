"""Runtime contracts for shared-encoder S1 fixed-simulation search."""
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.unified_experiment import UnifiedS1FixedSimulationStrategy  # noqa: E402
from lpbts.unified_model import UnifiedPolicyValueNetwork  # noqa: E402


def test_unified_runtime_uses_one_cached_encoder_for_policy_and_value():
    torch.set_num_threads(1)
    model = UnifiedPolicyValueNetwork()
    model.initialize_policy_branch(E.load_policy())
    world = W.generate_world(1712, "unified-s1-runtime", {"sensor_count": 30})
    simulator = W.build_world_simulator(
        world,
        UnifiedS1FixedSimulationStrategy,
        {
            "unified_model": model,
            "unified_sha": "test-only",
            "simulation_budget": 48,
            "support_mode": "all_open",
        },
        horizon=30000.0,
    )
    simulator.route_strategy.select_next_sensor_to_charge(
        simulator.charger, simulator.sensors
    )
    trace = simulator.route_strategy.traces[0]
    search = trace["search"]
    assert trace["coverage_selector"]["root"]["coverage_fraction"] == 1.0
    assert trace["unified_model_sha256"] == "test-only"
    assert search["simulations"] == 48
    assert search["shared_encoder_cache"] is True
    assert search["unified_encoder_calls"] == search["critic_calls"]
    assert search["unified_encoder_calls"] > 0
    assert search["policy_calls"] <= search["unified_encoder_calls"]
    assert trace["unique_k"] == trace["M"]
