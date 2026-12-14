"""Architecture and distillation contracts for the unified policy-value model."""
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts import episodes as E, model as M, worlds as W  # noqa: E402
from lpbts.coverage_selectors import select_candidates  # noqa: E402
from lpbts.unified_model import (  # noqa: E402
    UnifiedPolicyValueNetwork,
    teacher_distillation_losses,
)
from mcts.az_state_adapter import StateAdapter  # noqa: E402
from nn.region_charging_candidates import RegionCandidateGenerator  # noqa: E402
from scripts.distill_unified_policy_value import split_by_seed  # noqa: E402


def _state_and_candidates():
    world = W.generate_world(1720, "unified-model-test", {"sensor_count": 30})
    simulator = W.build_world_simulator(
        world,
        __import__("lpbts.strategy", fromlist=["LPBTSStrategy"]).LPBTSStrategy,
        {"policy": E.load_policy(), "critic": E.load_critic()},
        horizon=30000.0,
    )
    state = StateAdapter(simulator).extract_state(simulator.charger, simulator.sensors)
    generator = RegionCandidateGenerator(
        charging_range=30.0, hard_cap=10 ** 9, full_candidate_mode=True
    )
    candidates, _ = select_candidates(state, generator.generate(state), "S1")
    xy = np.asarray([candidate.position for candidate in candidates], dtype=np.float64)
    return state, xy


def test_policy_branch_warm_start_exactly_matches_old_policy():
    torch.set_num_threads(1)
    state, xy = _state_and_candidates()
    teacher = E.load_policy()
    student = UnifiedPolicyValueNetwork()
    student.initialize_policy_branch(teacher)
    state_features = M.build_features(state, None)
    candidate_features = M.build_candidate_features(state, xy)
    with torch.no_grad():
        expected = teacher.logits(M.build_features(state, xy))
        cache = student.encode(state_features)
        actual = student.policy_logits_from_cache(cache, candidate_features)
        value = student.value_from_cache(cache)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    assert 0.0 <= float(value) <= 1.0
    assert "sensor" not in candidate_features and "edge_index" not in candidate_features


def test_joint_distillation_gradients_reach_shared_trunk_and_both_heads():
    torch.set_num_threads(1)
    state, xy = _state_and_candidates()
    policy, critic = E.load_policy(), E.load_critic()
    student = UnifiedPolicyValueNetwork()
    state_features = M.build_features(state, None)
    candidate_features = M.build_candidate_features(state, xy)
    with torch.no_grad():
        teacher_policy = policy.logits(M.build_features(state, xy))
        teacher_value = critic(state_features)
    output = student(state_features, candidate_features)
    losses = teacher_distillation_losses(
        output["policy_logits"], output["value"], teacher_policy, teacher_value
    )
    (losses["policy_kl"] + losses["value_mse"]).backward()
    assert student.encoder.sensor.weight.grad is not None
    assert float(student.encoder.sensor.weight.grad.abs().sum()) > 0
    assert float(student.policy_head[-1].weight.grad.abs().sum()) > 0
    assert float(student.value_head[-1].weight.grad.abs().sum()) > 0


def test_shared_model_has_fewer_parameters_than_two_independent_models():
    unified = UnifiedPolicyValueNetwork()
    old_total = sum(parameter.numel() for parameter in E.load_policy().parameters())
    old_total += sum(parameter.numel() for parameter in E.load_critic().parameters())
    assert sum(parameter.numel() for parameter in unified.parameters()) < old_total


def test_distillation_temperature_must_be_positive():
    values = torch.tensor([0.0, 1.0])
    try:
        teacher_distillation_losses(values, values[0], values, values[0], temperature=0)
    except ValueError as error:
        assert "temperature" in str(error)
    else:
        raise AssertionError("non-positive temperature must fail")


def test_three_seed_distillation_split_keeps_every_partition_nonempty():
    items = [
        {"episode": {"seed": seed}, "trace": {}}
        for seed in (1, 2, 3)
    ]
    split = split_by_seed(items)
    assert {key: len(value) for key, value in split.items()} == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
