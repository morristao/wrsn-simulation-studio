"""Checkpoint loading and episode runners for LP-BTS."""
from __future__ import annotations

import hashlib
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from alive_auc import alive_auc_from_logger

from . import model as M
from . import scenario as S
from . import worlds as W
from .strategy import DEFAULT_CONFIG, LPBTSStrategy

REPO = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = REPO / "checkpoints" / "lpbts_policy.pt"
DEFAULT_CRITIC = REPO / "checkpoints" / "lpbts_critic.pt"

METRICS = ("sensor_survival_rate", "live_sensor_num", "movement", "charging_time",
           "sensor_received_energy_total", "base_recharge_count", "base_recharge_time")


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_policy(path=DEFAULT_POLICY) -> M.ProposalPolicy:
    policy = M.ProposalPolicy(zero_init=False)
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return policy.eval()


def load_critic(path=DEFAULT_CRITIC) -> M.ValueCritic:
    critic = M.ValueCritic()
    critic.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return critic.eval()


def summary_row(s):
    return {k: (float(s[k]) if s.get(k) is not None else None) for k in METRICS}


def _static_arrays(sim):
    return {
        "sensor_positions": np.asarray([s.get_position() for s in sim.sensors], dtype=np.float32).tolist(),
        "sensor_max_energies": np.asarray([s.get_max_energy() for s in sim.sensors], dtype=np.float32).tolist(),
        "sensor_consumption_rates": np.asarray([s.get_base_consumption_rate() for s in sim.sensors],
                                               dtype=np.float32).tolist(),
    }


def run_training_episode(seed: int, policy, critic, *, config=None, sim_time: float = S.HORIZON,
                         record_full_root: bool = False, policy_sha: str = "", critic_sha: str = "") -> dict:
    """LP-BTS on the seed-generated training scenario (250 sensors, T=20,000 s).

    The returned row carries the per-decision search traces (root visit
    distribution over the sampled arms, state snapshot) that the
    teacher-free policy update and the critic trainer consume.
    """
    kwargs = {"policy": policy, "critic": critic, "record_full_root": record_full_root,
              "policy_sha": policy_sha, "critic_sha": critic_sha, **(config or {})}
    r = S.resolved_exp_for(S.SCALE, S.RATE, seed, sim_time)
    sim = S.build_simulator(r, LPBTSStrategy, kwargs)
    t0 = time.perf_counter()
    sim.run()
    secs = time.perf_counter() - t0
    summary = sim.data_logger.get_summary(sim)
    st = sim.route_strategy
    return {"scenario": "training", "seed": int(seed), "rate": S.RATE, "horizon": float(sim_time),
            "config": dict(st.cfg), "policy_sha": policy_sha, "critic_sha": critic_sha,
            "summary": summary_row(summary),
            "terminal_survival": float(summary["sensor_survival_rate"]),
            "decisions": len(st.traces), "fallback": st.fallback_count, "secs": round(secs, 1),
            "charging_range": float(r["UAV_CHARGING_RANGE"]),
            **_static_arrays(sim), "traces": st.get_selection_trace()}


def run_world_episode(world: dict, policy, critic, *, config=None, horizon: float = W.HORIZON,
                      policy_sha: str = "", critic_sha: str = "", keep_traces: bool = False) -> dict:
    """LP-BTS on one sealed evaluation world (the paper's evaluation protocol)."""
    seed = int(world["generator_provenance"]["generation_seed"])
    random.seed(seed); np.random.seed(seed)
    radius = float(world["chargers"][0]["charging_range"])
    kwargs = {"policy": policy, "critic": critic, "record_full_root": False,
              "policy_sha": policy_sha, "critic_sha": critic_sha,
              "charging_range": radius, **(config or {})}
    sim = W.build_world_simulator(world, LPBTSStrategy, kwargs, horizon=horizon)
    physics_sha = W.physical_fingerprint(sim, world, horizon=horizon)
    t0 = time.perf_counter()
    sim.run()
    secs = time.perf_counter() - t0
    summary = sim.data_logger.get_summary(sim)
    st = sim.route_strategy
    auc = alive_auc_from_logger(sim.data_logger, sensor_count=len(sim.sensors), horizon=horizon)
    tokens = [t["search"]["edge_tokens"] for t in st.traces]
    row = {"scenario": "world", "scenario_id": world["scenario_id"],
           "scenario_sha256": world["scenario_sha256"], "physics_sha256": physics_sha,
           "generation_seed": seed, "horizon": float(horizon), "config": dict(st.cfg),
           "policy_sha": policy_sha, "critic_sha": critic_sha,
           "survival": float(summary["sensor_survival_rate"]),
           "alive_auc": float(auc["alive_auc"]),
           "movement": float(summary["movement"]),
           "summary": summary_row(summary),
           "decisions": len(st.traces), "fallback": st.fallback_count,
           "edge_tokens_per_decision": float(np.mean(tokens)) if tokens else 0.0,
           "secs": round(secs, 1)}
    if keep_traces:
        row["traces"] = st.get_selection_trace()
    return row


def pin_threads(n: int = 1) -> None:
    """Deterministic, single-threaded numerics (set before heavy work)."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(n))
    torch.set_num_threads(n)


__all__ = ["DEFAULT_CONFIG", "DEFAULT_POLICY", "DEFAULT_CRITIC", "load_policy", "load_critic",
           "run_training_episode", "run_world_episode", "sha256_of", "pin_threads"]
