"""Episode runners for opt-in unified policy-value research.

This module deliberately does not alter the released LP-BTS runners.  It
provides the same serialisable episode schema while selecting actions with the
S1 full-coverage, fixed-completed-simulation unified strategy.
"""
from __future__ import annotations

import time

import numpy as np

from alive_auc import alive_auc_from_logger

from . import episodes as E
from . import scenario as S
from . import worlds as W
from .return_targets import attach_future_alive_auc_targets
from .unified_experiment import UnifiedS1FixedSimulationStrategy


def run_training_episode(seed, model, *, model_sha="", config=None,
                         sim_time=S.HORIZON):
    kwargs = {
        "unified_model": model,
        "unified_sha": model_sha,
        "support_mode": "all_open",
        **(config or {}),
    }
    resolved = S.resolved_exp_for(S.SCALE, S.RATE, seed, sim_time)
    simulator = S.build_simulator(
        resolved, UnifiedS1FixedSimulationStrategy, kwargs
    )
    started = time.perf_counter()
    simulator.run()
    elapsed = time.perf_counter() - started
    summary = simulator.data_logger.get_summary(simulator)
    strategy = simulator.route_strategy
    traces = strategy.get_selection_trace()
    source = getattr(simulator.data_logger, "total", simulator.data_logger)
    terminal_survival = float(summary["sensor_survival_rate"])
    attach_future_alive_auc_targets(
        traces,
        times=source.cost_time_history,
        alive_counts=source.live_sensor_num_history,
        sensor_count=len(simulator.sensors),
        horizon=float(sim_time),
        terminal_survival=terminal_survival,
    )
    return {
        "schema": "lpbts_unified_selfplay_episode_v1",
        "scenario": "training",
        "seed": int(seed),
        "rate": S.RATE,
        "horizon": float(sim_time),
        "config": dict(strategy.cfg),
        "unified_model_sha256": model_sha,
        "summary": E.summary_row(summary),
        "terminal_survival": terminal_survival,
        "decisions": len(strategy.traces),
        "fallback": strategy.fallback_count,
        "secs": round(elapsed, 3),
        "charging_range": float(resolved["UAV_CHARGING_RANGE"]),
        **E._static_arrays(simulator),
        "traces": traces,
    }


def run_world_episode(world, model, *, model_sha="", config=None,
                      horizon=W.HORIZON, keep_traces=False):
    kwargs = {
        "unified_model": model,
        "unified_sha": model_sha,
        "support_mode": "all_open",
        **(config or {}),
    }
    simulator = W.build_world_simulator(
        world, UnifiedS1FixedSimulationStrategy, kwargs, horizon=horizon
    )
    physics_sha = W.physical_fingerprint(simulator, world, horizon=horizon)
    started = time.perf_counter()
    simulator.run()
    elapsed = time.perf_counter() - started
    summary = simulator.data_logger.get_summary(simulator)
    strategy = simulator.route_strategy
    auc = alive_auc_from_logger(
        simulator.data_logger, sensor_count=len(simulator.sensors), horizon=horizon
    )
    searches = [trace["search"] for trace in strategy.traces]
    row = {
        "schema": "lpbts_unified_world_result_v1",
        "scenario": "world",
        "scenario_id": world["scenario_id"],
        "scenario_sha256": world["scenario_sha256"],
        "physics_sha256": physics_sha,
        "generation_seed": int(world["generator_provenance"]["generation_seed"]),
        "horizon": float(horizon),
        "config": dict(strategy.cfg),
        "unified_model_sha256": model_sha,
        "survival": float(summary["sensor_survival_rate"]),
        "alive_auc": float(auc["alive_auc"]),
        "movement": float(summary["movement"]),
        "summary": E.summary_row(summary),
        "decisions": len(strategy.traces),
        "fallback": strategy.fallback_count,
        "secs": round(elapsed, 3),
        "search": {
            "mean_depth": float(np.mean([
                search["effective_depth_mean"] for search in searches
            ])) if searches else 0.0,
            "mean_root_actions_touched": float(np.mean([
                trace["unique_k"] for trace in strategy.traces
            ])) if searches else 0.0,
            "mean_decision_secs": float(np.mean([
                trace["decision_secs"] for trace in strategy.traces
            ])) if searches else 0.0,
            "mean_encoder_calls": float(np.mean([
                search["unified_encoder_calls"] for search in searches
            ])) if searches else 0.0,
            "mean_policy_calls": float(np.mean([
                search["policy_calls"] for search in searches
            ])) if searches else 0.0,
        },
    }
    if keep_traces:
        row["traces"] = strategy.get_selection_trace()
    return row


__all__ = ["run_training_episode", "run_world_episode"]
