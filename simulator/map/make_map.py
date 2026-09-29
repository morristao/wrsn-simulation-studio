"""Sensor layout for the seed-generated training scenario.

``assign_positions_powerlaw_graph`` draws a power-law cluster graph
(networkx, m=2, p=0.5), lays it out with a seeded spring layout and maps the
layout onto the [0, field_size]^2 field, giving a heterogeneous deployment
with dense clusters. The caller restores the sensors' energies and rates
afterwards (see ``lpbts/scenario.py``), so only the positions are used.
"""
from typing import List

import networkx as nx
import numpy as np

from sensors import CorrectPositionSensor as Sensor


def _assign_positions_from_graph(sensors: List[Sensor], G: nx.Graph, field_size: float = 50.0,
                                 seed: int = 42) -> None:
    """Spring layout of ``G`` mapped onto [0, field_size]^2."""
    half = float(field_size) / 2.0
    pos = nx.spring_layout(G, seed=seed, scale=half)
    for node, sensor in zip(G.nodes(), sensors):
        x, y = pos[node]
        # spring_layout can exceed its bound by a few ulps; clamp that residue
        sensor.set_position((
            float(np.clip(x + half, 0.0, float(field_size))),
            float(np.clip(y + half, 0.0, float(field_size))),
        ))
    return pos


def assign_battery(sensors: List[Sensor], field_size: float = 100) -> None:
    """Radial energy/rate profile (lower energy near the centre)."""
    min_percent = 0.5
    for sensor in sensors:
        x, y = sensor.get_position()
        distance_to_center = np.sqrt((x - field_size / 2) ** 2 + (y - field_size / 2) ** 2)
        max_distance = field_size / 2 * np.sqrt(2)
        normalized_distance = distance_to_center / max_distance
        energy_ratio = min_percent + (1 - min_percent) * normalized_distance
        sensor.set_energy(sensor.get_max_energy() * energy_ratio - 0.01)
        sensor.set_base_consumption_rate(sensor.get_base_consumption_rate() * (1 - energy_ratio + 0.8))


def assign_positions_powerlaw_graph(sensors: List[Sensor], m: int = 2, p: float = 0.5,
                                    field_size: float = 50.0, seed=42, *,
                                    apply_battery_profile: bool = True):
    graph = nx.powerlaw_cluster_graph(len(sensors), int(m), float(p), seed=int(seed))
    _assign_positions_from_graph(sensors, graph, field_size, seed=seed)
    if apply_battery_profile:
        assign_battery(sensors, field_size=field_size)
    return {"family": "powerlaw", "seed": int(seed), "sensor_count": len(sensors),
            "parameters": {"p": float(p), "m": int(m), "layout": "networkx.spring_layout",
                           "layout_scale": float(field_size) / 2.0,
                           "translation": [float(field_size) / 2.0] * 2},
            "edges": [[int(a), int(b)] for a, b in sorted(graph.edges())]}
