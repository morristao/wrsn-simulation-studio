"""Sensor routing topology.

The communication graph links every pair of nodes (sensors and the base
station) closer than ``comm_range``; its minimum spanning tree is rooted at
the base station and a BFS assigns each sensor its parent (-1 = the base
station itself) and its level (hop count). Data forwarding follows this tree.
"""
import math
import random
from collections import deque

import networkx as nx

from constant import RANDOM_SEED

random.seed(RANDOM_SEED)


class Topology:
    """MST routing tree over the sensors, rooted at the base station."""

    def __init__(self, sensors, base_station_pos=(50, 50), comm_range=25):
        self.sensors = sensors
        self.base_station_pos = base_station_pos
        self.comm_range = comm_range
        self.base_id = "B"   # node id of the base station in the graph
        self.mst = None      # minimum spanning tree (nx.Graph)

    def build_mst_tree_topology(self):
        """Build the communication graph, take its MST and set parent/level by
        BFS from the base station."""
        # 1. communication graph
        G = nx.Graph()

        for s in self.sensors:
            G.add_node(s.get_id(), pos=s.get_position())

        G.add_node(self.base_id, pos=self.base_station_pos)

        # 2. edges between nodes closer than comm_range
        def dist(p1, p2):
            return math.dist(p1, p2)

        n = len(self.sensors)
        # (a) sensor-sensor
        for i in range(n):
            for j in range(i+1, n):
                d = dist(self.sensors[i].get_position(), self.sensors[j].get_position())
                if d < self.comm_range:
                    G.add_edge(self.sensors[i].get_id(), self.sensors[j].get_id(), weight=d)

        # (b) sensor-base (weight 0: every sensor in range of the base connects to it directly)
        for s in self.sensors:
            d_bs = dist(s.get_position(), self.base_station_pos)
            if d_bs < self.comm_range:
                G.add_edge(s.get_id(), self.base_id, weight=0)

        # 3. minimum spanning tree
        self.mst = nx.minimum_spanning_tree(G, weight='weight', algorithm='kruskal')

        # 4. BFS from the base station: parent (-1 = base) and level (hops)
        visited = set()
        queue = deque()

        queue.append((self.base_id, 0))
        visited.add(self.base_id)

        while queue:
            curr_node, curr_level = queue.popleft()

            for neighbor in self.mst[curr_node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    if neighbor != self.base_id:
                        if curr_node == self.base_id:
                            parent_id = -1
                            level = 1
                        else:
                            parent_id = curr_node
                            level = curr_level + 1

                        for s in self.sensors:
                            if s.get_id() == neighbor:
                                s.set_parent(parent_id)
                                s.set_level(level)
                                break

                    queue.append((neighbor, curr_level+1))

    def get_max_level(self):
        """Largest hop count of any sensor."""
        max_lvl = 0
        for s in self.sensors:
            lvl = s.get_level()
            if lvl and lvl > max_lvl:
                max_lvl = lvl
        return max_lvl
