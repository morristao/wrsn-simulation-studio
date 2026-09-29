"""Module-level simulator constants.

Scenario builders (``lpbts/scenario.py``, ``lpbts/worlds.py``)
pass every physical parameter explicitly; the values below are the defaults
that the formula objects and the event loop read at runtime, and that
``lpbts.scenario.apply_overrides_to_config`` overwrites per episode.
"""
import numpy as np

import simulator_constants as _simulator_constants
from constant import RANDOM_SEED
from map.make_map import assign_positions_powerlaw_graph

# Import-time global seeding, kept from the original simulator. Every episode
# builder reseeds numpy/random with the scenario seed before it builds a world.
np.random.seed(RANDOM_SEED)

# ---------- horizon / field ----------
SIMULATION_TIME = 100_000          # default only; every scenario passes its own horizon
SPACE_LENGTH = 1000                # square field side (m)

# ---------- sensors ----------
SENSOR_NUM = 250
SENSOR_BASE_CONSUMPTION_RATE = 0.001   # J/s; scenarios override (0.00375 in the paper)
SENSOR_BATTERY_SIZE = 150              # J
SENSOR_SENSING_SIZE = 40
SENSOR_DATA_PACKET_SIZE = 1.0
SENSOR_SENSING_COST = 0.1
SENSOR_DATA_TRANSMISSION_COST = 1e-5 * 10
SENSOR_COMMUNICATION_RANGE = 80        # m, used to build the MST routing topology

# ---------- network workload ----------
ENABLE_SENSOR_SENSING = True
SENSOR_SENSING_INTERVAL = 1000.0
ENABLE_DATA_FORWARDING = True
DATA_FORWARDING_INTERVAL = 1000.0

# ---------- mobile charger ----------
UAV_MAX_ENERGY = 10000
UAV_VELOCITY = 5
UAV_CHARGING_RANGE = 30
UAV_CHARGING_POWER = 10
BASE_STATION_CHARGING_POWER = _simulator_constants.BASE_STATION_CHARGING_POWER
UAV_COMMUNICATION_RADIUS = 5
UAV_CHARGING_EFFICIENCY = 0.9
UAV_MOVEMENT_POWER = 0.25
UAV_CHARGING_LAMBDA = 36.0
UAV_CHARGING_BETA = 30.0
UAV_HEIGHT = 0

CHARGER_NUM = 1
# None = deterministic positions derived from CHARGER_NUM (one charger starts at the base).
CHARGER_INIT_POSITIONS = None
IDLE_INTERVAL = 1.0                # s, simulator idle tick when the charger has no target

# ---------- sensor layout ----------
MAKE_MAP_FUNCTION = assign_positions_powerlaw_graph

# ---------- logging (all off for experiments) ----------
VERBOSE_SIM_EVENTS = False
VERBOSE_SENSOR_DEATH = False
VERBOSE_SENSING_EVENTS = False
VERBOSE_DATA_FORWARDING = False
VERBOSE_CHARGE_PROGRESS = False
VERBOSE_BASE_RECHARGE = False
VERBOSE_ROUND_SUMMARY = False
HEARTBEAT_LOG_INTERVAL = None
CHARGE_LOG = False
CHARGE_LOG_INTERVAL = 20.0
PERF_LOG_PER_CHARGER_GLOBAL_HISTORY = False
PERF_LOG_PER_CHARGER_VISIT_HEATMAP = False
PARTIAL_RESULT_DUMP_ENABLED = False
PARTIAL_RESULT_DUMP_INTERVAL = 50.0

CHARGER_DENSITY_GRID_SIZE = 40
TARGET_NUM = 0
TARGET_COVERAGE_RADIUS = SENSOR_SENSING_SIZE
