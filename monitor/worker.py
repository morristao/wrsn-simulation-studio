"""Simulation process: copy state only at settled event boundaries."""
import json
import queue
import signal
import time
from datetime import datetime, timezone


def put_latest(outbox, message):
    """Bounded IPC: discard obsolete display snapshots, never scientific logs."""
    while True:
        try:
            outbox.put_nowait(message)
            return
        except queue.Full:
            # multiprocessing.Queue feeder may not have made the item readable yet.
            try:
                outbox.get(timeout=0.05)
            except queue.Empty:
                pass


def snapshot(sim, *, run_id, seq, status, metadata):
    sensors = [{"id": int(s.get_id()), "position": list(map(float, s.get_position())),
                "energy_j": float(s.get_energy()), "max_energy_j": float(s.get_max_energy()),
                "alive": bool(s.is_alive())} for s in sim.sensors]
    chargers = [{"id": int(c.charger_id), "position": list(map(float, c.get_position())),
                 "energy_j": float(c.energy), "max_energy_j": float(c.max_energy),
                 "radius_m": float(c.get_charging_range())} for c in sim.chargers]
    message = {"schema_version": 1, "type": "simulation_snapshot", "run_id": run_id,
               "seq": seq, "status": status, "sim_time": float(sim.current_time),
               "horizon": float(sim.end_time), "sent_at": datetime.now(timezone.utc).isoformat(),
               "alive_count": sum(s["alive"] for s in sensors),
               "sensors": sensors, "chargers": chargers, "metadata": metadata}
    # Validate at the producer; NaN/Infinity are not valid wire JSON.
    json.dumps(message, allow_nan=False)
    return message


def run_worker(outbox, options):
    # Import torch/simulator only in the child; the web event loop stays light.
    # Terminal Ctrl+C belongs to the parent, which owns orderly child cleanup.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    seq = 0
    last = 0.0
    sim = None
    metadata = {"seed": options["seed"], "edge_budget": options["edge_budget"],
                "interval": options["interval"]}
    if options.get('config_id'):
        metadata.update({key: options[key] for key in ('config_id', 'config_version', 'config_name')})
    try:
        from lpbts import episodes as E, worlds as W
        from lpbts.strategy import LPBTSStrategy
        E.pin_threads()
        world = W.generate_world(options["seed"], "monitor-world-" + str(options["seed"]))
        metadata.update({"scenario_sha256": world["scenario_sha256"],
                         "policy_sha256": E.sha256_of(E.DEFAULT_POLICY),
                         "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC),
                         "field_dimensions": world["field"]["dimensions"]})
        sim = W.build_world_simulator(world, LPBTSStrategy,
                                     {"policy": E.load_policy(), "critic": E.load_critic(),
                                      "edge_budget": options["edge_budget"]},
                                     horizon=options["horizon"])
        metadata["physics_sha256"] = W.physical_fingerprint(sim, world, horizon=options["horizon"])

        def observe(current, phase):
            nonlocal seq, last
            now = time.monotonic()
            if phase == "update" and now - last < options["interval"]:
                return
            seq += 1
            last = now
            put_latest(outbox, snapshot(current, run_id=options["run_id"], seq=seq,
                                       status="completed" if phase == "completed" else "running",
                                       metadata=metadata))

        sim.run(observer=observe)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        seq += 1
        failure = {"schema_version": 1, "type": "simulation_snapshot", "run_id": options["run_id"],
                   "seq": seq, "status": "failed", "error": str(exc),
                   "sim_time": float(sim.current_time) if sim else 0.0,
                   "metadata": metadata, "sensors": [], "chargers": [], "alive_count": 0}
        put_latest(outbox, failure)
