"""Monitor contracts: observation parity, terminal replay and protocol isolation."""
import asyncio
import heapq
import json
import queue

import lpbts  # expose inherited top-level simulator modules
import pytest

from simulator import Simulator
from monitor.worker import put_latest


def test_observer_sees_settled_timestamp_and_preserves_state():
    class Event:
        def __init__(self, t, delta, follow=False):
            self.time_end, self.delta, self.follow = t, delta, follow
        def __lt__(self, other):
            return self.time_end < other.time_end
        def handle_event(self, sim):
            sim.round += self.delta
            return [Event(self.time_end, 7)] if self.follow else []

    def build():
        sim = Simulator(end_time=2)
        for event in [Event(0, 1, True), Event(0, 2), Event(1, 3), Event(3, 100)]:
            sim.schedule_event(event)
        return sim

    plain, observed = build(), build()
    plain.run()
    seen = []
    observed.run(lambda sim, phase: seen.append((phase, sim.current_time, sim.round)))
    assert seen == [('start', 0, 0), ('update', 0, 10), ('update', 1, 13), ('completed', 1, 13)]
    assert (plain.current_time, plain.round) == (observed.current_time, observed.round)
    assert plain.event_queue == observed.event_queue == []


def test_latest_mailbox_is_bounded():
    out = queue.Queue(maxsize=1)
    for seq in range(100):
        put_latest(out, {"seq": seq})
    assert out.qsize() == 1
    assert out.get_nowait() == {"seq": 99}


def test_websocket_reconnect_origin_and_read_only():
    pytest.importorskip('aiohttp')
    from aiohttp import WSMsgType, WSServerHandshakeError
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.server import SnapshotStore, create_app

    async def check():
        store = SnapshotStore('test-run')
        async with TestClient(TestServer(create_app(store))) as client:
            assert (await client.get('/')).status == 200
            assert (await client.get('/health')).status == 200
            ws = await client.ws_connect('/ws')
            assert (await ws.receive_json(timeout=2))['status'] == 'starting'
            store.accept({**store.latest, 'seq': 1, 'status': 'completed'})
            assert (await ws.receive_json(timeout=2))['status'] == 'completed'
            await ws.close()
            ws = await client.ws_connect('/ws?run_id=test-run')
            assert (await ws.receive_json(timeout=2))['seq'] == 1
            await ws.send_str('{"type":"stop"}')
            assert (await ws.receive(timeout=2)).type == WSMsgType.CLOSE
            assert ws.close_code == 1008
            with pytest.raises(WSServerHandshakeError) as error:
                await client.ws_connect('/ws', origin='https://untrusted.example')
            assert error.value.status == 403
            with pytest.raises(WSServerHandshakeError) as error:
                await client.ws_connect('/ws?run_id=another-run')
            assert error.value.status == 404
    asyncio.run(check())


def test_actual_physics_matches_without_monitor():
    from lpbts import worlds as W
    from events import HeartbeatEvent
    from monitor.worker import snapshot
    world = W.generate_world(603, 'monitor-regression')
    # No planner: exercise real heartbeat energy/deaths using the same sealed world.
    def build():
        sim = W.build_world_simulator(world, None, {}, horizon=10)
        sim.event_queue = [e for e in sim.event_queue if isinstance(e, HeartbeatEvent)]
        heapq.heapify(sim.event_queue)
        return sim
    a, b = build(), build()
    seen = []
    a.run()
    b.run(lambda sim, phase: seen.append(snapshot(sim, run_id='test', seq=len(seen),
                                                 status=phase, metadata={})))
    assert [s.get_energy() for s in a.sensors] == [s.get_energy() for s in b.sensors]
    assert a.charger.energy == b.charger.energy
    assert a.data_logger.get_summary(a) == b.data_logger.get_summary(b)
    first = seen[0]['sensors'][0]['energy_j']
    b.sensors[0].set_energy(0)
    assert seen[0]['sensors'][0]['energy_j'] == first  # copied, never mutable model references
    json.dumps(seen, allow_nan=False)


def test_planner_decisions_and_energy_match_with_observer():
    from lpbts import episodes as E, worlds as W
    from lpbts.strategy import LPBTSStrategy
    from monitor.worker import snapshot
    E.pin_threads()
    world = W.generate_world(603, 'monitor-planner-regression')
    policy, critic = E.load_policy(), E.load_critic()
    def build():
        return W.build_world_simulator(world, LPBTSStrategy,
                                       {'policy': policy, 'critic': critic, 'edge_budget': 64},
                                       horizon=50)
    a, b = build(), build()
    a.run()
    b.run(lambda sim, phase: snapshot(sim, run_id='test', seq=1, status=phase, metadata={}))
    assert [s.get_energy() for s in a.sensors] == [s.get_energy() for s in b.sensors]
    assert a.charger.energy == b.charger.energy
    assert a.charger.get_position() == b.charger.get_position()
    traces_a, traces_b = a.route_strategy.traces, b.route_strategy.traces
    assert traces_a
    assert len(traces_a) == len(traces_b)
    for left, right in zip(traces_a, traces_b):
        assert left['state_hash'] == right['state_hash']
        assert left['selected_canonical_action_id'] == right['selected_canonical_action_id']
        assert left['search'] == right['search']


def test_unexpected_worker_exit_becomes_failed_snapshot():
    pytest.importorskip('aiohttp')
    from monitor.server import SnapshotStore, pump
    from types import SimpleNamespace

    async def check():
        store = SnapshotStore('test')
        task = asyncio.create_task(pump(queue.Queue(), store, SimpleNamespace(exitcode=9)))
        try:
            await asyncio.sleep(0.01)
            assert store.latest['status'] == 'failed'
            assert 'exitcode=9' in store.latest['error']
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    asyncio.run(check())
