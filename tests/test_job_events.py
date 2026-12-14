"""Crash windows and idempotency using real PostgreSQL and optional real Kafka."""
import asyncio
import json
import os
from uuid import uuid4

import pytest

from test_jobs import run_db, payload  # shared disposable-schema fixture
from monitor.job_events import (JobEventsRepository, decode_event, consume_message,
                                KafkaPublisher)


async def finish(repo, state='succeeded'):
    job = await repo.submit(payload())
    owner = uuid4()
    assert (await repo.claim(owner))['id'] == job['id']
    await repo.finish(job['id'], owner, **({'result': {'ok': True}} if state == 'succeeded'
                                       else {'error': 'test failure'}))
    async with repo.pool.connection() as conn:
        return (await (await conn.execute('SELECT payload FROM monitor_job_outbox '
                          'WHERE event_id=%s', (job['id'],))).fetchone())['payload']


def test_concurrent_duplicate_delivery_and_projection_api(run_db):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.jobs_api import install_jobs_api
    async def check(repo, pool):
        events = JobEventsRepository(pool)
        good, bad = await finish(repo), await finish(repo, 'failed')
        results = await asyncio.gather(*(events.apply(good) for _ in range(12)))
        assert sum(results) == 1
        assert await events.apply(bad)
        assert not await events.apply(bad)
        stats = await events.statistics()
        assert (stats['completed'], stats['succeeded'], stats['failed']) == (2, 1, 1)
        assert stats['pending_statistics'] == 0
        assert stats['pending_publish'] == 2
        with pytest.raises(ValueError):
            await events.apply({**good, 'state': 'failed'})
        app = web.Application()
        install_jobs_api(app, repo)
        async with TestClient(TestServer(app)) as client:
            response = await client.get('/api/jobs/statistics')
            assert response.status == 200
            assert (await response.json())['completed'] == 2
            listed = await (await client.get('/api/jobs')).json()
            assert listed['items'][0]['name'] == payload()['name']
    run_db(check)


def test_terminal_update_and_outbox_rollback_together(run_db):
    async def check(repo, pool):
        job = await repo.submit(payload())
        owner = uuid4()
        await repo.claim(owner)
        async with pool.connection() as conn:
            with pytest.raises(RuntimeError):
                async with conn.transaction():
                    await conn.execute("UPDATE monitor_jobs SET state='succeeded',result='{}',"
                        "finished_at=clock_timestamp() WHERE id=%s", (job['id'],))
                    assert await (await conn.execute('SELECT * FROM monitor_job_outbox')).fetchone()
                    raise RuntimeError('crash before commit')
        assert (await repo.get(job['id']))['state'] == 'running'
        async with pool.connection() as conn:
            assert await (await conn.execute('SELECT * FROM monitor_job_outbox')).fetchone() is None
        await repo.finish(job['id'], owner, result={})
    run_db(check)


def test_publish_retry_after_ack_but_before_db_commit(run_db):
    async def check(repo, pool):
        events = JobEventsRepository(pool)
        event = await finish(repo)
        deliveries = []
        async def uncertain_ack(value):
            deliveries.append(value)
            raise RuntimeError('broker accepted but process lost ACK/DB transaction')
        with pytest.raises(RuntimeError):
            await events.publish_once(uncertain_ack)
        assert (await events.statistics())['pending_publish'] == 1
        async def accepted(value):
            deliveries.append(value)
        assert await events.publish_once(accepted)
        assert not await events.publish_once(accepted)
        assert deliveries == [event, event]
        assert [await events.apply(e) for e in deliveries] == [True, False]
        assert (await events.statistics())['completed'] == 1
    run_db(check)


def test_statistics_rollback_and_offset_commit_failure(run_db):
    async def check(repo, pool):
        events = JobEventsRepository(pool)
        event = await finish(repo)
        # Force aggregate failure; inbox insertion must roll back as well.
        async with pool.connection() as conn:
            await conn.execute("ALTER TABLE monitor_job_statistics ADD CONSTRAINT test_failure CHECK (succeeded=0)")
        from psycopg.errors import CheckViolation
        with pytest.raises(CheckViolation):
            await events.apply(event)
        async with pool.connection() as conn:
            assert await (await conn.execute('SELECT * FROM monitor_processed_job_events')).fetchone() is None
            await conn.execute('ALTER TABLE monitor_job_statistics DROP CONSTRAINT test_failure')
        class Message:
            def error(self): return None
            def value(self): return json.dumps(event).encode()
        class Consumer:
            def __init__(self): self.calls = 0
            def commit(self, **kwargs):
                self.calls += 1
                assert kwargs['asynchronous'] is False
                if self.calls == 1:
                    raise RuntimeError('offset ACK lost')
        consumer = Consumer()
        with pytest.raises(RuntimeError):
            await consume_message(events, consumer, Message())
        await consume_message(events, consumer, Message())
        assert (await events.statistics())['completed'] == 1
    run_db(check)


@pytest.mark.parametrize('value', ['{}', '[]', '{', '{"type":"other"}'])
def test_reject_bad_contract(value):
    with pytest.raises(ValueError):
        decode_event(value)


def test_real_kafka_redelivery(run_db):
    bootstrap = os.environ.get('TEST_KAFKA_BOOTSTRAP_SERVERS')
    if not bootstrap:
        pytest.skip('TEST_KAFKA_BOOTSTRAP_SERVERS required')
    from confluent_kafka import Consumer
    from confluent_kafka.admin import AdminClient, NewTopic
    async def check(repo, pool):
        events = JobEventsRepository(pool)
        event = await finish(repo)
        topic = 'test-wrsn-' + uuid4().hex
        admin = AdminClient({'bootstrap.servers': bootstrap})
        for future in admin.create_topics([NewTopic(topic, num_partitions=3, replication_factor=1)]).values():
            await asyncio.to_thread(future.result, 15)
        publisher = KafkaPublisher(bootstrap, topic=topic)
        assert await events.publish_once(publisher)
        await publisher(event)  # deliberate application-level resend, same event_id
        consumer = Consumer({'bootstrap.servers': bootstrap, 'group.id': 'test-' + uuid4().hex,
            'auto.offset.reset': 'earliest', 'enable.auto.commit': False})
        consumer.subscribe([topic])
        received = 0
        deadline = asyncio.get_running_loop().time() + 40
        try:
            while received < 2:
                assert asyncio.get_running_loop().time() < deadline, 'Kafka delivery timeout'
                message = await asyncio.to_thread(consumer.poll, 1)
                if message is None:
                    continue
                assert not message.error(), message.error()
                value = decode_event(message.value())
                if value['event_id'] == event['event_id']:
                    await consume_message(events, consumer, message)
                    received += 1
            assert (await events.statistics())['completed'] == 1
            assert (await events.statistics())['pending_publish'] == 0
        finally:
            await asyncio.to_thread(consumer.close)
            for future in admin.delete_topics([topic]).values():
                await asyncio.to_thread(future.result, 15)
    run_db(check)


def test_concurrent_relays_skip_locked_events(run_db):
    async def check(repo, pool):
        events = JobEventsRepository(pool)
        first, second = await finish(repo), await finish(repo)
        holding, release = asyncio.Event(), asyncio.Event()
        sent = []
        async def slow(value):
            sent.append(value['event_id'])
            holding.set()
            await release.wait()
        async def fast(value):
            sent.append(value['event_id'])
        task = asyncio.create_task(events.publish_once(slow))
        await asyncio.wait_for(holding.wait(), 2)
        try:
            assert await asyncio.wait_for(events.publish_once(fast), 2)
        finally:
            release.set()
            await task
        assert set(sent) == {first['event_id'], second['event_id']}
        assert len(sent) == 2
    run_db(check)


def test_migration_backfills_historical_terminal_jobs(run_db):
    async def check(repo, pool):
        # Recreate only this disposable schema's pre-v3 event state.
        event = await finish(repo)
        async with pool.connection() as conn:
            await conn.execute('DROP TRIGGER monitor_jobs_emit_event ON monitor_jobs')
            await conn.execute('DROP FUNCTION monitor_jobs_emit_event()')
            await conn.execute('DROP FUNCTION monitor_terminal_event(monitor_jobs)')
            await conn.execute('DROP TABLE monitor_processed_job_events, monitor_job_statistics, monitor_job_outbox')
            await conn.execute('DELETE FROM monitor_schema_migrations WHERE version=3')
        from monitor.database import migrate
        await migrate(pool)
        await migrate(pool)
        async with pool.connection() as conn:
            rows = await (await conn.execute('SELECT payload FROM monitor_job_outbox')).fetchall()
        assert len(rows) == 1
        assert rows[0]['payload'] == event
        assert await JobEventsRepository(pool).apply(event)
    run_db(check)
