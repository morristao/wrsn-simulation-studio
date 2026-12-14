#!/usr/bin/env python3
"""Submit one short task and deliberately resend its event; retain the task as evidence.

Requires DATABASE_URL and KAFKA_BOOTSTRAP_SERVERS for the same stack as --base-url.
Does not reset offsets, delete data, or modify historical outbox rows.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def check(base, url, bootstrap):
    from confluent_kafka import Consumer
    from monitor.database import make_pool
    from monitor.job_events import JobEventsRepository, KafkaPublisher, TOPIC

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {} if payload is None else {'Content-Type': 'application/json'}
        with urlopen(Request(base + path, data=data, headers=headers), timeout=10) as response:
            return json.load(response)

    payload = dict(name='kafka-check-' + uuid4().hex[:12], horizon=1, edge_budget=8, interval=0.01)
    job = await asyncio.to_thread(request, '/api/jobs', payload)
    pool = make_pool(url)
    # Separate observer group proves that the intentional resend actually reached Kafka.
    observer = Consumer({'bootstrap.servers': bootstrap, 'group.id': 'check-' + uuid4().hex,
        'enable.auto.commit': False, 'auto.offset.reset': 'earliest'})
    observer.subscribe([TOPIC])
    try:
        await pool.open(wait=True)
        deadline = time.monotonic() + 120
        while True:
            row = await asyncio.to_thread(request, '/api/jobs/' + job['id'])
            assert row['state'] != 'failed', row.get('error')
            async with pool.connection() as conn:
                processed = await (await conn.execute('SELECT event_id FROM monitor_processed_job_events '
                    'WHERE event_id=%s', (job['id'],))).fetchone()
            if row['state'] == 'succeeded' and processed:
                break
            assert time.monotonic() < deadline, 'Task/statistics timed out'
            await asyncio.sleep(0.2)
        async with pool.connection() as conn:
            event = (await (await conn.execute('SELECT payload FROM monitor_job_outbox '
                'WHERE event_id=%s', (job['id'],))).fetchone())['payload']
        stats = JobEventsRepository(pool)
        before = await stats.statistics()
        await KafkaPublisher(bootstrap)(event)
        received = 0
        while received < 2:
            assert time.monotonic() < deadline, 'Resend not observed'
            message = await asyncio.to_thread(observer.poll, 1)
            if message is None:
                continue
            assert not message.error(), message.error()
            if json.loads(message.value())['event_id'] == job['id']:
                received += 1
        # Wait for the application group to commit beyond the resend's offset.
        from monitor.job_events import GROUP
        from confluent_kafka import TopicPartition
        inspector = Consumer({'bootstrap.servers': bootstrap, 'group.id': GROUP,
                              'enable.auto.commit': False})
        try:
            partition = TopicPartition(TOPIC, message.partition())
            while True:
                offsets = await asyncio.to_thread(inspector.committed, [partition], timeout=5)
                if offsets[0].offset > message.offset():
                    break
                assert time.monotonic() < deadline, 'Application consumer did not commit resend'
                await asyncio.sleep(0.2)
        finally:
            await asyncio.to_thread(inspector.close)
        after = await stats.statistics()
        # Run on an idle stack so the aggregate comparison is unambiguous.
        assert after['completed'] == before['completed'], 'Concurrent jobs changed totals; rerun when idle'
        print(json.dumps({'check': 'passed', 'job_id': job['id'], 'observed_deliveries': received,
            'completed_before_resend': before['completed'], 'completed_after_resend': after['completed']}, indent=2))
    finally:
        await asyncio.to_thread(observer.close)
        await pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080')
    args = parser.parse_args()
    url, bootstrap = os.environ.get('DATABASE_URL'), os.environ.get('KAFKA_BOOTSTRAP_SERVERS')
    if not url or not bootstrap:
        parser.error('請設定 DATABASE_URL 與 KAFKA_BOOTSTRAP_SERVERS')
    asyncio.run(check(args.base_url.rstrip('/'), url, bootstrap))


if __name__ == '__main__':
    main()
