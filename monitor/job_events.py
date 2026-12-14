"""Outbox relay and idempotent PostgreSQL projection; Kafka is only the transport."""
import asyncio
import json
from uuid import UUID

TOPIC = 'wrsn.jobs.completed.v1'
GROUP = 'wrsn-job-statistics-v1'


def decode_event(raw):
    event = json.loads(raw)
    if (not isinstance(event, dict) or event.get('type') != 'job.completed'
            or type(event.get('version')) is not int or event['version'] != 1
            or event.get('state') not in ('succeeded', 'failed')
            or not isinstance(event.get('finished_at'), str)):
        raise ValueError('不支援的任務完成事件')
    if str(UUID(event['event_id'])) != event['event_id'] or event['event_id'] != event['job_id']:
        raise ValueError('事件與任務識別碼不符')
    return event


class JobEventsRepository:
    def __init__(self, pool):
        self.pool = pool

    async def publish_once(self, publisher):
        # Keep the row lock until broker ACK and DB commit. Multiple relays skip locks.
        async with self.pool.connection() as conn:
            cursor = await conn.execute('SELECT * FROM monitor_job_outbox '
                'WHERE published_at IS NULL ORDER BY created_at, event_id '
                'FOR UPDATE SKIP LOCKED LIMIT 1')
            row = await cursor.fetchone()
            if row is None:
                return False
            await publisher(row['payload'])
            await conn.execute('UPDATE monitor_job_outbox SET published_at=clock_timestamp() '
                               'WHERE event_id=%s', (row['event_id'],))
        return True

    async def apply(self, event):
        from psycopg.types.json import Jsonb
        async with self.pool.connection() as conn:
            # Validate against the immutable local event contract before counting.
            cursor = await conn.execute('SELECT event_id FROM monitor_job_outbox '
                'WHERE event_id=%s AND payload=%s', (UUID(event['event_id']), Jsonb(event)))
            if await cursor.fetchone() is None:
                raise ValueError('事件與本系統 outbox 不符')
            cursor = await conn.execute('INSERT INTO monitor_processed_job_events(event_id) '
                'VALUES (%s) ON CONFLICT DO NOTHING RETURNING event_id', (UUID(event['event_id']),))
            if await cursor.fetchone() is None:
                return False
            await conn.execute('UPDATE monitor_job_statistics SET '
                'succeeded=succeeded+%s, failed=failed+%s, updated_at=clock_timestamp() WHERE id=1',
                (int(event['state'] == 'succeeded'), int(event['state'] == 'failed')))
        return True

    async def statistics(self):
        async with self.pool.connection() as conn:
            # One statement/snapshot: counts and progress correspond to each other.
            cursor = await conn.execute('SELECT succeeded, failed, succeeded+failed AS completed, '
                'updated_at, (SELECT count(*) FROM monitor_job_outbox WHERE published_at IS NULL) '
                'AS pending_publish, (SELECT count(*) FROM monitor_job_outbox o WHERE NOT EXISTS '
                '(SELECT 1 FROM monitor_processed_job_events p WHERE p.event_id=o.event_id)) '
                "AS pending_statistics, (SELECT count(*) FROM monitor_jobs WHERE state='succeeded') AS actual_succeeded, "
                "(SELECT count(*) FROM monitor_jobs WHERE state='failed') AS actual_failed "
                'FROM monitor_job_statistics WHERE id=1')
            return await cursor.fetchone()


class KafkaPublisher:
    def __init__(self, bootstrap, topic=TOPIC):
        from confluent_kafka import Producer
        self.topic = topic
        self.producer = Producer({'bootstrap.servers': bootstrap, 'enable.idempotence': True,
                                  'acks': 'all', 'delivery.timeout.ms': 10000})

    def send(self, event):
        delivered = []
        self.producer.produce(self.topic, key=event['job_id'].encode(),
            value=json.dumps(event).encode(), on_delivery=lambda error, message: delivered.append(error))
        remaining = self.producer.flush(12)
        if remaining or not delivered or delivered[0] is not None:
            raise RuntimeError(f'Kafka 尚未確認事件送達：{delivered}')

    async def __call__(self, event):
        await asyncio.to_thread(self.send, event)


async def consume_message(repository, consumer, message):
    """DB transaction must finish before committing the next Kafka offset."""
    if message.error():
        raise RuntimeError(str(message.error()))
    event = decode_event(message.value())
    await repository.apply(event)
    await asyncio.to_thread(consumer.commit, message=message, asynchronous=False)
