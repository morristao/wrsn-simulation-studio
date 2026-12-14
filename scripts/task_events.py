#!/usr/bin/env python3
"""Independent Kafka outbox producer or statistics consumer."""
import argparse
import asyncio
import logging
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def serve(role, url, bootstrap):
    from monitor.database import make_pool, SettingsRepository
    from monitor.job_events import (JobEventsRepository, KafkaPublisher, TOPIC, GROUP, consume_message)
    pool = make_pool(url)
    consumer = None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        await pool.open(wait=True, timeout=10)
        await SettingsRepository(pool).check_schema()
        repository = JobEventsRepository(pool)
        logging.info('Kafka %s started', role)
        if role == 'producer':
            publisher = KafkaPublisher(bootstrap)
            while not stop.is_set():
                if not await repository.publish_once(publisher):
                    await asyncio.sleep(1)
        else:
            from confluent_kafka import Consumer
            consumer = Consumer({'bootstrap.servers': bootstrap, 'group.id': GROUP,
                'enable.auto.commit': False, 'enable.auto.offset.store': False,
                'auto.offset.reset': 'earliest', 'allow.auto.create.topics': False})
            consumer.subscribe([TOPIC])
            while not stop.is_set():
                message = await asyncio.to_thread(consumer.poll, 1)
                if message is not None:
                    await consume_message(repository, consumer, message)
    finally:
        if consumer is not None:
            await asyncio.to_thread(consumer.close)
        await pool.close()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['producer', 'consumer'])
    args = parser.parse_args()
    url = os.environ.get('DATABASE_URL')
    bootstrap = os.environ.get('KAFKA_BOOTSTRAP_SERVERS')
    if not url or not bootstrap:
        parser.error('請設定 DATABASE_URL 與 KAFKA_BOOTSTRAP_SERVERS')
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(serve(args.role, url, bootstrap))
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    # Any DB, broker, invalid event or offset error exits without skipping messages.
    # Compose restarts the process; outbox/inbox safely handle redelivery.


if __name__ == '__main__':
    main()
