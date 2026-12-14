#!/usr/bin/env python3
"""Independent PostgreSQL job consumer. Run multiple copies for concurrency."""
import argparse
import asyncio
import logging
import math
import os
from pathlib import Path
import signal
import sys
from uuid import uuid4

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key, '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def serve(url, poll, once):
    from monitor.database import make_pool, SettingsRepository
    from monitor.jobs import JobsRepository
    from monitor.job_worker import work_once
    pool = make_pool(url)
    worker_id = uuid4()
    logging.info('Worker %s started', worker_id)
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, task.cancel)
    try:
        await pool.open(wait=True, timeout=10)
        await SettingsRepository(pool).check_schema()
        repository = JobsRepository(pool)
        while True:
            # Fail closed on DB/commit errors: never blindly re-execute a job.
            worked = await work_once(repository, worker_id)
            if once:
                return
            if not worked:
                await asyncio.sleep(poll)
    finally:
        await pool.close()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poll', type=float, default=1.0)
    parser.add_argument('--once', action='store_true', help='嘗試領取一件工作後結束；供診斷使用')
    args = parser.parse_args()
    url = os.environ.get('DATABASE_URL')
    if not url:
        parser.error('請設定 DATABASE_URL')
    if not math.isfinite(args.poll) or args.poll <= 0:
        parser.error('--poll 必須為有限正數')
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(serve(url, args.poll, args.once))
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass


if __name__ == '__main__':
    main()
