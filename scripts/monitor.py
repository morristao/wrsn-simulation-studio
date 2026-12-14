#!/usr/bin/env python3
"""Local WebSocket monitor with optional PostgreSQL settings for one frozen LP-BTS world."""
import argparse
import asyncio
import contextlib
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import uuid

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=603)
    parser.add_argument("--horizon", type=positive_float, default=30000)
    parser.add_argument("--edge-budget", type=int, default=2048)
    parser.add_argument("--interval", type=positive_float, default=0.2,
                        help="minimum wall-clock interval between snapshot production")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument('--config-id', help='load a saved PostgreSQL profile; replaces seed/horizon/edge-budget/interval')
    args = parser.parse_args()
    database_url = os.environ.get('DATABASE_URL')
    if args.config_id and not database_url:
        parser.error('--config-id 需要 DATABASE_URL')
    if args.config_id:
        from uuid import UUID
        try:
            UUID(args.config_id)
        except ValueError:
            parser.error('--config-id 必須是 UUID')
        if any(arg.split('=')[0] in ('--seed', '--horizon', '--edge-budget', '--interval') for arg in sys.argv[1:]):
            parser.error('--config-id 不可與 seed/horizon/edge-budget/interval 混用')
    if args.edge_budget <= 0 or not 1 <= args.port <= 65535 or args.seed < 0:
        parser.error("edge-budget > 0, seed >= 0, port 1..65535 required")
    try:
        from aiohttp import web
        from monitor.server import SnapshotStore, create_app, pump
        from monitor.worker import run_worker
    except ImportError as exc:
        parser.exit(1, f"缺少監控套件：{exc}\n請執行 python -m pip install -r requirements-monitor.txt\n")
    options = vars(args).copy()
    options["run_id"] = uuid.uuid4().hex
    store = SnapshotStore(options["run_id"])
    repository = None
    pool = None
    if database_url:
        try:
            from monitor.database import make_pool, SettingsRepository
        except ImportError:
            parser.exit(1, '請執行 python -m pip install -r requirements-monitor.txt\n')
        pool = make_pool(database_url)
        repository = SettingsRepository(pool)
    app = create_app(store, repository)

    async def database_lifecycle(app):
        try:
            await pool.open(wait=True, timeout=10)
            await repository.check_schema()
            if args.config_id:
                from uuid import UUID
                from monitor.settings import FIELDS
                row = await repository.get(UUID(args.config_id))
                options.update({key: row[key] for key in FIELDS if key not in ('name', 'description')})
                options['config_id'] = str(row['id'])
                options['config_version'] = row['version']
                options['config_name'] = row['name']
            yield
        finally:
            await pool.close()

    if pool is not None:
        # Open/check the DB and freeze the chosen settings before spawning the worker.
        app.cleanup_ctx.append(database_lifecycle)

    async def lifecycle(app):
        ctx = mp.get_context("spawn")
        outbox = ctx.Queue(maxsize=1)
        process = ctx.Process(target=run_worker, args=(outbox, options), daemon=True)
        process.start()
        reader = asyncio.create_task(pump(outbox, store, process))
        try:
            yield
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader
            if process.is_alive():
                process.terminate()
            await asyncio.to_thread(process.join, 3)
            if process.is_alive():
                process.kill()
                await asyncio.to_thread(process.join)
            outbox.close()
            outbox.cancel_join_thread()

    app.cleanup_ctx.append(lifecycle)
    web.run_app(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
