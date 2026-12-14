"""Separate process liveness from bounded database readiness."""
import asyncio

from aiohttp import web
from psycopg import Error
from psycopg_pool import PoolClosed, PoolTimeout

from monitor.database import SettingsRepository


def install_health_api(app, pool, *, readiness_timeout=2.0):
    async def health(request):
        return web.json_response({'service': 'task-api', 'status': 'up'})

    async def check_database():
        await SettingsRepository(pool).check_schema()
        # Exercise read access to both core tables, without returning user data.
        async with pool.connection() as conn:
            await conn.execute('SELECT id FROM monitor_settings LIMIT 0')
            await conn.execute('SELECT id FROM monitor_jobs LIMIT 0')

    async def ready(request):
        try:
            # Bound pool acquisition AND queries together, not just SQL execution.
            await asyncio.wait_for(check_database(), timeout=readiness_timeout)
        except (asyncio.TimeoutError, Error, PoolClosed, PoolTimeout, RuntimeError):
            return web.json_response({'service': 'task-api', 'status': 'not_ready'}, status=503)
        return web.json_response({'service': 'task-api', 'status': 'ready'})

    app.router.add_get('/health', health)
    app.router.add_get('/ready', ready)
