"""Readiness failures must not turn into process liveness failures."""
import asyncio
from contextlib import asynccontextmanager

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from psycopg import OperationalError
import pytest

from monitor.health import install_health_api


@pytest.mark.parametrize('failure', ['database', 'schema', 'timeout'])
def test_readiness_failure_liveness_and_recovery(failure):
    class Pool:
        broken = True
        active = 0

        @asynccontextmanager
        async def connection(self):
            self.active += 1
            try:
                if self.broken and failure == 'timeout':
                    await asyncio.Event().wait()
                if self.broken and failure == 'database':
                    raise OperationalError('private connection details')
                yield self
            finally:
                self.active -= 1

        async def execute(self, query):
            return self

        async def fetchall(self):
            return [{'version': v} for v in ([1] if self.broken else [1, 2, 3, 4])]

    async def check():
        pool = Pool()
        app = web.Application()
        install_health_api(app, pool, readiness_timeout=0.05)
        async with TestClient(TestServer(app)) as client:
            response = await asyncio.wait_for(client.get('/ready'), timeout=1)
            assert response.status == 503
            assert await response.json() == {'service': 'task-api', 'status': 'not_ready'}
            assert pool.active == 0  # timeout unwinds the connection context
            assert (await client.get('/health')).status == 200
            pool.broken = False
            assert (await client.get('/ready')).status == 200
            assert pool.active == 0
    asyncio.run(check())
