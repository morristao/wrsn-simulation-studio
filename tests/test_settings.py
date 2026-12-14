"""PostgreSQL CRUD integration. Set TEST_DATABASE_URL to a disposable test database.

Each run creates and drops its own schema; no existing tables are changed.
"""
import asyncio
import os
from uuid import uuid4

import pytest

from monitor.settings import validate_settings


@pytest.mark.parametrize('patch', [dict(seed=True), dict(seed=-1), dict(seed=4294967296),
    dict(horizon=float('nan')), dict(interval=float('inf')), dict(edge_budget=1.5),
    dict(name=' '), dict(description=42), dict(unknown='x'), dict(version=1)])
def test_invalid_settings(patch):
    with pytest.raises(ValueError):
        validate_settings({'name': 'test', **patch})


def test_defaults_and_full_replace_validation():
    assert validate_settings({'name': ' test '})['seed'] == 603
    assert validate_settings({'name': ' test '})['name'] == 'test'
    with pytest.raises(ValueError):
        validate_settings({'name': 'test', 'version': 1}, update=True)
    with pytest.raises(ValueError):
        validate_settings({'name': 'test', 'seed': 10**1000})


def test_api_without_database():
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.server import SnapshotStore, create_app
    async def check():
        async with TestClient(TestServer(create_app(SnapshotStore('test')))) as client:
            assert (await client.get('/api/settings')).status == 503
            assert (await client.get('/settings.js')).status == 200
    asyncio.run(check())


def test_postgres_crud_and_persistence():
    url = os.environ.get('TEST_DATABASE_URL')
    if not url:
        pytest.skip('TEST_DATABASE_URL is required for real PostgreSQL integration')
    from aiohttp.test_utils import TestClient, TestServer
    from psycopg import AsyncConnection, sql
    from psycopg.errors import CheckViolation
    from monitor.database import make_pool, migrate, SettingsRepository
    from monitor.server import SnapshotStore, create_app

    async def check():
        schema = 'test_monitor_' + uuid4().hex
        admin = await AsyncConnection.connect(url, autocommit=True)
        await admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        pool = make_pool(url)
        # The schema is generated locally, never derived from untrusted input.
        pool.kwargs['options'] += f' -c search_path={schema}'
        try:
            await pool.open(wait=True)
            await asyncio.gather(migrate(pool), migrate(pool))  # lock + idempotency
            repo = SettingsRepository(pool)
            await repo.check_schema()
            async with TestClient(TestServer(create_app(SnapshotStore('test'), repo))) as client:
                async def create(name='test'):
                    return await client.post('/api/settings', json={'name': name})
                r = await create()
                assert r.status == 201
                row = await r.json()
                path = '/api/settings/' + row['id']
                assert r.headers['Location'] == path
                assert (await (await client.get(path)).json()) == row
                assert (await create()).status == 409
                assert (await create('test2')).status == 201
                assert (await (await client.get('/api/settings?limit=1&offset=1')).json())['items']
                for payload in ({'name':'bad','seed':True}, {'name':'bad','horizon':float('inf')}, [], {'name':'bad','run_id':'x'}):
                    assert (await client.post('/api/settings', json=payload)).status == 400
                assert (await client.post('/api/settings', data='{', headers={'Content-Type':'application/json'})).status == 400
                assert (await client.post('/api/settings', data='name=x')).status == 415
                assert (await client.post('/api/settings', json={'name':'x'}, headers={'Origin':'https://evil.example'})).status == 403
                assert (await client.delete(path+'?version=1', headers={'Sec-Fetch-Site':'cross-site'})).status == 403
                assert (await client.get('/api/settings/not-a-uuid')).status == 400
                assert (await client.get('/api/settings/'+str(uuid4()))).status == 404
                assert (await client.get('/api/settings?limit=0')).status == 400
                data = {k:row[k] for k in ('name','description','seed','horizon','edge_budget','interval','version')}
                updates = await asyncio.gather(client.put(path,json={**data,'seed':604}),
                                               client.put(path,json={**data,'seed':605}))
                assert sorted(r.status for r in updates) == [200,409]
                current = await (await client.get(path)).json()
                assert current['version'] == 2
                assert (await client.delete(path+'?version=1')).status == 409
                # Duplicate-name failure rolls back; current data stays intact.
                assert (await client.put(path,json={**data,'name':'test2','version':2})).status == 409
                assert (await (await client.get(path)).json()) == current
                # SQL injection stays a plain string value through bound parameters.
                injection = "x'); DROP TABLE monitor_settings; --"
                assert (await create(injection)).status == 201
                # DB constraints independently protect non-HTTP writers.
                with pytest.raises(CheckViolation):
                    async with pool.connection() as conn:
                        await conn.execute('UPDATE monitor_settings SET horizon=%s WHERE id=%s',(-1, row['id']))
                assert (await (await client.get(path)).json()) == current
            await pool.close()
            # Reopen the pool AND web app: settings survive application restart.
            pool = make_pool(url)
            pool.kwargs['options'] += f' -c search_path={schema}'
            await pool.open(wait=True)
            repo = SettingsRepository(pool)
            async with TestClient(TestServer(create_app(SnapshotStore('new-run'), repo))) as client:
                assert (await (await client.get(path)).json()) == current
                assert (await client.delete(path+'?version=2')).status == 204
                assert (await client.get(path)).status == 404
                assert (await client.delete(path+'?version=2')).status == 404
                assert (await client.get('/health')).status == 200
                # Real CLI -> DB load -> spawn worker -> WebSocket metadata.
                import signal
                import socket
                import sys
                from aiohttp import ClientSession, ClientConnectorError
                from psycopg.conninfo import make_conninfo
                profile = await repo.create(validate_settings({'name':'CLI smoke', 'seed':603,
                                                                'horizon':1, 'edge_budget':8, 'interval':0.01}))
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', 0))
                    port = sock.getsockname()[1]
                process = await asyncio.create_subprocess_exec(
                    sys.executable, 'scripts/monitor.py', '--config-id', str(profile['id']), '--port', str(port),
                    env={**os.environ, 'DATABASE_URL': make_conninfo(url, options=f'-c search_path={schema}')},
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
                try:
                    async with ClientSession() as session:
                        for _ in range(200):
                            try:
                                ws = await session.ws_connect(f'http://127.0.0.1:{port}/ws')
                                break
                            except ClientConnectorError:
                                if process.returncode is not None:
                                    raise AssertionError((await process.stderr.read()).decode())
                                await asyncio.sleep(0.05)
                        else:
                            raise AssertionError('monitor did not start')
                        async with ws:
                            while True:
                                snapshot = await ws.receive_json(timeout=30)
                                assert snapshot['status'] != 'failed', snapshot
                                if snapshot['status'] == 'completed':
                                    break
                            assert len(snapshot['sensors']) == 250
                            assert snapshot['horizon'] == 1
                            assert snapshot['metadata']['config_id'] == str(profile['id'])
                            assert snapshot['metadata']['config_version'] == 1
                            assert snapshot['metadata']['seed'] == 603
                            assert snapshot['metadata']['edge_budget'] == 8
                            assert snapshot['metadata']['interval'] == 0.01
                            await repo.delete(profile['id'], 1)
                            # Removing the saved profile leaves the running snapshot untouched.
                            async with session.ws_connect(f'http://127.0.0.1:{port}/ws') as again:
                                assert (await again.receive_json(timeout=2)) == snapshot
                finally:
                    if process.returncode is None:
                        process.send_signal(signal.SIGINT)
                    try:
                        await asyncio.wait_for(process.wait(), timeout=10)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
                assert process.returncode == 0
                await pool.close()
                assert (await client.get('/api/settings')).status == 503
                assert (await client.get('/health')).status == 200
        finally:
            await pool.close()
            await admin.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
            await admin.close()
    asyncio.run(check())
