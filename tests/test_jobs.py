"""Real PostgreSQL queue concurrency; each test uses its own disposable schema."""
import asyncio
import os
from uuid import uuid4

import pytest


@pytest.fixture
def run_db():
    url = os.environ.get('TEST_DATABASE_URL')
    if not url:
        pytest.skip('TEST_DATABASE_URL is required for real PostgreSQL queue tests')

    def run(check):
        async def isolated():
            from psycopg import AsyncConnection, sql
            from monitor.database import make_pool, migrate
            from monitor.jobs import JobsRepository
            schema = 'test_jobs_' + uuid4().hex
            admin = await AsyncConnection.connect(url, autocommit=True)
            await admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
            pool = make_pool(url)
            pool.kwargs['options'] += f' -c search_path={schema}'
            try:
                await pool.open(wait=True)
                await asyncio.gather(migrate(pool), migrate(pool))
                await check(JobsRepository(pool), pool)
            finally:
                await pool.close()
                await admin.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
                await admin.close()
        asyncio.run(isolated())
    return run


def payload():
    from monitor.settings import validate_settings
    return validate_settings({'name': 'queue-test', 'horizon': 1, 'edge_budget': 8, 'interval': 0.01})


def test_readiness_pool_exhaustion_and_recovery(run_db):
    from contextlib import AsyncExitStack
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.health import install_health_api

    async def check(repo, pool):
        app = web.Application()
        install_health_api(app, pool, readiness_timeout=0.1)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get('/ready')).status == 200
            async with AsyncExitStack() as stack:
                for _ in range(pool.max_size):
                    await stack.enter_async_context(pool.connection())
                assert (await asyncio.wait_for(client.get('/ready'), 1)).status == 503
                assert (await client.get('/health')).status == 200
            assert (await client.get('/ready')).status == 200
            await pool.close()
            assert (await client.get('/ready')).status == 503
            assert (await client.get('/health')).status == 200
    run_db(check)


def test_two_workers_claim_each_job_once(run_db):
    async def check(repo, pool):
        jobs = [await repo.submit(payload()) for _ in range(24)]
        claims = []
        async def worker():
            owner = uuid4()
            while True:
                job = await repo.claim(owner)
                if job is None:
                    return
                claims.append(job['id'])
                await asyncio.sleep(0.002)
                await repo.finish(job['id'], owner, result={'ok': True})
        await asyncio.gather(worker(), worker())
        assert len(claims) == len(set(claims)) == 24
        assert set(claims) == {j['id'] for j in jobs}
        assert all(j['state'] == 'succeeded' for j in await repo.list())
    run_db(check)


def test_lock_skip_rollback_and_owner_guard(run_db):
    from psycopg.errors import CheckViolation
    from monitor.jobs import JobConflict
    async def check(repo, pool):
        first, second = await repo.submit(payload()), await repo.submit(payload())
        # Hold an uncommitted claim on first; another connection must skip it.
        async with pool.connection() as conn:
            with pytest.raises(RuntimeError):
                async with conn.transaction():
                    await conn.execute("UPDATE monitor_jobs SET state='running', worker_id=%s, started_at=clock_timestamp() WHERE id=%s", (uuid4(), first['id']))
                    other = await asyncio.wait_for(repo.claim(uuid4()), timeout=2)
                    assert other['id'] == second['id']
                    raise RuntimeError('force rollback')
        assert (await repo.get(first['id']))['state'] == 'queued'
        owner = uuid4()
        claimed = await repo.claim(owner)
        assert claimed['id'] == first['id']
        with pytest.raises(JobConflict):
            await repo.finish(first['id'], uuid4(), result={'bad': True})
        async with pool.connection() as conn:
            with pytest.raises(CheckViolation):
                async with conn.transaction():
                    await conn.execute("UPDATE monitor_jobs SET state='queued', worker_id=NULL, started_at=NULL WHERE id=%s", (first['id'],))
        await repo.finish(first['id'], owner, error='example failure')
        with pytest.raises(JobConflict):
            await repo.finish(first['id'], owner, result={'late': True})
        assert await repo.claim(uuid4()) is None  # no automatic redelivery of running/failed
    run_db(check)


def test_api_durable_acceptance_idempotency_and_errors(run_db):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.jobs_api import install_jobs_api
    async def check(repo, pool):
        app = web.Application(client_max_size=16 * 1024)
        install_jobs_api(app, repo)
        async with TestClient(TestServer(app)) as client:
            async def submit(data=None):
                return await client.post('/api/jobs', json=data or payload(), headers={'Idempotency-Key': 'same-request'})
            replies = await asyncio.gather(submit(), submit())
            assert [r.status for r in replies] == [202, 202]
            rows = [await r.json() for r in replies]
            assert rows[0]['id'] == rows[1]['id']
            path = replies[0].headers['Location']
            assert (await repo.get(rows[0]['id']))['state'] == 'queued'  # visible on another connection, no Worker
            assert len((await (await client.get('/api/jobs')).json())['items']) == 1
            assert (await submit({**payload(), 'seed': 1})).status == 409
            assert (await client.get(path)).status == 200
            assert (await client.get('/api/jobs/not-uuid')).status == 400
            assert (await client.get('/api/jobs/' + str(uuid4()))).status == 404
            assert (await client.get('/api/jobs?limit=0')).status == 400
            assert (await client.post('/api/jobs', json={'name': 'bad', 'seed': True})).status == 400
            assert (await client.post('/api/jobs', data='{', headers={'Content-Type': 'application/json'})).status == 400
            assert (await client.post('/api/jobs', data='bad')).status == 415
            assert (await client.post('/api/jobs', json=payload(), headers={'Origin': 'https://evil.example'})).status == 403
            assert (await client.post('/api/jobs', json=payload(), headers={'Sec-Fetch-Site': 'cross-site'})).status == 403
            await pool.close()
            assert (await client.get(path)).status == 503
    run_db(check)


def test_worker_success_failure_and_cancellation(run_db):
    from monitor.job_worker import work_once
    async def check(repo, pool):
        owner = uuid4()
        good = await repo.submit(payload())
        async def success(job):
            assert (await repo.get(job['id']))['state'] == 'running'
            return {'status': 'completed'}
        await work_once(repo, owner, success)
        assert (await repo.get(good['id']))['state'] == 'succeeded'
        bad = await repo.submit(payload())
        async def failure(job):
            raise RuntimeError('expected error')
        await work_once(repo, owner, failure)
        assert 'expected error' in (await repo.get(bad['id']))['error']
        stopped = await repo.submit(payload())
        async def cancel(job):
            raise asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await work_once(repo, owner, cancel)
        assert (await repo.get(stopped['id']))['state'] == 'failed'
        assert not await work_once(repo, owner, success)
    run_db(check)


def test_real_simulation_worker(run_db):
    from monitor.job_worker import work_once
    async def check(repo, pool):
        job = await repo.submit(payload())
        assert await work_once(repo, uuid4())
        finished = await repo.get(job['id'])
        assert finished['state'] == 'succeeded', finished['error']
        result = finished['result']
        assert result['run_id'] == str(job['id'])
        assert result['status'] == 'completed'
        assert len(result['sensors']) == 250
        assert result['metadata']['scenario_sha256']
        frames = await repo.frames(job['id'])
        assert frames
        assert frames[-1] == result
        assert frames[-1]['status'] == 'completed'
        assert len({frame['seq'] for frame in frames}) == len(frames)
    run_db(check)


def test_manual_recovery_retry_and_terminal_race(run_db):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.jobs_api import install_jobs_api
    from monitor.jobs import JobConflict

    async def check(repo, pool):
        app = web.Application()
        install_jobs_api(app, repo)
        job = await repo.submit(payload())
        owner = uuid4()
        await repo.claim(owner)
        async with TestClient(TestServer(app)) as client:
            path = '/api/jobs/' + str(job['id'])
            confirmation = {'worker_id': str(owner), 'confirmed_stopped': True, 'reason': '已確認測試執行者停止'}
            assert (await client.post(path + '/retry', headers={'Idempotency-Key':'early'})).status == 409
            assert (await client.post(path + '/fail-stopped', json={**confirmation, 'confirmed_stopped':False})).status == 400
            assert (await client.post(path + '/fail-stopped', json={**confirmation, 'worker_id':None})).status == 400
            assert (await client.post(path + '/fail-stopped', json={**confirmation, 'worker_id':str(uuid4())})).status == 409
            assert (await client.post(path + '/fail-stopped', json=confirmation, headers={'Origin':'https://evil.example'})).status == 403
            async with pool.connection() as conn:
                await conn.execute("ALTER TABLE monitor_job_recoveries ADD CONSTRAINT test_failure CHECK (reason='blocked')")
            # Audit failure must not leave a terminal job or outbox event behind.
            assert (await client.post(path + '/fail-stopped', json=confirmation)).status == 503
            assert (await repo.get(job['id']))['state'] == 'running'
            async with pool.connection() as conn:
                await conn.execute('ALTER TABLE monitor_job_recoveries DROP CONSTRAINT test_failure')
            replies = await asyncio.gather(*[client.post(path + '/fail-stopped', json=confirmation) for _ in range(2)])
            assert [r.status for r in replies] == [200, 200]
            with pytest.raises(JobConflict):
                await repo.finish(job['id'], owner, result={'late':True})
            assert (await client.post(path + '/retry')).status == 400
            replies = await asyncio.gather(*[client.post(path + '/retry', headers={'Idempotency-Key':'retry-request'}) for _ in range(2)])
            rows = [await r.json() for r in replies]
            assert [r.status for r in replies] == [202, 202]
            assert rows[0]['id'] == rows[1]['id'] != str(job['id'])
            assert rows[0]['retry_of'] == str(job['id'])
            assert rows[0]['payload'] == job['payload']
            assert (await repo.get(job['id']))['state'] == 'failed'
            async with pool.connection() as conn:
                assert len(await (await conn.execute('SELECT * FROM monitor_job_recoveries')).fetchall()) == 1
                assert len(await (await conn.execute('SELECT * FROM monitor_job_outbox')).fetchall()) == 1
            # Conversely, successful completion wins before operator recovery.
            next_owner = uuid4()
            next_job = await repo.claim(next_owner)
            await repo.finish(next_job['id'], next_owner, result={'ok':True})
            with pytest.raises(JobConflict):
                await repo.fail_stopped(next_job['id'], next_owner, 'stale UI')
    run_db(check)


def test_replay_retention_owner_guard_and_suspected_filter(run_db):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from monitor.jobs_api import install_jobs_api
    from monitor.jobs import JobConflict

    async def check(repo, pool):
        job = await repo.submit(payload())
        owner = uuid4()
        await repo.claim(owner)
        def frame(seq):
            return {'seq':seq, 'type':'simulation_snapshot', 'run_id':str(job['id']), 'status':'running'}
        with pytest.raises(JobConflict):
            await repo.record_snapshot(job['id'], uuid4(), frame(0))
        for seq in range(305):
            await repo.record_snapshot(job['id'], owner, frame(seq))
        frames = await repo.frames(job['id'])
        assert len(frames) == 300
        assert frames[0]['seq'] == 0 and frames[-1]['seq'] == 304
        assert [f['seq'] for f in await repo.frames(job['id'], 302)] == [303,304]
        assert not await repo.list(stalled_after=3600)
        old = await repo.submit(payload())
        async with pool.connection() as conn:
            await conn.execute("UPDATE monitor_jobs SET state='running', worker_id=%s, "
                "started_at=clock_timestamp()-interval '30 minutes' WHERE id=%s", (uuid4(), old['id']))
        assert [row['id'] for row in await repo.list(stalled_after=900)] == [old['id']]
        app = web.Application()
        install_jobs_api(app, repo)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get('/api/jobs?stalled_after_seconds=0')).status == 400
            assert (await client.get('/api/jobs/' + str(job['id']) + '/frames?after_seq=-2')).status == 400
            assert (await client.get('/api/jobs/' + str(uuid4()) + '/frames')).status == 404
            data = await (await client.get('/api/jobs/' + str(job['id']) + '/frames')).json()
            assert len(data['items']) == 300
        await repo.fail_stopped(job['id'], owner, 'test cleanup')
        with pytest.raises(JobConflict):
            await repo.record_snapshot(job['id'], owner, frame(306))
    run_db(check)


def test_independent_api_and_two_worker_processes(run_db):
    """Actual CLI boundaries: API queues while Workers are absent; two processes drain DB."""
    import signal
    import socket
    import sys
    from aiohttp import ClientSession, ClientConnectorError
    from psycopg.conninfo import make_conninfo
    async def check(repo, pool):
        # Inherit only this test's schema in each independent process.
        async with pool.connection() as conn:
            schema = (await (await conn.execute('SELECT current_schema() AS name')).fetchone())['name']
        env = {**os.environ, 'DATABASE_URL': make_conninfo(os.environ['TEST_DATABASE_URL'], options=f'-c search_path={schema}')}
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        api = await asyncio.create_subprocess_exec(
            sys.executable, 'scripts/task_api.py', '--port', str(port), env=env,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        workers = []
        try:
            async with ClientSession() as client:
                base = f'http://127.0.0.1:{port}'
                for _ in range(200):
                    try:
                        async with client.get(base + '/health') as r:
                            assert r.status == 200
                        break
                    except ClientConnectorError:
                        if api.returncode is not None:
                            raise AssertionError((await api.stderr.read()).decode())
                        await asyncio.sleep(0.05)
                else:
                    raise AssertionError('API startup timed out')
                ids = []
                async with client.get(base + '/') as r:
                    assert r.status == 200
                    page = await r.text()
                    assert 'id="timeline"' in page and 'id="fail-stopped"' in page
                for asset in ('platform.js', 'viewer.js', 'settings.js'):
                    async with client.get(base + '/' + asset) as r:
                        assert r.status == 200
                for _ in range(2):
                    async with client.post(base + '/api/jobs', json=payload()) as r:
                        assert r.status == 202
                        row = await r.json()
                        assert row['state'] == 'queued'
                        ids.append(row['id'])
                for _ in range(2):
                    workers.append(await asyncio.create_subprocess_exec(
                        sys.executable, 'scripts/task_worker.py', '--once', env=env,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE))
                for worker in workers:
                    _, stderr = await asyncio.wait_for(worker.communicate(), timeout=40)
                    assert worker.returncode == 0, stderr.decode()
                rows = [await repo.get(id) for id in ids]
                assert {r['state'] for r in rows} == {'succeeded'}
                assert len({r['worker_id'] for r in rows}) == 2
                for row in rows:
                    async with client.get(base + '/api/jobs/' + str(row['id'])) as r:
                        assert (await r.json())['result']['status'] == 'completed'
        finally:
            for process in [*workers, api]:
                if process.returncode is None:
                    process.send_signal(signal.SIGTERM)
                    try:
                        await asyncio.wait_for(process.wait(), timeout=10)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
    run_db(check)
