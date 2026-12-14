"""Durable queue: short transactions, immutable input, no automatic redelivery."""
from uuid import uuid4

from psycopg.types.json import Jsonb


class JobMissing(Exception):
    pass


class JobConflict(Exception):
    pass


class JobsRepository:
    def __init__(self, pool):
        self.pool = pool

    async def submit(self, payload, key=None):
        async with self.pool.connection() as conn:
            return await self._submit(conn, payload, key)

    async def _submit(self, conn, payload, key, retry_of=None):
        cursor = await conn.execute(
            'INSERT INTO monitor_jobs(id, payload, idempotency_key, retry_of) VALUES (%s,%s,%s,%s) '
            'ON CONFLICT (idempotency_key) DO NOTHING RETURNING *',
            (uuid4(), Jsonb(payload), key, retry_of))
        row = await cursor.fetchone()
        if row is None:
            cursor = await conn.execute('SELECT * FROM monitor_jobs WHERE idempotency_key=%s', (key,))
            row = await cursor.fetchone()
            if row['payload'] != payload or row['retry_of'] != retry_of:
                raise JobConflict('同一 Idempotency-Key 不可搭配不同設定或來源任務')
        return row

    async def get(self, id):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('SELECT * FROM monitor_jobs WHERE id=%s', (id,))
            row = await cursor.fetchone()
            if row is None:
                raise JobMissing()
            return row

    async def list(self, limit=50, offset=0, stalled_after=None):
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT id, payload->>'name' AS name, state, worker_id, retry_of, created_at, started_at, finished_at, error "
                "FROM monitor_jobs WHERE (%s::integer IS NULL OR (state='running' "
                "AND started_at < clock_timestamp() - %s * interval '1 second')) "
                'ORDER BY created_at DESC, id LIMIT %s OFFSET %s',
                (stalled_after, stalled_after, limit, offset))
            return await cursor.fetchall()

    async def frames(self, id, after_seq=-1, limit=300):
        async with self.pool.connection() as conn:
            if await (await conn.execute('SELECT id FROM monitor_jobs WHERE id=%s', (id,))).fetchone() is None:
                raise JobMissing()
            cursor = await conn.execute('SELECT snapshot FROM monitor_job_frames '
                'WHERE job_id=%s AND seq>%s ORDER BY seq LIMIT %s', (id, after_seq, limit))
            return [row['snapshot'] for row in await cursor.fetchall()]

    @staticmethod
    async def _save_frame(conn, id, snapshot):
        await conn.execute('INSERT INTO monitor_job_frames(job_id, seq, snapshot) VALUES (%s,%s,%s) '
            'ON CONFLICT DO NOTHING', (id, snapshot['seq'], Jsonb(snapshot)))
        # Bound replay storage: first observed frame + latest 299, not scientific logs.
        await conn.execute('DELETE FROM monitor_job_frames WHERE job_id=%s AND seq NOT IN '
            '(SELECT seq FROM monitor_job_frames WHERE job_id=%s ORDER BY seq DESC LIMIT 299) '
            'AND seq <> (SELECT min(seq) FROM monitor_job_frames WHERE job_id=%s)', (id, id, id))

    async def record_snapshot(self, id, worker_id, snapshot):
        async with self.pool.connection() as conn:
            row = await (await conn.execute("SELECT id FROM monitor_jobs WHERE id=%s "
                "AND worker_id=%s AND state='running' FOR SHARE", (id, worker_id))).fetchone()
            if row is None:
                raise JobConflict('任務已結束或不屬於此 Worker')
            await self._save_frame(conn, id, snapshot)

    async def fail_stopped(self, id, worker_id, reason):
        """Operator attestation, not automatic proof that remote computation stopped."""
        async with self.pool.connection() as conn:
            row = await (await conn.execute('SELECT * FROM monitor_jobs WHERE id=%s FOR UPDATE', (id,))).fetchone()
            if row is None:
                raise JobMissing()
            # A lost HTTP response can be retried without adding another terminal event.
            audit = await (await conn.execute('SELECT * FROM monitor_job_recoveries WHERE job_id=%s', (id,))).fetchone()
            if audit and audit['worker_id'] == worker_id and audit['reason'] == reason:
                return row
            if row['state'] != 'running' or row['worker_id'] != worker_id:
                raise JobConflict('任務狀態或 Worker 已改變，請重新查詢')
            await conn.execute('INSERT INTO monitor_job_recoveries(job_id, worker_id, reason) VALUES (%s,%s,%s)',
                               (id, worker_id, reason))
            cursor = await conn.execute("UPDATE monitor_jobs SET state='failed', error=%s, "
                'finished_at=clock_timestamp() WHERE id=%s RETURNING *', ('人工復原：' + reason, id))
            return await cursor.fetchone()

    async def retry(self, id, key):
        async with self.pool.connection() as conn:
            row = await (await conn.execute('SELECT * FROM monitor_jobs WHERE id=%s FOR SHARE', (id,))).fetchone()
            if row is None:
                raise JobMissing()
            if row['state'] != 'failed':
                raise JobConflict('僅失敗任務可重新送件；執行中請先確認停止並標記失敗')
            return await self._submit(conn, row['payload'], key, retry_of=id)

    async def claim(self, worker_id):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('''
                WITH candidate AS (
                    SELECT id FROM monitor_jobs WHERE state='queued'
                    ORDER BY created_at, id FOR UPDATE SKIP LOCKED LIMIT 1
                )
                UPDATE monitor_jobs j SET state='running', worker_id=%s,
                    started_at=clock_timestamp()
                FROM candidate c WHERE j.id=c.id RETURNING j.*
                ''', (worker_id,))
            return await cursor.fetchone()

    async def finish(self, id, worker_id, *, result=None, error=None):
        if (result is None) == (error is None):
            raise ValueError('provide exactly one of result or error')
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                'UPDATE monitor_jobs SET state=%s, result=%s, error=%s, finished_at=clock_timestamp() '
                "WHERE id=%s AND state='running' AND worker_id=%s RETURNING id",
                ('failed' if error is not None else 'succeeded',
                 Jsonb(result) if result is not None else None, error, id, worker_id))
            if await cursor.fetchone() is None:
                raise JobConflict('任務已結束或不屬於此 Worker')
            if result is not None and result.get('type') == 'simulation_snapshot':
                await self._save_frame(conn, id, result)
