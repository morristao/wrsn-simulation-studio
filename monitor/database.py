"""PostgreSQL persistence. Each operation commits or rolls back as one transaction."""
from pathlib import Path
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import AsyncConnectionPool

from monitor.settings import FIELDS


class SettingsConflict(Exception):
    pass


class SettingsMissing(Exception):
    pass


def make_pool(url):
    options = conninfo_to_dict(url).get('options', '') + ' -c statement_timeout=5000'
    return AsyncConnectionPool(url, open=False, min_size=1, max_size=4,
                               timeout=5, kwargs={'row_factory': dict_row, 'connect_timeout': 5,
                                                 'options': options})


async def migrate(pool):
    """Versioned, transactional migration; a lock serializes concurrent initializers."""
    async with pool.connection() as conn:
        await conn.execute('SELECT pg_advisory_xact_lock(87650301)')
        await conn.execute('CREATE TABLE IF NOT EXISTS monitor_schema_migrations '
                           '(version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)')
        for path in sorted(Path(__file__).with_name('migrations').glob('*.sql')):
            version = int(path.name.split('_')[0])
            cursor = await conn.execute('SELECT version FROM monitor_schema_migrations WHERE version=%s', (version,))
            if await cursor.fetchone() is None:
                await conn.execute(path.read_text())
                await conn.execute('INSERT INTO monitor_schema_migrations(version) VALUES (%s)', (version,))


class SettingsRepository:
    def __init__(self, pool):
        self.pool = pool

    async def check_schema(self):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('SELECT version FROM monitor_schema_migrations ORDER BY version')
            if [r['version'] for r in await cursor.fetchall()] != [1, 2, 3, 4]:
                raise RuntimeError('設定資料庫版本不符，請執行 scripts/init_monitor_db.py')

    async def list(self, limit=50, offset=0):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('SELECT * FROM monitor_settings ORDER BY created_at DESC, id LIMIT %s OFFSET %s',
                                        (limit, offset))
            return await cursor.fetchall()

    async def get(self, id):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('SELECT * FROM monitor_settings WHERE id=%s', (id,))
            row = await cursor.fetchone()
            if row is None:
                raise SettingsMissing()
            return row

    async def create(self, data):
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                'INSERT INTO monitor_settings(id, name, description, seed, horizon, edge_budget, interval) '
                'VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *',
                (uuid4(), *(data[key] for key in FIELDS)))
            return await cursor.fetchone()

    async def replace(self, id, data):
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                'UPDATE monitor_settings SET name=%s, description=%s, seed=%s, horizon=%s, '
                'edge_budget=%s, interval=%s, version=version+1, updated_at=clock_timestamp() '
                'WHERE id=%s AND version=%s RETURNING *',
                (*(data[key] for key in FIELDS), id, data['version']))
            row = await cursor.fetchone()
            if row is None:
                await self._missing_or_conflict(conn, id)
            return row

    async def delete(self, id, version):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('DELETE FROM monitor_settings WHERE id=%s AND version=%s RETURNING id',
                                        (id, version))
            if await cursor.fetchone() is None:
                await self._missing_or_conflict(conn, id)

    @staticmethod
    async def _missing_or_conflict(conn, id):
        cursor = await conn.execute('SELECT id FROM monitor_settings WHERE id=%s', (id,))
        if await cursor.fetchone() is None:
            raise SettingsMissing()
        raise SettingsConflict()
