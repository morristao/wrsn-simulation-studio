#!/usr/bin/env python3
"""Apply local monitor PostgreSQL migrations. DATABASE_URL is required."""
import asyncio
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def main():
    from monitor.database import make_pool, migrate
    url = os.environ.get('DATABASE_URL')
    if not url:
        raise SystemExit('請設定 DATABASE_URL；參見 docs/postgresql_settings.md')
    pool = make_pool(url)
    try:
        await pool.open(wait=True, timeout=10)
        await migrate(pool)
        print('設定資料庫 migration 完成（schema version 4）')
    finally:
        await pool.close()


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    asyncio.run(main())
