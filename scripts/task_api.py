#!/usr/bin/env python3
"""Local task API. Requires DATABASE_URL and explicitly applied migrations."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from aiohttp import web
    from monitor.database import make_pool, SettingsRepository
    from monitor.jobs import JobsRepository
    from monitor.jobs_api import install_jobs_api
    from monitor.health import install_health_api
    from monitor.settings_api import install_settings_api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='容器內使用 0.0.0.0')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    url = os.environ.get('DATABASE_URL')
    if not url:
        parser.error('請設定 DATABASE_URL')
    if not 1 <= args.port <= 65535:
        parser.error('port 必須為 1..65535')
    pool = make_pool(url)
    app = web.Application(client_max_size=16 * 1024)
    install_settings_api(app, SettingsRepository(pool))
    install_jobs_api(app, JobsRepository(pool))

    install_health_api(app, pool)

    # Same assets are served directly for Python development and by NGINX in containers.
    for route, filename in [('/', 'platform.html'), ('/platform.js', 'platform.js'),
                            ('/viewer.js', 'viewer.js'), ('/settings.js', 'settings.js')]:
        async def asset(request, filename=filename):
            return web.FileResponse(Path(__file__).resolve().parents[1] / 'monitor' / filename)
        app.router.add_get(route, asset)

    async def lifecycle(app):
        try:
            await pool.open(wait=True, timeout=10)
            await SettingsRepository(pool).check_schema()
            yield
        finally:
            await pool.close()
    app.cleanup_ctx.append(lifecycle)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
