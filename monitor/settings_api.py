"""Local REST boundary: validate input, enforce origin, map persistence errors."""
import json
from datetime import datetime
from uuid import UUID

from aiohttp import web
from psycopg import Error, IntegrityError
from psycopg.errors import UniqueViolation
from psycopg_pool import PoolClosed, PoolTimeout

from monitor.database import SettingsConflict, SettingsMissing
from monitor.settings import validate_settings


def response(data, *, status=200, headers=None):
    def encode(value):
        if isinstance(value, (UUID, datetime)):
            return value.isoformat() if isinstance(value, datetime) else str(value)
        raise TypeError(type(value).__name__)
    return web.Response(text=json.dumps(data, default=encode, allow_nan=False),
                        content_type='application/json', status=status, headers=headers)


def install_settings_api(app, repository):
    @web.middleware
    async def guard(request, handler):
        if not request.path.startswith('/api/settings'):
            return await handler(request)
        origin = request.headers.get('Origin')
        if origin is not None and origin != f'{request.scheme}://{request.host}':
            return response({'error': '僅允許同源設定請求'}, status=403)
        if request.headers.get('Sec-Fetch-Site') == 'cross-site':
            return response({'error': '僅允許同源設定請求'}, status=403)
        if repository is None:
            return response({'error': '尚未啟用 PostgreSQL；請設定 DATABASE_URL 並重新啟動'}, status=503)
        try:
            return await handler(request)
        except (ValueError, OverflowError):
            return response({'error': '輸入格式、範圍或識別碼不正確'}, status=400)
        except SettingsMissing:
            return response({'error': '找不到此設定'}, status=404)
        except SettingsConflict:
            return response({'error': '設定已被修改，請重新讀取後再操作'}, status=409)
        except UniqueViolation:
            return response({'error': '設定名稱已存在'}, status=409)
        except IntegrityError:
            return response({'error': '設定不符合資料庫限制'}, status=400)
        except (Error, PoolTimeout, PoolClosed):
            return response({'error': '設定資料庫暫時無法使用'}, status=503)

    app.middlewares.append(guard)

    async def body(request):
        if request.content_type != 'application/json':
            raise web.HTTPUnsupportedMediaType(text='需要 application/json')
        return await request.json()

    async def listing(request):
        limit, offset = int(request.query.get('limit', 50)), int(request.query.get('offset', 0))
        if not 1 <= limit <= 100 or offset < 0 or offset > 2147483647:
            raise ValueError()
        return response({'items': await repository.list(limit, offset), 'limit': limit, 'offset': offset})

    async def create(request):
        data = validate_settings(await body(request))
        row = await repository.create(data)
        return response(row, status=201, headers={'Location': '/api/settings/' + str(row['id'])})

    async def get(request):
        return response(await repository.get(UUID(request.match_info['id'])))

    async def replace(request):
        data = validate_settings(await body(request), update=True)
        return response(await repository.replace(UUID(request.match_info['id']), data))

    async def delete(request):
        version = int(request.query.get('version', '0'))
        if not 1 <= version <= 2147483647:
            raise ValueError()
        await repository.delete(UUID(request.match_info['id']), version)
        return web.Response(status=204)

    app.router.add_get('/api/settings', listing)
    app.router.add_post('/api/settings', create)
    app.router.add_get('/api/settings/{id}', get)
    app.router.add_put('/api/settings/{id}', replace)
    app.router.add_delete('/api/settings/{id}', delete)
