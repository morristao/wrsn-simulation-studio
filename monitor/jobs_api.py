"""HTTP accepts durable jobs; it never executes simulations."""
from uuid import UUID

from aiohttp import web
from psycopg import Error
from psycopg_pool import PoolClosed, PoolTimeout

from monitor.jobs import JobConflict, JobMissing
from monitor.settings import validate_settings
from monitor.settings_api import response


def install_jobs_api(app, repository):
    def idempotency_key(request, *, required=False):
        key = request.headers.get('Idempotency-Key')
        if (required and key is None) or (key is not None and (not key.strip() or len(key) > 200)):
            raise ValueError()
        return key

    @web.middleware
    async def guard(request, handler):
        if not (request.path == '/api/jobs' or request.path.startswith('/api/jobs/')):
            return await handler(request)
        origin = request.headers.get('Origin')
        if (origin is not None and origin != f'{request.scheme}://{request.host}') or request.headers.get('Sec-Fetch-Site') == 'cross-site':
            return response({'error': '僅允許同源任務請求'}, status=403)
        try:
            return await handler(request)
        except (ValueError, OverflowError):
            return response({'error': '任務輸入格式或範圍不正確'}, status=400)
        except JobMissing:
            return response({'error': '找不到此任務'}, status=404)
        except JobConflict as exc:
            return response({'error': str(exc)}, status=409)
        except (Error, PoolClosed, PoolTimeout):
            return response({'error': '任務資料庫暫時無法使用'}, status=503)
    app.middlewares.append(guard)

    async def submit(request):
        if request.content_type != 'application/json':
            raise web.HTTPUnsupportedMediaType(text='需要 application/json')
        payload = validate_settings(await request.json())
        key = idempotency_key(request)
        row = await repository.submit(payload, key)
        location = '/api/jobs/' + str(row['id'])
        return response(row, status=202, headers={'Location': location})

    async def statistics(request):
        from monitor.job_events import JobEventsRepository
        return response(await JobEventsRepository(repository.pool).statistics())

    async def get(request):
        return response(await repository.get(UUID(request.match_info['id'])))

    async def frames(request):
        after = int(request.query.get('after_seq', -1))
        limit = int(request.query.get('limit', 300))
        if not -1 <= after <= 9223372036854775807 or not 1 <= limit <= 300:
            raise ValueError()
        return response({'items': await repository.frames(UUID(request.match_info['id']), after, limit)})

    async def fail_stopped(request):
        if request.content_type != 'application/json':
            raise web.HTTPUnsupportedMediaType(text='需要 application/json')
        data = await request.json()
        if (not isinstance(data, dict) or set(data) != {'worker_id', 'confirmed_stopped', 'reason'}
                or data['confirmed_stopped'] is not True or not isinstance(data['reason'], str)
                or not isinstance(data['worker_id'], str)
                or not 1 <= len(data['reason'].strip()) <= 2000):
            raise ValueError()
        return response(await repository.fail_stopped(UUID(request.match_info['id']),
            UUID(data['worker_id']), data['reason'].strip()))

    async def retry(request):
        row = await repository.retry(UUID(request.match_info['id']), idempotency_key(request, required=True))
        return response(row, status=202, headers={'Location': '/api/jobs/' + str(row['id'])})

    async def listing(request):
        limit, offset = int(request.query.get('limit', 50)), int(request.query.get('offset', 0))
        stalled = request.query.get('stalled_after_seconds')
        stalled = int(stalled) if stalled is not None else None
        if (not 1 <= limit <= 100 or not 0 <= offset <= 2147483647
                or (stalled is not None and not 1 <= stalled <= 2147483647)):
            raise ValueError()
        return response({'items': await repository.list(limit, offset, stalled), 'limit': limit, 'offset': offset})

    app.router.add_post('/api/jobs', submit)
    app.router.add_get('/api/jobs', listing)
    app.router.add_get('/api/jobs/statistics', statistics)
    app.router.add_get('/api/jobs/{id}/frames', frames)
    app.router.add_post('/api/jobs/{id}/fail-stopped', fail_stopped)
    app.router.add_post('/api/jobs/{id}/retry', retry)
    app.router.add_get('/api/jobs/{id}', get)
