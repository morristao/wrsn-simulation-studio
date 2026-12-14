"""Same-origin HTTP + WebSocket transport, one observed run per server, optional settings CRUD."""
import asyncio
import contextlib
import json
import queue
from pathlib import Path

from aiohttp import WSMsgType, web


class SnapshotStore:
    def __init__(self, run_id):
        self.latest = {"schema_version": 1, "type": "simulation_snapshot",
                       "run_id": run_id, "seq": 0, "status": "starting",
                       "sim_time": 0, "sensors": [], "chargers": [], "alive_count": 0}

    def accept(self, message):
        if message["run_id"] != self.latest["run_id"]:
            return
        if message["seq"] > self.latest["seq"]:
            self.latest = message


async def pump(outbox, store, process):
    """Drain IPC independently of clients. Retain the final snapshot for reconnects."""
    while True:
        try:
            while True:
                store.accept(outbox.get_nowait())
        except queue.Empty:
            pass
        if process.exitcode is not None and store.latest["status"] not in ("completed", "failed"):
            # Child queue feeder is flushed before a normal process exit.
            store.accept({**store.latest, "seq": store.latest["seq"] + 1,
                          "status": "failed", "error": "模擬程序意外結束，exitcode=" + str(process.exitcode)})
        await asyncio.sleep(0.05)


def create_app(store, settings_repository=None):
    clients = set()
    app = web.Application(client_max_size=16 * 1024)
    if settings_repository is not None:
        from monitor.settings_api import install_settings_api
        install_settings_api(app, settings_repository)
    else:
        async def unavailable(request):
            return web.json_response({'error': '尚未啟用 PostgreSQL；請設定 DATABASE_URL 並重新啟動'}, status=503)
        app.router.add_route('*', '/api/settings', unavailable)
        app.router.add_route('*', '/api/settings/{id}', unavailable)

    async def index(request):
        return web.FileResponse(Path(__file__).with_name("index.html"))

    async def settings_script(request):
        return web.FileResponse(Path(__file__).with_name('settings.js'))

    async def health(request):
        return web.json_response({"run_id": store.latest["run_id"],
                                  "status": store.latest["status"], "seq": store.latest["seq"]})

    async def websocket(request):
        # Browsers must use the same origin; non-browser local clients may omit Origin.
        origin = request.headers.get("Origin")
        if origin is not None and origin != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden(text="Same-origin WebSocket required")
        requested_run = request.query.get("run_id")
        if requested_run is not None and requested_run != store.latest["run_id"]:
            raise web.HTTPNotFound(text="Unknown run_id")
        ws = web.WebSocketResponse(heartbeat=15, max_msg_size=4096)
        await ws.prepare(request)
        clients.add(ws)

        async def send_latest():
            seq = -1
            while not ws.closed:
                message = store.latest
                if message["seq"] != seq:
                    try:
                        await asyncio.wait_for(ws.send_str(json.dumps(message, allow_nan=False)), timeout=3)
                    except (asyncio.TimeoutError, ConnectionError):
                        await ws.close(code=1001, message=b"Slow or disconnected client")
                        return
                    seq = message["seq"]
                await asyncio.sleep(0.1)

        sender = asyncio.create_task(send_latest())
        try:
            async for message in ws:
                if message.type in (WSMsgType.TEXT, WSMsgType.BINARY):
                    await ws.close(code=1008, message=b"Read-only monitor")
                    break
        finally:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                await sender
            clients.discard(ws)
        return ws

    async def shutdown(app):
        await asyncio.gather(*(ws.close(code=1001, message=b"Server shutdown") for ws in list(clients)))

    app.router.add_get("/", index)
    app.router.add_get("/settings.js", settings_script)
    app.router.add_get("/health", health)
    app.router.add_get("/ws", websocket)
    app.on_shutdown.append(shutdown)
    return app
