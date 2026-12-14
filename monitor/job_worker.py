"""Independent consumer; one spawned simulation at a time, no DB lock during CPU work."""
import asyncio
import contextlib
import multiprocessing as mp
import queue
import time

from monitor.worker import run_worker


async def execute_simulation(job, report=None):
    ctx = mp.get_context('spawn')
    outbox = ctx.Queue(maxsize=1)
    options = {**job['payload'], 'run_id': str(job['id'])}
    process = ctx.Process(target=run_worker, args=(outbox, options))
    process.start()
    last_report = 0.0

    async def report_message(message):
        nonlocal last_report
        if message and report and (time.monotonic() - last_report >= 1 or message['status'] in ('completed', 'failed')):
            await report(message)
            last_report = time.monotonic()

    try:
        while True:
            try:
                message = outbox.get_nowait()
            except queue.Empty:
                message = None
            await report_message(message)
            if message and message['status'] in ('completed', 'failed'):
                if message['status'] == 'failed':
                    raise RuntimeError(message.get('error', '模擬失敗'))
                return message
            if process.exitcode is not None:
                # Normal process exit flushes its queue feeder. One final drain avoids
                # mistaking a final message arriving after the first poll for a crash.
                try:
                    message = outbox.get_nowait()
                except queue.Empty:
                    message = None
                await report_message(message)
                if message and message['status'] == 'completed':
                    return message
                raise RuntimeError((message or {}).get('error', f'模擬程序意外結束：{process.exitcode}'))
            await asyncio.sleep(0.05)
    finally:
        # Stop the old computation before recording failure / releasing this Worker.
        if process.is_alive():
            process.terminate()
        await asyncio.to_thread(process.join, 3)
        if process.is_alive():
            process.kill()
            await asyncio.to_thread(process.join)
        outbox.close()
        outbox.cancel_join_thread()


async def work_once(repository, worker_id, executor=execute_simulation):
    job = await repository.claim(worker_id)  # committed before executor starts
    if job is None:
        return False
    try:
        if executor is execute_simulation:
            result = await executor(job, lambda frame: repository.record_snapshot(job['id'], worker_id, frame))
        else:
            result = await executor(job)
    except asyncio.CancelledError:
        # executor's cleanup has stopped its child before this update.
        with contextlib.suppress(Exception):
            await repository.finish(job['id'], worker_id, error='Worker 已停止')
        raise
    except Exception as exc:
        await repository.finish(job['id'], worker_id, error=f'{type(exc).__name__}: {exc}'[:4000])
    else:
        await repository.finish(job['id'], worker_id, result=result)
    return True
