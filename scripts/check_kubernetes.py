#!/usr/bin/env python3
"""Check the local lab. --exercise replaces API/DB Pods and rolls API forward/back.

Creates a short job and profile as persistence evidence. Never deletes PVCs.
Run with scripts/k8s_local.py port-forward in another terminal.
"""
import argparse
import concurrent.futures
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from k8s_local import kubectl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:18080')
    parser.add_argument('--exercise', action='store_true')
    parser.add_argument('--rollout-image', default='wrsn-service:k8s-v4')
    args = parser.parse_args()
    base = args.base_url.rstrip('/')

    def api(path, payload=None, key=None):
        headers = {'Origin': base, 'Content-Type': 'application/json'}
        if key:
            headers['Idempotency-Key'] = key
        request = Request(base + path, headers=headers,
                          data=None if payload is None else json.dumps(payload).encode())
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)

    def get(*cmd):
        return json.loads(kubectl(*cmd, '-o', 'json', capture_output=True).stdout)

    def wait_until(check, timeout=180):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if check():
                return
            time.sleep(0.5)
        raise RuntimeError('Timed out waiting for Kubernetes condition')

    def ready_pods(app):
        return [p for p in get('get', 'pods', '-l', 'app=' + app)['items']
                if not p['metadata'].get('deletionTimestamp') and
                any(c['type'] == 'Ready' and c['status'] == 'True'
                    for c in p.get('status', {}).get('conditions', []))]

    def replace(app, expected):
        before = ready_pods(app)
        assert len(before) == expected, (app, len(before))
        victim = before[0]['metadata']
        kubectl('delete', 'pod', victim['name'], '--wait=true', '--timeout=120s')
        wait_until(lambda: len(ready_pods(app)) == expected and
                   all(p['metadata']['uid'] != victim['uid'] for p in ready_pods(app)))
        return {'deleted': victim['name'], 'old_uid': victim['uid'],
                'ready_pods': [p['metadata']['name'] for p in ready_pods(app)]}

    with urlopen(base, timeout=10) as response:
        assert b'WRSN' in response.read()
    payload = dict(name='k8s-check-' + uuid4().hex[:12], seed=603,
                   horizon=1, edge_budget=8, interval=0.01)
    status, profile = api('/api/settings', payload)
    assert status == 201
    key = str(uuid4())
    status, job = api('/api/jobs', payload, key)
    assert status == 202
    assert api('/api/jobs', payload, key)[1]['id'] == job['id']
    finished = None

    def completed():
        nonlocal finished
        finished = api('/api/jobs/' + job['id'])[1]
        assert finished['state'] != 'failed', finished.get('error')
        return finished['state'] == 'succeeded'

    wait_until(completed, 120)
    assert finished['result']['status'] == 'completed'
    assert len(finished['result']['sensors']) == 250
    assert finished['result']['metadata']['scenario_sha256']
    report = {'check': 'passed', 'seed': 603, 'horizon': 1, 'edge_budget': 8,
              'profile_id': profile['id'], 'job_id': job['id'], 'exercise': args.exercise}

    def persistence():
        assert api('/api/settings/' + profile['id'])[1] == profile
        assert api('/api/jobs/' + job['id'])[1] == finished

    if args.exercise:
        deployment = get('get', 'deployment', 'api')
        original = deployment['spec']['template']
        original_revision = deployment['metadata']['annotations']['deployment.kubernetes.io/revision']
        original_image = original['spec']['containers'][0]['image']
        if original_image == args.rollout_image:
            raise ValueError('rollout image must differ from the current image')
        report['original_image_ids'] = sorted({p['status']['containerStatuses'][0]['imageID']
                                              for p in ready_pods('api')})
        # Sample real DB-backed traffic during API replacement + rollout + undo.
        stop = threading.Event()
        samples = []
        errors = []

        def traffic():
            while not stop.is_set():
                try:
                    api('/api/settings?limit=1')
                    samples.append(time.monotonic())
                except Exception as exc:
                    errors.append(type(exc).__name__ + ': ' + str(exc))
                stop.wait(0.1)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(traffic)
            try:
                report['api_replacement'] = replace('api', 2)
                # Update both regular and migration container versions atomically.
                kubectl('set', 'image', 'deployment/api', 'api=' + args.rollout_image,
                        'migrate=' + args.rollout_image)
                try:
                    kubectl('rollout', 'status', 'deployment/api', '--timeout=180s')
                    actual = get('get', 'deployment', 'api')['spec']['template']['spec']
                    assert actual['containers'][0]['image'] == args.rollout_image
                    assert all(p['spec']['containers'][0]['image'] == args.rollout_image
                               for p in ready_pods('api'))
                    persistence()
                    report['rollout_image'] = args.rollout_image
                    report['rollout_image_ids'] = sorted({p['status']['containerStatuses'][0]['imageID']
                                                         for p in ready_pods('api')})
                    assert set(report['original_image_ids']).isdisjoint(report['rollout_image_ids'])
                finally:
                    # Restore even when the proposed image never becomes ready.
                    kubectl('rollout', 'undo', 'deployment/api', '--to-revision=' + original_revision)
                    kubectl('rollout', 'status', 'deployment/api', '--timeout=180s')
                assert get('get', 'deployment', 'api')['spec']['template'] == original
                persistence()
                report['rollback_image'] = original_image
            finally:
                stop.set()
                future.result()
        report['api_traffic'] = {'successful': len(samples), 'errors': errors}
        assert samples and not errors, report['api_traffic']
        # Single DB has downtime during replacement; exclude from availability sampling.
        report['db_replacement'] = replace('postgres', 1)
        kubectl('rollout', 'status', 'deployment/api', '--timeout=180s')
        report['db_recovery_http_statuses'] = []

        def db_recovered():
            try:
                persistence()
                return True
            except HTTPError as exc:
                # Only the DB replacement phase permits temporary unavailability.
                # Equality assertion failures and other HTTP errors remain failures.
                if exc.code not in (502, 503, 504):
                    raise
                report['db_recovery_http_statuses'].append(exc.code)
                return False

        started = time.monotonic()
        wait_until(db_recovered, 60)
        report['db_recovery_wait_seconds'] = round(time.monotonic() - started, 3)
        report['persistence_after_db_replacement'] = True
        kubectl('rollout', 'status', 'deployment/worker', '--timeout=180s')
        status, recovery_job = api('/api/jobs', payload, str(uuid4()))
        assert status == 202

        def worker_recovered():
            row = api('/api/jobs/' + recovery_job['id'])[1]
            assert row['state'] != 'failed', row.get('error')
            if row['state'] != 'succeeded':
                return False
            assert row['result']['status'] == 'completed'
            assert len(row['result']['sensors']) == 250
            return True

        wait_until(worker_recovered, 120)
        report['job_after_db_replacement'] = recovery_job['id']
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
