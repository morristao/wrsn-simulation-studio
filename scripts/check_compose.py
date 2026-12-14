#!/usr/bin/env python3
"""Check a running local stack; --recreate also replaces containers, preserving data.

Creates one uniquely named profile and one short simulation job; leaves them as
persistence evidence. Never removes volumes. Run from the repository root.
"""
import argparse
import json
import subprocess
import time
from urllib.request import Request, urlopen
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080')
    parser.add_argument('--recreate', action='store_true')
    args = parser.parse_args()
    base = args.base_url.rstrip('/')

    def request(path, payload=None, key=None):
        headers = {'Origin': base}
        if payload is not None:
            headers['Content-Type'] = 'application/json'
        if key:
            headers['Idempotency-Key'] = key
        req = Request(base + path, data=None if payload is None else json.dumps(payload).encode(), headers=headers)
        with urlopen(req, timeout=10) as response:
            return response.status, json.load(response)

    with urlopen(base, timeout=10) as response:
        assert b'WRSN' in response.read()
    payload = dict(name='compose-check-' + uuid4().hex[:12], horizon=1, edge_budget=8, interval=0.01)
    status, profile = request('/api/settings', payload)
    assert status == 201
    key = str(uuid4())
    status, job = request('/api/jobs', payload, key)
    assert status == 202
    assert request('/api/jobs', payload, key)[1]['id'] == job['id']
    deadline = time.monotonic() + 120
    while True:
        _, finished = request('/api/jobs/' + job['id'])
        assert finished['state'] != 'failed', finished.get('error')
        if finished['state'] == 'succeeded':
            break
        assert time.monotonic() < deadline, 'Worker timed out'
        time.sleep(0.5)
    result = finished['result']
    assert result['status'] == 'completed'
    assert len(result['sensors']) == 250
    assert result['metadata']['scenario_sha256']
    if args.recreate:
        subprocess.run(['docker', 'compose', 'up', '-d', '--force-recreate', '--wait', '--wait-timeout', '120'], check=True)
        assert request('/api/settings/' + profile['id'])[1] == profile
        assert request('/api/jobs/' + job['id'])[1] == finished
    print(json.dumps({'check': 'passed', 'recreated': args.recreate,
                      'profile_id': profile['id'], 'job_id': job['id']}, indent=2))


if __name__ == '__main__':
    main()
