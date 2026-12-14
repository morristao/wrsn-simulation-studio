#!/usr/bin/env python3
"""Build and deploy the isolated wrsn-local kind lab; never deletes storage."""
import argparse
import base64
import json
from pathlib import Path
import secrets
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / '.k8s-local'
KUBECONFIG = STATE / 'kubeconfig'
CONTEXT = 'kind-wrsn-local'
NAMESPACE = 'wrsn-local'


def kubectl(*args, **kwargs):
    return subprocess.run(['kubectl', '--kubeconfig', str(KUBECONFIG), '--context', CONTEXT,
                           '-n', NAMESPACE, *args], check=True, text=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['up', 'demo-image', 'port-forward'])
    parser.add_argument('--kind', default='kind', help='kind executable path')
    args = parser.parse_args()
    STATE.mkdir(mode=0o700, exist_ok=True)
    STATE.chmod(0o700)

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=ROOT)

    if args.action == 'port-forward':
        kubectl('port-forward', '--address=127.0.0.1', 'service/frontend', '18080:80')
        return
    if args.action == 'demo-image':
        # Different image config/digest with identical application code: packaging demo.
        run('docker', 'build', '--label', 'org.opencontainers.image.version=k8s-v2',
            '--target', 'service', '-t', 'wrsn-service:k8s-v4', '-f', 'docker/Dockerfile', '.')
        run(args.kind, 'load', 'docker-image', '--name', 'wrsn-local', 'wrsn-service:k8s-v4')
        return

    clusters = subprocess.check_output([args.kind, 'get', 'clusters'], text=True).splitlines()
    if 'wrsn-local' not in clusters:
        run(args.kind, 'create', 'cluster', '--name', 'wrsn-local', '--image',
            'kindest/node:v1.32.2', '--kubeconfig', str(KUBECONFIG), '--wait', '120s')
    else:
        run(args.kind, 'export', 'kubeconfig', '--name', 'wrsn-local', '--kubeconfig', str(KUBECONFIG))
    KUBECONFIG.chmod(0o600)
    run('docker', 'build', '--target', 'service', '-t', 'wrsn-service:k8s-v3', '-f', 'docker/Dockerfile', '.')
    run('docker', 'build', '--target', 'worker', '-t', 'wrsn-worker:k8s-v3', '-f', 'docker/Dockerfile', '.')
    run('docker', 'build', '-t', 'wrsn-frontend:k8s-v3', '-f', 'docker/frontend/Dockerfile', '.')
    run(args.kind, 'load', 'docker-image', '--name', 'wrsn-local',
        'wrsn-service:k8s-v3', 'wrsn-worker:k8s-v3', 'wrsn-frontend:k8s-v3')
    kubectl('apply', '-f', str(ROOT / 'k8s/namespace.yaml'))
    found = kubectl('get', 'secret', 'db-secret', '--ignore-not-found', '-o', 'name', capture_output=True)
    if not found.stdout.strip():
        # Send generated credentials through stdin, never argv, logs, Git or Compose .env.
        secret = {'apiVersion': 'v1', 'kind': 'Secret',
                  'metadata': {'name': 'db-secret', 'namespace': NAMESPACE},
                  'type': 'Opaque', 'data': {
                      'password': base64.b64encode(secrets.token_urlsafe(32).encode()).decode()}}
        kubectl('create', '-f', '-', input=json.dumps(secret))
    kubectl('apply', '-k', str(ROOT / 'k8s'))
    for name in ('postgres', 'api', 'worker', 'frontend'):
        kubectl('rollout', 'status', 'deployment/' + name, '--timeout=240s')
    print('Ready. Run: python3 scripts/k8s_local.py port-forward')


if __name__ == '__main__':
    main()
