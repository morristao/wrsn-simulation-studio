FROM python:3.12-slim AS service-deps
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-service.txt ./
RUN pip install -r requirements-service.txt
RUN useradd --create-home --uid 10001 wrsn
USER wrsn

FROM service-deps AS service
COPY monitor/ monitor/
COPY scripts/task_api.py scripts/init_monitor_db.py scripts/
COPY LICENSE ./
CMD ["python", "scripts/task_api.py", "--host", "0.0.0.0"]

FROM service AS events
USER root
COPY requirements-events.txt ./
RUN pip install -r requirements-events.txt
COPY scripts/task_events.py scripts/
USER wrsn
CMD ["python", "scripts/task_events.py", "producer"]

FROM service-deps AS worker-deps
USER root
COPY requirements.txt ./
# Frozen networks are used for inference during simulation; no online training.
# Keep large dependency layers before source COPY so code edits reuse this cache.
RUN pip install --index-url https://download.pytorch.org/whl/cpu --no-deps 'torch==2.15.0' \
    && pip install -r requirements.txt

FROM worker-deps AS worker
COPY monitor/ monitor/
COPY scripts/task_worker.py scripts/init_monitor_db.py scripts/
COPY lpbts/ lpbts/
COPY simulator/ simulator/
COPY checkpoints/lpbts_policy.pt checkpoints/lpbts_critic.pt checkpoints/SHA256SUMS checkpoints/
COPY LICENSE ./
USER wrsn
CMD ["python", "scripts/task_worker.py"]
