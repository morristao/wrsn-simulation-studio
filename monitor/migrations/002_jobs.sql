CREATE TABLE monitor_jobs (
    id UUID PRIMARY KEY,
    idempotency_key VARCHAR(200) UNIQUE,
    payload JSONB NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    state TEXT NOT NULL DEFAULT 'queued' CHECK (state IN ('queued', 'running', 'succeeded', 'failed')),
    worker_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    result JSONB,
    error TEXT,
    CHECK (
        (state = 'queued' AND worker_id IS NULL AND started_at IS NULL AND finished_at IS NULL AND result IS NULL AND error IS NULL)
        OR (state = 'running' AND worker_id IS NOT NULL AND started_at IS NOT NULL AND finished_at IS NULL AND result IS NULL AND error IS NULL)
        OR (state = 'succeeded' AND worker_id IS NOT NULL AND started_at IS NOT NULL AND finished_at IS NOT NULL AND result IS NOT NULL AND error IS NULL)
        OR (state = 'failed' AND worker_id IS NOT NULL AND started_at IS NOT NULL AND finished_at IS NOT NULL AND result IS NULL AND error IS NOT NULL)
    )
);
CREATE INDEX monitor_jobs_queued ON monitor_jobs(created_at, id) WHERE state = 'queued';

-- Protect state transitions even when another SQL client writes to this table.
CREATE FUNCTION monitor_jobs_transition() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.id IS DISTINCT FROM OLD.id OR NEW.payload IS DISTINCT FROM OLD.payload
       OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'job identity and payload are immutable' USING ERRCODE = '23514';
    END IF;
    IF NOT ((OLD.state = 'queued' AND NEW.state = 'running')
        OR (OLD.state = 'running' AND NEW.state IN ('succeeded', 'failed')
            AND NEW.worker_id = OLD.worker_id AND NEW.started_at = OLD.started_at)) THEN
        RAISE EXCEPTION 'invalid job state transition' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER monitor_jobs_transition BEFORE UPDATE ON monitor_jobs
FOR EACH ROW EXECUTE FUNCTION monitor_jobs_transition();
