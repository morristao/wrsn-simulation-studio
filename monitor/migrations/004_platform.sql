-- Sampled display frames are separate from immutable job input and terminal state.
CREATE TABLE monitor_job_frames (
    job_id UUID NOT NULL REFERENCES monitor_jobs(id),
    seq BIGINT NOT NULL CHECK (seq >= 0),
    snapshot JSONB NOT NULL CHECK (jsonb_typeof(snapshot) = 'object'),
    PRIMARY KEY (job_id, seq)
);
ALTER TABLE monitor_jobs ADD COLUMN retry_of UUID REFERENCES monitor_jobs(id);
CREATE TABLE monitor_job_recoveries (
    job_id UUID PRIMARY KEY REFERENCES monitor_jobs(id),
    worker_id UUID NOT NULL,
    reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 2000),
    confirmed_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE OR REPLACE FUNCTION monitor_jobs_transition() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.id IS DISTINCT FROM OLD.id OR NEW.payload IS DISTINCT FROM OLD.payload
       OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
       OR NEW.created_at IS DISTINCT FROM OLD.created_at
       OR NEW.retry_of IS DISTINCT FROM OLD.retry_of THEN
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
