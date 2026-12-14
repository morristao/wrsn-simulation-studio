-- One immutable terminal event per job. Also covers direct SQL state transitions.
CREATE TABLE monitor_job_outbox (
    event_id UUID PRIMARY KEY REFERENCES monitor_jobs(id),
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    published_at TIMESTAMPTZ
);
CREATE INDEX monitor_job_outbox_pending ON monitor_job_outbox(created_at, event_id)
    WHERE published_at IS NULL;

CREATE FUNCTION monitor_terminal_event(job monitor_jobs) RETURNS JSONB
LANGUAGE sql STABLE AS $$
    SELECT jsonb_build_object('event_id', job.id, 'job_id', job.id,
        'type', 'job.completed', 'version', 1, 'state', job.state,
        'finished_at', job.finished_at)
$$;
CREATE FUNCTION monitor_jobs_emit_event() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.state IN ('succeeded', 'failed') THEN
        INSERT INTO monitor_job_outbox(event_id, payload)
        VALUES (NEW.id, monitor_terminal_event(NEW));
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER monitor_jobs_emit_event AFTER UPDATE ON monitor_jobs
FOR EACH ROW EXECUTE FUNCTION monitor_jobs_emit_event();
-- Historical terminal jobs are deliberately included in the same projection.
INSERT INTO monitor_job_outbox(event_id, payload)
SELECT id, monitor_terminal_event(j) FROM monitor_jobs j WHERE state IN ('succeeded','failed');

CREATE TABLE monitor_processed_job_events (
    event_id UUID PRIMARY KEY REFERENCES monitor_job_outbox(event_id),
    processed_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE monitor_job_statistics (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    succeeded BIGINT NOT NULL DEFAULT 0 CHECK (succeeded >= 0),
    failed BIGINT NOT NULL DEFAULT 0 CHECK (failed >= 0),
    updated_at TIMESTAMPTZ
);
INSERT INTO monitor_job_statistics(id) VALUES (1);
