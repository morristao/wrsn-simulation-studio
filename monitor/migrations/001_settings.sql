CREATE TABLE monitor_settings (
    id UUID PRIMARY KEY,
    name VARCHAR(100) NOT NULL UNIQUE CHECK (length(btrim(name)) > 0),
    description VARCHAR(2000) NOT NULL DEFAULT '',
    seed BIGINT NOT NULL CHECK (seed BETWEEN 0 AND 4294967295),
    horizon DOUBLE PRECISION NOT NULL CHECK (horizon > 0 AND horizon < 'Infinity'::float8),
    edge_budget INTEGER NOT NULL CHECK (edge_budget > 0),
    interval DOUBLE PRECISION NOT NULL CHECK (interval > 0 AND interval < 'Infinity'::float8),
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
