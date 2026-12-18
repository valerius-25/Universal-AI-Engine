CREATE EXTENSION IF NOT EXISTS vector;

-- Create a non-superuser application role (`NOBYPASSRLS`) so PostgreSQL Row-Level Security
-- is strictly enforced at the database engine level (superusers bypass RLS by design).
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'agent_app') THEN
        CREATE ROLE agent_app LOGIN PASSWORD 'agent_app' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
    END IF;
END
$$;

GRANT USAGE, CREATE ON SCHEMA public TO agent_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO agent_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO agent_app;
