-- Run once as the database owner in a dedicated PostgreSQL database.
BEGIN;
CREATE ROLE nv_runtime LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
CREATE SCHEMA nv;
REVOKE ALL ON SCHEMA nv FROM PUBLIC;
CREATE TABLE nv.policy (
 digest text PRIMARY KEY, version text UNIQUE NOT NULL, effective date NOT NULL,
 terms text NOT NULL, privacy text NOT NULL, current boolean NOT NULL DEFAULT false);
CREATE UNIQUE INDEX one_current_policy ON nv.policy(current) WHERE current;
CREATE TABLE nv.account (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), issuer text NOT NULL, subject text NOT NULL,
 email text NOT NULL, display_name text NOT NULL CHECK(length(display_name) BETWEEN 1 AND 120),
 active boolean NOT NULL DEFAULT true, created timestamptz NOT NULL DEFAULT now(),
 updated timestamptz NOT NULL DEFAULT now(), UNIQUE(issuer,subject));
CREATE TABLE nv.admin (account_id uuid PRIMARY KEY REFERENCES nv.account(id));
CREATE TABLE nv.acceptance (
 account_id uuid REFERENCES nv.account(id), policy text REFERENCES nv.policy(digest),
 accepted timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(account_id,policy));
CREATE TABLE nv.recording (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), owner uuid NOT NULL REFERENCES nv.account(id),
 operation uuid NOT NULL, title text NOT NULL CHECK(length(title) BETWEEN 1 AND 160),
 source text NOT NULL CHECK(source IN ('microphone','upload')), saved timestamptz NOT NULL DEFAULT now(),
 analyzed timestamptz NOT NULL, updated timestamptz NOT NULL DEFAULT now(),
 duration double precision NOT NULL CHECK(duration>0), rate integer NOT NULL CHECK(rate BETWEEN 8000 AND 96000),
 sha text NOT NULL CHECK(length(sha)=64), bytes integer NOT NULL CHECK(bytes BETWEEN 1 AND 41943040),
 object_key uuid NOT NULL UNIQUE DEFAULT gen_random_uuid(), consent text NOT NULL REFERENCES nv.policy(digest),
 quality text NOT NULL CHECK(quality IN ('complete','retake','processing_error')),
 state text NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','ready','deleting')),
 UNIQUE(owner,operation));
CREATE TABLE nv.withdrawn (owner uuid NOT NULL, operation uuid NOT NULL, PRIMARY KEY(owner,operation));
CREATE INDEX history ON nv.recording(owner,saved DESC,id) WHERE state='ready';
CREATE TABLE nv.analysis (recording uuid PRIMARY KEY REFERENCES nv.recording(id) ON DELETE CASCADE, snapshot jsonb NOT NULL);
-- Keep access history when the source recording is removed.
CREATE TABLE nv.access_event (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), actor uuid NOT NULL REFERENCES nv.account(id),
 recording uuid NOT NULL, kind text NOT NULL, outcome text NOT NULL, occurred timestamptz NOT NULL DEFAULT now());
GRANT USAGE ON SCHEMA nv TO nv_runtime;
GRANT SELECT ON ALL TABLES IN SCHEMA nv TO nv_runtime;
REVOKE SELECT ON nv.access_event FROM nv_runtime;
GRANT INSERT(issuer,subject,email,display_name), UPDATE(display_name,updated) ON nv.account TO nv_runtime;
GRANT INSERT(account_id,policy) ON nv.acceptance TO nv_runtime;
GRANT INSERT(owner,operation,title,source,analyzed,duration,rate,sha,bytes,consent,quality),
 UPDATE(title,state,updated), DELETE ON nv.recording TO nv_runtime;
GRANT INSERT(owner,operation) ON nv.withdrawn TO nv_runtime;
GRANT INSERT(recording,snapshot) ON nv.analysis TO nv_runtime;
GRANT INSERT(actor,recording,kind,outcome) ON nv.access_event TO nv_runtime;
COMMIT;
