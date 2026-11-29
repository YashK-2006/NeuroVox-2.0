-- Ensure recovery and deletion operate on the bucket paired with this database.
BEGIN;
CREATE TABLE nv.storage_binding (
 singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),
 bucket text NOT NULL, aws_owner text NOT NULL, region text NOT NULL
);
GRANT SELECT ON nv.storage_binding TO nv_runtime;
COMMIT;
