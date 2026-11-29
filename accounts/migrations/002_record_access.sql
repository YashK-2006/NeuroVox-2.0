-- Apply after 001 as the same database owner. Only the trusted Python server
-- sets the transaction-local identity. No end user receives SQL credentials.
BEGIN;
CREATE FUNCTION nv.me() RETURNS uuid LANGUAGE sql STABLE SECURITY DEFINER
SET search_path=pg_catalog AS $$
 SELECT id FROM nv.account WHERE active AND issuer=current_setting('nv.issuer',true)
 AND subject=current_setting('nv.subject',true)
$$;
CREATE FUNCTION nv.is_admin() RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER
SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM nv.admin WHERE account_id=nv.me())
$$;
REVOKE ALL ON FUNCTION nv.me(),nv.is_admin() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.me(),nv.is_admin() TO nv_runtime;
ALTER TABLE nv.account ENABLE ROW LEVEL SECURITY;
CREATE POLICY profile_read ON nv.account FOR SELECT TO nv_runtime USING (
 (issuer=current_setting('nv.issuer',true) AND subject=current_setting('nv.subject',true)) OR nv.is_admin());
CREATE POLICY signup ON nv.account FOR INSERT TO nv_runtime WITH CHECK (
 issuer=current_setting('nv.issuer',true) AND subject=current_setting('nv.subject',true));
CREATE POLICY own_profile ON nv.account FOR UPDATE TO nv_runtime USING (id=nv.me());
ALTER TABLE nv.admin ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_role ON nv.admin FOR SELECT TO nv_runtime USING (account_id=nv.me());
ALTER TABLE nv.acceptance ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_acceptance ON nv.acceptance FOR SELECT TO nv_runtime USING (account_id=nv.me());
CREATE POLICY accept_current ON nv.acceptance FOR INSERT TO nv_runtime WITH CHECK
 (account_id=nv.me() AND EXISTS(SELECT FROM nv.policy p WHERE p.digest=policy AND current AND effective<=CURRENT_DATE));
ALTER TABLE nv.recording ENABLE ROW LEVEL SECURITY;
CREATE POLICY read_take ON nv.recording FOR SELECT TO nv_runtime USING
 (owner=nv.me() OR (state='ready' AND nv.is_admin()));
CREATE POLICY new_take ON nv.recording FOR INSERT TO nv_runtime WITH CHECK
 (owner=nv.me() AND state='pending' AND EXISTS(SELECT FROM nv.acceptance a JOIN nv.policy p
 ON p.digest=a.policy WHERE a.account_id=owner AND a.policy=consent AND p.current AND p.effective<=CURRENT_DATE));
CREATE POLICY edit_take ON nv.recording FOR UPDATE TO nv_runtime USING (owner=nv.me());
CREATE POLICY remove_take ON nv.recording FOR DELETE TO nv_runtime USING (owner=nv.me() AND state='deleting');
ALTER TABLE nv.analysis ENABLE ROW LEVEL SECURITY;
CREATE POLICY view_results ON nv.analysis FOR SELECT TO nv_runtime USING
 (EXISTS(SELECT FROM nv.recording r WHERE r.id=recording));
CREATE POLICY save_results ON nv.analysis FOR INSERT TO nv_runtime WITH CHECK
 (EXISTS(SELECT FROM nv.recording r WHERE r.id=recording AND r.owner=nv.me() AND r.state='pending'));
ALTER TABLE nv.withdrawn ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_withdrawn ON nv.withdrawn TO nv_runtime USING (owner=nv.me()) WITH CHECK(owner=nv.me());
ALTER TABLE nv.access_event ENABLE ROW LEVEL SECURITY;
CREATE POLICY record_access ON nv.access_event FOR INSERT TO nv_runtime WITH CHECK (actor=nv.me());
COMMIT;
