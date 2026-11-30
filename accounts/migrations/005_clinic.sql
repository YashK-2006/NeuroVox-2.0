BEGIN;
CREATE FUNCTION nv.consented() RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM nv.acceptance a JOIN nv.policy p ON p.digest=a.policy WHERE a.account_id=nv.me() AND p.current AND p.effective<=CURRENT_DATE)
$$;
CREATE TABLE nv.patient (
 account_id uuid PRIMARY KEY REFERENCES nv.account, full_name text NOT NULL CHECK(length(full_name) BETWEEN 1 AND 120),
 age smallint CHECK(age BETWEEN 18 AND 120), gender text NOT NULL, language text NOT NULL,
 medical jsonb NOT NULL CHECK(jsonb_typeof(medical)='object'), policy text NOT NULL REFERENCES nv.policy,
 updated timestamptz NOT NULL DEFAULT now());
CREATE TABLE nv.questionnaire (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), owner uuid NOT NULL REFERENCES nv.patient,
 version text NOT NULL, answers jsonb NOT NULL, completed timestamptz NOT NULL DEFAULT now(),
 policy text NOT NULL REFERENCES nv.policy, operation uuid NOT NULL, UNIQUE(owner,operation));
CREATE INDEX questionnaire_history ON nv.questionnaire(owner,completed DESC);
CREATE TABLE nv.review (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), patient uuid NOT NULL REFERENCES nv.account,
 author uuid NOT NULL REFERENCES nv.account, note text NOT NULL CHECK(length(note) BETWEEN 1 AND 2000),
 follow_up boolean NOT NULL, created timestamptz NOT NULL DEFAULT now());
CREATE TABLE nv.request (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), owner uuid NOT NULL REFERENCES nv.account,
 kind text NOT NULL CHECK(kind IN ('Correction','Deletion','Access')), description text NOT NULL CHECK(length(description) BETWEEN 1 AND 1000),
 state text NOT NULL DEFAULT 'Open' CHECK(state IN ('Open','In review','Resolved')), created timestamptz NOT NULL DEFAULT now());
CREATE TABLE nv.setting (name text PRIMARY KEY, value text NOT NULL);
CREATE TABLE nv.test_session (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), operation uuid NOT NULL, owner uuid NOT NULL REFERENCES nv.account, task text NOT NULL,
 started timestamptz NOT NULL DEFAULT now(), policy text NOT NULL REFERENCES nv.policy,
 recording uuid UNIQUE REFERENCES nv.recording ON DELETE CASCADE, UNIQUE(owner,operation));
INSERT INTO nv.test_session(operation,owner,task,started,policy,recording)
 SELECT r.operation,r.owner,coalesce(s.snapshot->>'task','unknown'),r.analyzed,r.consent,r.id FROM nv.recording r JOIN nv.analysis s ON s.recording=r.id;
CREATE FUNCTION nv.bind_test() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE r nv.recording;
BEGIN
 SELECT * INTO STRICT r FROM nv.recording WHERE id=NEW.recording;
 INSERT INTO nv.test_session(operation,owner,task,started,policy,recording)
 VALUES(r.operation,r.owner,NEW.snapshot->>'task',r.analyzed,r.consent,r.id) ON CONFLICT(owner,operation) DO UPDATE SET recording=EXCLUDED.recording
 WHERE nv.test_session.owner=EXCLUDED.owner;
 IF NOT FOUND THEN RAISE EXCEPTION 'Test ownership mismatch'; END IF;
 RETURN NEW;
END $$;
CREATE TRIGGER bind_test AFTER INSERT ON nv.analysis FOR EACH ROW EXECUTE FUNCTION nv.bind_test();
ALTER TABLE nv.patient ENABLE ROW LEVEL SECURITY;
ALTER TABLE nv.questionnaire ENABLE ROW LEVEL SECURITY;
ALTER TABLE nv.test_session ENABLE ROW LEVEL SECURITY;
ALTER TABLE nv.review ENABLE ROW LEVEL SECURITY;
ALTER TABLE nv.request ENABLE ROW LEVEL SECURITY;
ALTER TABLE nv.security_event ENABLE ROW LEVEL SECURITY;
ALTER TABLE nv.access_event ENABLE ROW LEVEL SECURITY;
CREATE POLICY read_profile ON nv.patient FOR SELECT TO nv_runtime USING(account_id=nv.me() OR nv.can('patients'));
CREATE POLICY create_profile ON nv.patient FOR INSERT TO nv_runtime WITH CHECK(account_id=nv.me() AND nv.consented() AND EXISTS(SELECT FROM nv.policy p WHERE current AND digest=policy));
CREATE POLICY edit_profile ON nv.patient FOR UPDATE TO nv_runtime USING(account_id=nv.me()) WITH CHECK(account_id=nv.me() AND nv.consented() AND EXISTS(SELECT FROM nv.policy p WHERE current AND digest=policy));
CREATE POLICY read_questions ON nv.questionnaire FOR SELECT TO nv_runtime USING(owner=nv.me() OR nv.can('patients'));
CREATE POLICY write_questions ON nv.questionnaire FOR INSERT TO nv_runtime WITH CHECK(owner=nv.me() AND nv.consented() AND EXISTS(SELECT FROM nv.policy p WHERE current AND digest=policy));
CREATE POLICY read_tests ON nv.test_session FOR SELECT TO nv_runtime USING(owner=nv.me() OR nv.can('recordings'));
CREATE POLICY start_tests ON nv.test_session FOR INSERT TO nv_runtime WITH CHECK(owner=nv.me() AND nv.consented() AND recording IS NULL AND EXISTS(SELECT FROM nv.questionnaire q WHERE q.owner=nv.me()) AND EXISTS(SELECT FROM nv.policy p WHERE current AND digest=policy));
CREATE POLICY read_reviews ON nv.review FOR SELECT TO nv_runtime USING(nv.can('patients'));
CREATE POLICY write_reviews ON nv.review FOR INSERT TO nv_runtime WITH CHECK(nv.can('patients') AND author=nv.me());
CREATE POLICY read_requests ON nv.request FOR SELECT TO nv_runtime USING(owner=nv.me() OR nv.can('patients'));
CREATE POLICY open_requests ON nv.request FOR INSERT TO nv_runtime WITH CHECK(owner=nv.me() AND state='Open');
CREATE POLICY handle_requests ON nv.request FOR UPDATE TO nv_runtime USING(nv.can('patients',true));
CREATE POLICY read_events ON nv.security_event FOR SELECT TO nv_runtime USING(nv.can('audit'));
CREATE POLICY read_play_events ON nv.access_event FOR SELECT TO nv_runtime USING(nv.can('audit'));
GRANT SELECT ON nv.patient,nv.questionnaire,nv.test_session,nv.review,nv.request,nv.security_event,nv.access_event,nv.setting TO nv_runtime;
GRANT INSERT(account_id,full_name,age,gender,language,medical,policy),UPDATE(full_name,age,gender,language,medical,policy,updated) ON nv.patient TO nv_runtime;
GRANT INSERT(owner,version,answers,policy,operation) ON nv.questionnaire TO nv_runtime;
GRANT INSERT(operation,owner,task,policy) ON nv.test_session TO nv_runtime;
GRANT INSERT(patient,author,note,follow_up) ON nv.review TO nv_runtime;
GRANT INSERT(owner,kind,description),UPDATE(state) ON nv.request TO nv_runtime;
CREATE FUNCTION nv.admin_change(target uuid, action text, enabled boolean, dest text, caps text[]) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 PERFORM pg_advisory_xact_lock(1062734);
 IF NOT nv.can('super',true) OR target=nv.me() OR NOT EXISTS(SELECT FROM nv.account WHERE id=target) THEN RAISE insufficient_privilege; END IF;
 IF EXISTS(SELECT FROM nv.admin WHERE account_id=target AND super) AND NOT EXISTS(SELECT FROM nv.admin a JOIN nv.account u ON u.id=a.account_id WHERE a.super AND u.active AND a.account_id<>target) THEN RAISE insufficient_privilege; END IF;
 IF action IN ('administrator','super') THEN
  IF NOT EXISTS(SELECT FROM nv.account WHERE id=target AND issuer='https://accounts.google.com' AND active) OR dest IS NULL OR dest !~ '^\+[1-9][0-9]{7,14}$' OR caps IS NULL OR NOT caps <@ ARRAY['patients','recordings','reports','audit','export','delete']::text[] THEN RAISE insufficient_privilege; END IF;
  INSERT INTO nv.admin(account_id,super,factor_phone,permissions) VALUES(target,action='super',dest,caps) ON CONFLICT(account_id) DO UPDATE SET super=EXCLUDED.super,factor_phone=EXCLUDED.factor_phone,permissions=EXCLUDED.permissions;
 ELSIF action='revoke' THEN DELETE FROM nv.admin WHERE account_id=target;
 ELSIF action='active' THEN UPDATE nv.account SET active=enabled,updated=now() WHERE id=target;
 ELSIF action<>'sessions' THEN RAISE insufficient_privilege; END IF;
 UPDATE nv.account SET sessions_after=clock_timestamp() WHERE id=target;
 DELETE FROM nv.admin_session WHERE actor=target;
 DELETE FROM nv.mobile_session s USING nv.mobile_identity m,nv.account u WHERE s.subject=m.subject AND u.id=target AND (m.account_id=u.id OR (u.issuer='urn:neurovox:mobile' AND u.subject=m.subject::text));
 UPDATE nv.sms_attempt SET consumed=true WHERE actor=target;
 PERFORM nv.event(action,target,'completed');
END $$;
CREATE FUNCTION nv.change_setting(k text,v text) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NOT nv.can('super',true) OR length(v)>500 OR NOT (
 (k='announcement') OR (k='maintenance' AND v IN ('on','off')) OR (k='limit_mib' AND v ~ '^([1-9]|[12][0-9]|3[0-9]|40)$')
 ) THEN RAISE insufficient_privilege; END IF;
 INSERT INTO nv.setting VALUES(k,v) ON CONFLICT(name) DO UPDATE SET value=EXCLUDED.value;
 PERFORM nv.event('change_setting_'||k,NULL,'completed');
END $$;
CREATE FUNCTION nv.patient_phone(target uuid) RETURNS text LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT m.phone FROM nv.account a JOIN nv.mobile_identity m ON m.account_id=a.id OR (a.issuer='urn:neurovox:mobile' AND a.subject=m.subject::text)
 WHERE a.id=target AND (target=nv.me() OR nv.can('patients'))
$$;
CREATE FUNCTION nv.role_list() RETURNS TABLE(account_id uuid,super boolean,permissions text[]) LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT a.account_id,a.super,a.permissions FROM nv.admin a WHERE nv.can('super')
$$;
CREATE FUNCTION nv.audit_mutation() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 PERFORM nv.event(TG_TABLE_NAME||'_'||lower(TG_OP),coalesce((to_jsonb(NEW)->>'account_id')::uuid,(to_jsonb(NEW)->>'owner')::uuid,(to_jsonb(NEW)->>'patient')::uuid),'completed'); RETURN NEW;
END $$;
CREATE TRIGGER profile_audit AFTER INSERT OR UPDATE ON nv.patient FOR EACH ROW EXECUTE FUNCTION nv.audit_mutation();
CREATE TRIGGER questionnaire_audit AFTER INSERT ON nv.questionnaire FOR EACH ROW EXECUTE FUNCTION nv.audit_mutation();
CREATE TRIGGER consent_audit AFTER INSERT ON nv.acceptance FOR EACH ROW EXECUTE FUNCTION nv.audit_mutation();
CREATE TRIGGER notes_audit AFTER INSERT ON nv.review FOR EACH ROW EXECUTE FUNCTION nv.audit_mutation();
CREATE TRIGGER request_audit AFTER INSERT OR UPDATE ON nv.request FOR EACH ROW EXECUTE FUNCTION nv.audit_mutation();
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.admin_change(uuid,text,boolean,text,text[]),nv.change_setting(text,text),nv.patient_phone(uuid),nv.role_list(),nv.consented() TO nv_runtime;
COMMIT;
