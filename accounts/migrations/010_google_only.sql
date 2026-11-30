BEGIN;
DELETE FROM nv.mobile_session;
DELETE FROM nv.admin_session;
DELETE FROM nv.sms_attempt;
DROP FUNCTION nv.begin_sms(uuid,text,text,text),nv.try_sms(uuid,text),nv.finish_sms(uuid,text,text);
ALTER TABLE nv.staff_invite ALTER COLUMN factor_phone DROP NOT NULL;
CREATE OR REPLACE FUNCTION nv.me() RETURNS uuid LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT id FROM nv.account WHERE active AND issuer='https://accounts.google.com' AND issuer=current_setting('nv.issuer',true) AND subject=current_setting('nv.subject',true)
$$;
REVOKE EXECUTE ON FUNCTION nv.mobile_principal(text),nv.lock_phone_identity() FROM nv_runtime;
CREATE TABLE nv.staff_code(actor uuid REFERENCES nv.admin(account_id) ON DELETE CASCADE,digest text NOT NULL,PRIMARY KEY(actor,digest));
CREATE FUNCTION nv.verify_staff(code_digest text, session_digest text) RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE who uuid:=nv.me();
BEGIN
 PERFORM pg_advisory_xact_lock(1062734);
 IF NOT EXISTS(SELECT FROM nv.admin WHERE account_id=who) THEN RETURN false; END IF;
 IF (SELECT count(*) FROM nv.security_event WHERE actor=who AND action='staff_code' AND outcome='denied' AND occurred>now()-interval '5 minutes')>=5 THEN RETURN false; END IF;
 DELETE FROM nv.staff_code WHERE actor=who AND digest=code_digest;
 IF NOT FOUND THEN PERFORM nv.event('staff_code',NULL,'denied'); RETURN false; END IF;
 INSERT INTO nv.admin_session(actor,digest) VALUES(who,session_digest);
 PERFORM nv.event('admin_login',NULL,'authorized'); RETURN true;
END $$;
REVOKE ALL ON FUNCTION nv.verify_staff(text,text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.verify_staff(text,text) TO nv_runtime;
CREATE OR REPLACE FUNCTION nv.admin_change(target uuid, action text, enabled boolean, dest text, caps text[]) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 PERFORM pg_advisory_xact_lock(1062734);
 IF NOT nv.can('super',true) OR target=nv.me() OR NOT EXISTS(SELECT FROM nv.account WHERE id=target) THEN RAISE insufficient_privilege; END IF;
 IF EXISTS(SELECT FROM nv.admin WHERE account_id=target AND super) AND NOT EXISTS(SELECT FROM nv.admin a JOIN nv.account u ON u.id=a.account_id WHERE a.super AND u.active AND a.account_id<>target) THEN RAISE insufficient_privilege; END IF;
 IF action IN ('administrator','super') THEN
  IF NOT EXISTS(SELECT FROM nv.account WHERE id=target AND issuer='https://accounts.google.com' AND active) OR caps IS NULL OR NOT caps <@ ARRAY['patients','recordings','reports','audit','export','delete']::text[] THEN RAISE insufficient_privilege; END IF;
  INSERT INTO nv.admin(account_id,super,factor_phone,permissions) VALUES(target,action='super',NULL,caps) ON CONFLICT(account_id) DO UPDATE SET super=EXCLUDED.super,factor_phone=EXCLUDED.factor_phone,permissions=EXCLUDED.permissions;
 ELSIF action='revoke' THEN DELETE FROM nv.admin WHERE account_id=target;
 ELSIF action='active' THEN UPDATE nv.account SET active=enabled,updated=now() WHERE id=target;
 ELSIF action<>'sessions' THEN RAISE insufficient_privilege; END IF;
 UPDATE nv.account SET sessions_after=clock_timestamp() WHERE id=target;
 DELETE FROM nv.admin_session WHERE actor=target;
 DELETE FROM nv.mobile_session s USING nv.mobile_identity m,nv.account u WHERE s.subject=m.subject AND u.id=target AND (m.account_id=u.id OR (u.issuer='urn:neurovox:mobile' AND u.subject=m.subject::text));
 UPDATE nv.sms_attempt SET consumed=true WHERE actor=target;
 PERFORM nv.event(action,target,'completed');
END $$;
COMMIT;
