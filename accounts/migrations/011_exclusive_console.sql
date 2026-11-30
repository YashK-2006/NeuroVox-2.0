BEGIN;
-- Legacy patient records and audit events retain their original account IDs.
DELETE FROM nv.staff_invite;
DELETE FROM nv.admin;
CREATE TABLE nv.console_owner(
 singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton), actor uuid UNIQUE NOT NULL REFERENCES nv.admin(account_id),
 password_hash text NOT NULL CHECK(password_hash LIKE '$argon2id$%'), temporary boolean NOT NULL DEFAULT true,
 counter bigint NOT NULL DEFAULT -1, failures integer NOT NULL DEFAULT 0, blocked_until timestamptz);
CREATE OR REPLACE FUNCTION nv.me() RETURNS uuid LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT a.id FROM nv.account a WHERE a.active AND (
 (a.issuer='https://accounts.google.com' AND a.issuer=current_setting('nv.issuer',true) AND a.subject=current_setting('nv.subject',true))
 OR (a.issuer='urn:neurovox:staff' AND current_setting('nv.issuer',true)=a.issuer AND a.subject='major.parkinsons@gmail.com'
 AND EXISTS(SELECT FROM nv.console_owner o JOIN nv.admin_session s ON s.actor=o.actor WHERE o.actor=a.id AND NOT o.temporary
 AND s.digest=current_setting('nv.mfa',true) AND s.expires>clock_timestamp())))
$$;
CREATE OR REPLACE FUNCTION nv.can(cap text,fresh boolean DEFAULT false) RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM nv.console_owner o JOIN nv.admin_session s ON o.actor=s.actor WHERE NOT o.temporary AND o.actor=nv.me()
 AND current_setting('nv.issuer',true)='urn:neurovox:staff' AND s.digest=current_setting('nv.mfa',true)
 AND s.expires>clock_timestamp() AND (NOT fresh OR s.issued>clock_timestamp()-interval '5 minutes'))
$$;
DROP FUNCTION nv.verify_staff(text,text),nv.invite(uuid,text,text[]),nv.offered(),nv.accept_offer(uuid,boolean),nv.role_list();
REVOKE EXECUTE ON FUNCTION nv.admin_change(uuid,text,boolean,text,text[]) FROM nv_runtime;
-- Runtime access is through the trusted Python server; credentials never reach a SQL client.
CREATE FUNCTION nv.console_challenge() RETURNS TABLE(verifier text,temporary boolean,delay integer)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 PERFORM pg_advisory_xact_lock(1062734);
 RETURN QUERY SELECT o.password_hash,o.temporary,greatest(0,ceil(extract(epoch FROM o.blocked_until-clock_timestamp()))::integer)
 FROM nv.console_owner o JOIN nv.account a ON o.actor=a.id WHERE a.active;
END $$;
CREATE FUNCTION nv.console_result(ok boolean, tick bigint, token text, replacement text) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE o nv.console_owner;
BEGIN
 SELECT * INTO o FROM nv.console_owner FOR UPDATE;
 IF NOT FOUND THEN RETURN false; END IF;
 IF o.blocked_until>clock_timestamp() THEN RETURN false; END IF;
 IF NOT ok OR (tick IS NOT NULL AND (tick<=o.counter OR abs(tick-floor(extract(epoch FROM clock_timestamp())/30))>1)) THEN
 UPDATE nv.console_owner SET failures=CASE WHEN failures>=4 THEN 0 ELSE failures+1 END,
 blocked_until=CASE WHEN failures>=4 THEN now()+interval '5 minutes' ELSE NULL END;
 INSERT INTO nv.security_event(actor,action,outcome) VALUES(o.actor,'console_auth','denied'); RETURN false;
 END IF;
 IF tick IS NULL OR token IS NULL OR (o.temporary AND replacement IS NULL) THEN RETURN false; END IF;
 IF replacement IS NOT NULL THEN DELETE FROM nv.admin_session WHERE actor=o.actor; END IF;
 UPDATE nv.console_owner SET password_hash=coalesce(replacement,password_hash),temporary=false,counter=tick,failures=0,blocked_until=NULL;
 INSERT INTO nv.admin_session(actor,digest) VALUES(o.actor,token);
 INSERT INTO nv.security_event(actor,action,outcome) VALUES(o.actor,'console_auth','authorized'); RETURN true;
END $$;
CREATE FUNCTION nv.console_patient_action(target uuid,action text) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NOT nv.can('super',true) OR action NOT IN ('Suspend','Reactivate','Revoke sessions') OR NOT EXISTS(SELECT FROM nv.account WHERE id=target AND issuer='https://accounts.google.com') THEN RAISE insufficient_privilege; END IF;
 UPDATE nv.account SET sessions_after=clock_timestamp(),active=CASE WHEN action='Suspend' THEN false WHEN action='Reactivate' THEN true ELSE active END WHERE id=target;
 PERFORM nv.event(action,target,'completed');
END $$;
CREATE FUNCTION nv.withdraw_consent() RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF nv.me() IS NULL OR current_setting('nv.issuer',true)<>'https://accounts.google.com' THEN RAISE insufficient_privilege; END IF;
 INSERT INTO nv.request(owner,kind,description) VALUES(nv.me(),'Deletion','Consent withdrawn. Review retained records for deletion.');
 PERFORM nv.event('consent_withdrawn',nv.me(),'completed');
 UPDATE nv.account SET active=false,sessions_after=clock_timestamp() WHERE id=nv.me();
END $$;
CREATE POLICY owner_active ON nv.recording AS RESTRICTIVE FOR SELECT TO nv_runtime USING(
 NOT EXISTS(SELECT FROM nv.account a WHERE a.id=owner AND NOT a.active));
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.console_challenge(),nv.console_result(boolean,bigint,text,text),nv.console_patient_action(uuid,text),nv.withdraw_consent() TO nv_runtime;
CREATE TABLE nv.personal_draft(owner uuid PRIMARY KEY REFERENCES nv.account, full_name text NOT NULL CHECK(length(full_name) BETWEEN 1 AND 120),age smallint CHECK(age BETWEEN 18 AND 120),gender text NOT NULL,language text NOT NULL);
ALTER TABLE nv.personal_draft ENABLE ROW LEVEL SECURITY;
CREATE POLICY own_draft ON nv.personal_draft TO nv_runtime USING(owner=nv.me()) WITH CHECK(owner=nv.me() AND nv.consented());
GRANT SELECT,INSERT,UPDATE,DELETE ON nv.personal_draft TO nv_runtime;
COMMIT;
