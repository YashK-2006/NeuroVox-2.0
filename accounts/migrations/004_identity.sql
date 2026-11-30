BEGIN;
CREATE TABLE nv.mobile_identity (
 phone text PRIMARY KEY CHECK(phone ~ '^\+[1-9][0-9]{7,14}$'),
 subject uuid UNIQUE NOT NULL DEFAULT gen_random_uuid(),
 account_id uuid UNIQUE REFERENCES nv.account(id));
ALTER TABLE nv.account ALTER email DROP NOT NULL;
ALTER TABLE nv.account ADD last_active timestamptz;
ALTER TABLE nv.admin ADD factor_phone text CHECK(factor_phone ~ '^\+[1-9][0-9]{7,14}$'),
 ADD super boolean NOT NULL DEFAULT false,
 ADD permissions text[] NOT NULL DEFAULT ARRAY['patients','recordings','reports','audit'];
CREATE TABLE nv.mobile_session (
 digest text PRIMARY KEY, subject uuid NOT NULL REFERENCES nv.mobile_identity(subject),
 expires timestamptz NOT NULL DEFAULT now()+interval '8 hours');
CREATE TABLE nv.admin_session (
 digest text PRIMARY KEY, actor uuid NOT NULL REFERENCES nv.admin(account_id) ON DELETE CASCADE,
 issued timestamptz NOT NULL DEFAULT now(), expires timestamptz NOT NULL DEFAULT now()+interval '20 minutes');
CREATE TABLE nv.security_event (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, actor uuid, action text NOT NULL,
 resource uuid, outcome text NOT NULL, occurred timestamptz NOT NULL DEFAULT now());
CREATE INDEX security_timeline ON nv.security_event(occurred DESC);
CREATE TABLE nv.sms_attempt (
 challenge uuid PRIMARY KEY, purpose text NOT NULL CHECK(purpose IN ('mobile','link','admin')),
 phone text NOT NULL, actor uuid, client_hash text NOT NULL, started timestamptz NOT NULL DEFAULT now(),
 tries integer NOT NULL DEFAULT 0, consumed boolean NOT NULL DEFAULT false);
CREATE INDEX otp_window ON nv.sms_attempt(started);
CREATE FUNCTION nv.mobile_principal(key text) RETURNS TABLE(subject uuid,phone text)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT m.subject,m.phone FROM nv.mobile_session s JOIN nv.mobile_identity m USING(subject)
 WHERE s.digest=key AND s.expires>now()
$$;
CREATE OR REPLACE FUNCTION nv.me() RETURNS uuid LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT a.id FROM nv.account a WHERE a.active AND (
 (current_setting('nv.issuer',true)='https://accounts.google.com' AND a.issuer='https://accounts.google.com' AND a.subject=current_setting('nv.subject',true))
 OR (current_setting('nv.issuer',true)='urn:neurovox:mobile' AND EXISTS(SELECT FROM
 nv.mobile_principal(current_setting('nv.mobile',true)) p JOIN nv.mobile_identity m USING(subject)
 WHERE p.subject::text=current_setting('nv.subject',true) AND
 (m.account_id=a.id OR (a.issuer='urn:neurovox:mobile' AND a.subject=m.subject::text)))))
$$;
DROP POLICY profile_read ON nv.account;
CREATE POLICY profile_read ON nv.account FOR SELECT TO nv_runtime USING
 (id=nv.me() OR (issuer=current_setting('nv.issuer',true) AND subject=current_setting('nv.subject',true)) OR nv.is_admin());
CREATE FUNCTION nv.can(cap text, fresh boolean DEFAULT false) RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM nv.admin a JOIN nv.admin_session s ON s.actor=a.account_id
 WHERE a.account_id=nv.me() AND current_setting('nv.issuer',true)='https://accounts.google.com'
 AND s.digest=current_setting('nv.mfa',true) AND s.expires>clock_timestamp()
 AND (NOT fresh OR s.issued>clock_timestamp()-interval '5 minutes')
 AND (cap='console' OR a.super OR cap=ANY(a.permissions)))
$$;
CREATE OR REPLACE FUNCTION nv.is_admin() RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT nv.can('recordings')
$$;
DROP POLICY profile_read ON nv.account;
CREATE POLICY profile_read ON nv.account FOR SELECT TO nv_runtime USING
 (id=nv.me() OR (issuer=current_setting('nv.issuer',true) AND subject=current_setting('nv.subject',true)) OR nv.can('patients') OR nv.is_admin());
CREATE FUNCTION nv.event(kind text, target uuid, result text) RETURNS void LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog AS $$
 INSERT INTO nv.security_event(actor,action,resource,outcome) VALUES(nv.me(),kind,target,result)
$$;
CREATE FUNCTION nv.begin_sms(id uuid, mode text, destination text, client text) RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE actor_id uuid:=nv.me();
BEGIN
 PERFORM pg_advisory_xact_lock(83914651);
 IF mode='admin' THEN
  SELECT factor_phone INTO destination FROM nv.admin WHERE account_id=actor_id AND current_setting('nv.issuer',true)='https://accounts.google.com';
 ELSIF mode='link' AND (actor_id IS NULL OR current_setting('nv.issuer',true)<>'https://accounts.google.com') THEN RETURN NULL;
 END IF;
 IF destination IS NULL OR destination !~ '^\+[1-9][0-9]{7,14}$' OR
 EXISTS(SELECT FROM nv.sms_attempt WHERE phone=destination AND started>now()-interval '60 seconds') OR
 (SELECT count(*) FROM nv.sms_attempt WHERE (phone=destination OR client_hash=client) AND started>now()-interval '1 hour')>=5 OR
 (SELECT count(*) FROM nv.sms_attempt WHERE started>now()-interval '1 hour')>=200 THEN
 IF mode='admin' THEN PERFORM nv.event('admin_challenge',NULL,'denied'); END IF;
 RETURN NULL;
 END IF;
 DELETE FROM nv.sms_attempt WHERE started<now()-interval '1 day';
 INSERT INTO nv.sms_attempt(challenge,purpose,phone,actor,client_hash) VALUES(id,mode,destination,actor_id,client);
 IF mode='admin' THEN PERFORM nv.event('admin_challenge',NULL,'requested'); END IF;
 RETURN destination;
END $$;
CREATE FUNCTION nv.try_sms(id uuid, mode text) RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 UPDATE nv.sms_attempt SET tries=tries+1 WHERE challenge=id AND purpose=mode AND actor IS NOT DISTINCT FROM nv.me()
 AND NOT consumed AND tries<5 AND started>now()-interval '5 minutes';
 RETURN FOUND;
END $$;
-- Only the trusted backend calls this after Verify approves this specific service and verification SID.
CREATE FUNCTION nv.finish_sms(id uuid, mode text, token_hash text) RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE ch nv.sms_attempt; m nv.mobile_identity; own uuid:=nv.me();
BEGIN
 IF mode='admin' THEN PERFORM pg_advisory_xact_lock(1062734); END IF;
 UPDATE nv.sms_attempt SET consumed=true WHERE challenge=id AND purpose=mode AND actor IS NOT DISTINCT FROM own
 AND NOT consumed AND tries BETWEEN 1 AND 5 AND started>now()-interval '5 minutes' RETURNING * INTO ch;
 IF NOT FOUND THEN RETURN false; END IF;
 IF mode='admin' THEN
  IF NOT EXISTS(SELECT FROM nv.admin WHERE account_id=own AND factor_phone=ch.phone) OR current_setting('nv.issuer',true)<>'https://accounts.google.com' THEN RETURN false; END IF;
  INSERT INTO nv.admin_session(digest,actor) VALUES(token_hash,own);
  PERFORM nv.event('admin_login',NULL,'authorized');
 ELSE
  INSERT INTO nv.mobile_identity(phone) VALUES(ch.phone) ON CONFLICT DO NOTHING;
  SELECT * INTO m FROM nv.mobile_identity WHERE phone=ch.phone FOR UPDATE;
  IF mode='link' THEN
   IF own IS NULL OR current_setting('nv.issuer',true)<>'https://accounts.google.com' OR
   (m.account_id IS NOT NULL AND m.account_id<>own) OR EXISTS(SELECT FROM nv.account WHERE issuer='urn:neurovox:mobile' AND subject=m.subject::text) OR
   EXISTS(SELECT FROM nv.mobile_identity WHERE account_id=own AND phone<>ch.phone) THEN RETURN false; END IF;
   UPDATE nv.mobile_identity SET account_id=own WHERE phone=ch.phone;
   DELETE FROM nv.mobile_session WHERE subject=m.subject;
   PERFORM nv.event('link_phone',own,'authorized');
  ELSE
   INSERT INTO nv.mobile_session(digest,subject) VALUES(token_hash,m.subject);
  END IF;
 END IF;
 RETURN true;
END $$;
CREATE FUNCTION nv.logout_sessions() RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 DELETE FROM nv.mobile_session WHERE digest=current_setting('nv.mobile',true) OR expires<now();
 DELETE FROM nv.admin_session WHERE digest=current_setting('nv.mfa',true) OR expires<now();
END $$;
CREATE FUNCTION nv.own_phone() RETURNS text LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT m.phone FROM nv.mobile_identity m JOIN nv.account a ON a.id=m.account_id OR (a.issuer='urn:neurovox:mobile' AND a.subject=m.subject::text) WHERE a.id=nv.me()
$$;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.begin_sms(uuid,text,text,text),nv.try_sms(uuid,text),nv.finish_sms(uuid,text,text),nv.mobile_principal(text),nv.logout_sessions(),nv.event(text,uuid,text),nv.can(text,boolean),nv.own_phone() TO nv_runtime;
GRANT UPDATE(last_active) ON nv.account TO nv_runtime;
COMMIT;
