BEGIN;
CREATE TABLE nv.staff_invite (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), recipient uuid UNIQUE NOT NULL REFERENCES nv.account,
 inviter uuid NOT NULL REFERENCES nv.account, factor_phone text NOT NULL CHECK(factor_phone ~ '^\+[1-9][0-9]{7,14}$'),
 permissions text[] NOT NULL, created timestamptz NOT NULL DEFAULT now(), expires timestamptz NOT NULL DEFAULT now()+interval '48 hours');
CREATE FUNCTION nv.invite(target uuid,dest text,caps text[]) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 PERFORM pg_advisory_xact_lock(1062734);
 IF NOT nv.can('super',true) OR target=nv.me() OR caps IS NULL OR NOT caps <@ ARRAY['patients','recordings','reports','audit','export','delete'] OR
 NOT EXISTS(SELECT FROM nv.account WHERE id=target AND active AND issuer='https://accounts.google.com') OR EXISTS(SELECT FROM nv.admin WHERE account_id=target) THEN RAISE insufficient_privilege; END IF;
 INSERT INTO nv.staff_invite(recipient,inviter,factor_phone,permissions) VALUES(target,nv.me(),dest,caps)
 ON CONFLICT(recipient) DO UPDATE SET id=gen_random_uuid(),inviter=EXCLUDED.inviter,factor_phone=EXCLUDED.factor_phone,
 permissions=EXCLUDED.permissions,created=now(),expires=EXCLUDED.expires;
 PERFORM nv.event('staff_invitation',target,'created');
END $$;
CREATE FUNCTION nv.offered() RETURNS uuid LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT i.id FROM nv.staff_invite i JOIN nv.admin a ON i.inviter=a.account_id JOIN nv.account u ON a.account_id=u.id
 WHERE a.super AND u.active AND i.recipient=nv.me() AND i.expires>now() AND current_setting('nv.issuer',true)='https://accounts.google.com'
$$;
CREATE FUNCTION nv.accept_offer(invitation uuid,yes boolean) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE offer nv.staff_invite;
BEGIN
 PERFORM pg_advisory_xact_lock(1062734);
 IF nv.offered() IS DISTINCT FROM invitation OR invitation IS NULL THEN RAISE insufficient_privilege; END IF;
 DELETE FROM nv.staff_invite WHERE id=invitation RETURNING * INTO STRICT offer;
 IF yes THEN INSERT INTO nv.admin(account_id,factor_phone,permissions) VALUES(nv.me(),offer.factor_phone,offer.permissions); END IF;
 PERFORM nv.event('staff_invitation',nv.me(),CASE WHEN yes THEN 'accepted' ELSE 'declined' END);
END $$;
CREATE FUNCTION nv.cancel_invite() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NEW.action IN ('sessions','active','revoke','administrator','super','operator_revoke-admin') THEN
 DELETE FROM nv.staff_invite WHERE recipient=NEW.resource OR inviter=NEW.resource;
 END IF; RETURN NEW;
END $$;
CREATE TRIGGER cancel_invite AFTER INSERT ON nv.security_event FOR EACH ROW EXECUTE FUNCTION nv.cancel_invite();
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.invite(uuid,text,text[]),nv.offered(),nv.accept_offer(uuid,boolean) TO nv_runtime;
COMMIT;
