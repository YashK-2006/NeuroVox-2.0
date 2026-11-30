BEGIN;
ALTER TABLE nv.policy ADD staff_download boolean NOT NULL DEFAULT false,
 ADD retention_options integer[] NOT NULL DEFAULT '{}';
ALTER TABLE nv.recording ADD expires_at timestamptz;
CREATE INDEX retention_schedule ON nv.recording(expires_at) WHERE expires_at IS NOT NULL;
CREATE FUNCTION nv.set_expiry() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE days integer;
BEGIN
 SELECT s.value::integer INTO days FROM nv.setting s JOIN nv.policy p ON p.digest=NEW.consent
 WHERE s.name='retention_days' AND s.value::integer=ANY(p.retention_options);
 IF days IS NOT NULL THEN NEW.expires_at=NEW.saved+make_interval(days=>days); END IF;
 RETURN NEW;
END $$;
CREATE TRIGGER schedule_retention BEFORE INSERT ON nv.recording FOR EACH ROW EXECUTE FUNCTION nv.set_expiry();
CREATE POLICY unexpired ON nv.recording AS RESTRICTIVE FOR SELECT TO nv_runtime USING (expires_at IS NULL OR expires_at>clock_timestamp());
CREATE OR REPLACE FUNCTION nv.can_release(target uuid) RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM nv.recording r JOIN nv.policy p ON r.consent=p.digest WHERE r.id=target AND r.state='ready'
 AND (r.expires_at IS NULL OR r.expires_at>clock_timestamp()) AND nv.can('recordings',true) AND nv.can('export',true) AND p.staff_download)
$$;
CREATE OR REPLACE FUNCTION nv.change_setting(k text,v text) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NOT nv.can('super',true) OR v IS NULL OR length(v)>500 THEN RAISE insufficient_privilege; END IF;
 IF k='retention_days' THEN
  IF v !~ '^[1-9][0-9]{0,4}$' OR NOT EXISTS(SELECT FROM nv.policy WHERE current AND v::integer=ANY(retention_options)) THEN RAISE insufficient_privilege; END IF;
 ELSIF NOT ((k='announcement') OR (k='maintenance' AND v IN ('on','off')) OR (k='limit_mib' AND v ~ '^([1-9]|[12][0-9]|3[0-9]|40)$') OR
 (k='questionnaire' AND v IN ('symptoms-1','symptoms-2')) OR (k='languages' AND v ~ '^[^<>]{1,300}$') OR
 (k='input_mode' AND v IN ('Both','Microphone only','WAV upload only'))) THEN RAISE insufficient_privilege; END IF;
 INSERT INTO nv.setting VALUES(k,v) ON CONFLICT(name) DO UPDATE SET value=EXCLUDED.value;
 PERFORM nv.event('change_setting_'||k,NULL,'completed');
END $$;
CREATE FUNCTION nv.recent_activity() RETURNS TABLE(action text,occurred timestamptz) LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT s.action,s.occurred FROM nv.security_event s WHERE nv.can('reports') ORDER BY s.occurred DESC LIMIT 12
$$;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.recent_activity() TO nv_runtime;
COMMIT;
