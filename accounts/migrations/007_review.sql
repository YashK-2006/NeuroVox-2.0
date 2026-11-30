BEGIN;
CREATE TABLE nv.export_purpose (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, actor uuid NOT NULL REFERENCES nv.account,
 patient uuid NOT NULL REFERENCES nv.account, purpose text NOT NULL CHECK(length(purpose) BETWEEN 1 AND 120), occurred timestamptz NOT NULL DEFAULT now());
ALTER TABLE nv.export_purpose ENABLE ROW LEVEL SECURITY;
CREATE POLICY export_reason ON nv.export_purpose FOR INSERT TO nv_runtime WITH CHECK(actor=nv.me() AND nv.can('export',true));
GRANT INSERT(actor,patient,purpose) ON nv.export_purpose TO nv_runtime;
CREATE POLICY patient_consent ON nv.acceptance FOR SELECT TO nv_runtime USING(nv.can('patients'));
CREATE FUNCTION nv.can_release(target uuid) RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM nv.recording r JOIN nv.policy p ON r.consent=p.digest WHERE r.id=target AND r.state='ready'
 AND nv.can('recordings',true) AND nv.can('export',true) AND position('individual WAV download' IN p.privacy)>0)
$$;
CREATE FUNCTION nv.storage_review(target uuid,approval boolean) RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NOT nv.can('recordings') THEN RAISE insufficient_privilege; END IF;
 IF NOT EXISTS(SELECT FROM nv.recording WHERE id=target AND state='ready') THEN RAISE insufficient_privilege; END IF;
 INSERT INTO nv.record_review(recording,reviewer,approved) VALUES(target,nv.me(),approval)
 ON CONFLICT(recording) DO UPDATE SET reviewer=EXCLUDED.reviewer,approved=EXCLUDED.approved,reviewed=now();
 PERFORM nv.event('recording_review',target,'completed');
END $$;
CREATE TABLE nv.record_review(recording uuid PRIMARY KEY REFERENCES nv.recording ON DELETE CASCADE,
 reviewer uuid NOT NULL REFERENCES nv.account, approved boolean NOT NULL, reviewed timestamptz NOT NULL DEFAULT now());
ALTER TABLE nv.record_review ENABLE ROW LEVEL SECURITY;
CREATE POLICY read_review ON nv.record_review FOR SELECT TO nv_runtime USING(nv.can('recordings'));
GRANT SELECT ON nv.record_review TO nv_runtime;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.can_release(uuid),nv.storage_review(uuid,boolean) TO nv_runtime;
COMMIT;
