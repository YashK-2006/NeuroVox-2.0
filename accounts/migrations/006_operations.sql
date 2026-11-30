BEGIN;
ALTER TABLE nv.account ADD sessions_after timestamptz;
CREATE FUNCTION nv.session_valid() RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT NOT EXISTS(SELECT FROM nv.account a WHERE a.issuer=current_setting('nv.issuer',true)
 AND a.subject=current_setting('nv.subject',true) AND (NOT active OR
 (a.sessions_after IS NOT NULL AND a.issuer='https://accounts.google.com' AND
 coalesce(nullif(current_setting('nv.issued',true),''),'0')::double precision<=extract(epoch FROM a.sessions_after))))
$$;
CREATE FUNCTION nv.lock_phone_identity() RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF current_setting('nv.issuer',true)='urn:neurovox:mobile' THEN
 PERFORM FROM nv.mobile_identity m JOIN nv.mobile_principal(current_setting('nv.mobile',true)) p USING(subject)
 WHERE m.subject::text=current_setting('nv.subject',true) FOR UPDATE OF m;
 IF NOT FOUND THEN RAISE insufficient_privilege; END IF;
 END IF;
END $$;
CREATE OR REPLACE FUNCTION nv.mobile_principal(key text) RETURNS TABLE(subject uuid,phone text)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT m.subject,m.phone FROM nv.mobile_session s JOIN nv.mobile_identity m USING(subject)
 LEFT JOIN nv.account a ON m.account_id=a.id OR (a.issuer='urn:neurovox:mobile' AND a.subject=m.subject::text)
 WHERE s.digest=key AND s.expires>now() AND coalesce(a.active,true)
$$;
CREATE FUNCTION nv.admin_drop_take(target uuid, finish boolean) RETURNS TABLE(object_key uuid) LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE r nv.recording;
BEGIN
 IF NOT nv.can('delete',true) OR NOT nv.can('recordings',true) THEN RAISE insufficient_privilege; END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended(target::text,0));
 SELECT * INTO STRICT r FROM nv.recording WHERE id=target FOR UPDATE;
 IF NOT finish THEN
 UPDATE nv.recording SET state='deleting',updated=now() WHERE id=target;
 INSERT INTO nv.withdrawn(owner,operation) VALUES(r.owner,r.operation) ON CONFLICT DO NOTHING;
 ELSIF r.state='deleting' THEN DELETE FROM nv.recording WHERE id=target;
 ELSE RAISE insufficient_privilege; END IF;
 PERFORM nv.event(CASE WHEN finish THEN 'delete_completed' ELSE 'delete_requested' END,target,'authorized');
 RETURN QUERY SELECT r.object_key;
END $$;
CREATE FUNCTION nv.overview(s date,e date) RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NOT nv.can('reports') THEN RAISE insufficient_privilege; END IF;
 RETURN jsonb_build_object(
 'Registered accounts',(SELECT count(*) FROM nv.account),
 'Active accounts',(SELECT count(*) FROM nv.account WHERE active),
 'Registered today',(SELECT count(*) FROM nv.account WHERE created>=CURRENT_DATE),
 'Registered in 7 days',(SELECT count(*) FROM nv.account WHERE created>=CURRENT_DATE-6),
 'Registered in 30 days',(SELECT count(*) FROM nv.account WHERE created>=CURRENT_DATE-29),
 'Google sign-in accounts',(SELECT count(*) FROM nv.account WHERE issuer='https://accounts.google.com'),
 'Mobile sign-in accounts',(SELECT count(*) FROM nv.mobile_identity m WHERE m.account_id IS NOT NULL OR EXISTS(SELECT FROM nv.account WHERE issuer='urn:neurovox:mobile' AND subject=m.subject::text)),
 'Medical profiles',(SELECT count(*) FROM nv.patient),
 'Questionnaires completed',(SELECT count(DISTINCT owner) FROM nv.questionnaire),
 'Tests started in range',(SELECT count(*) FROM nv.test_session WHERE started>=s AND started<e+1),
 'Saved recordings in range',(SELECT count(*) FROM nv.recording WHERE state='ready' AND saved>=s AND saved<e+1),
 'Completed analyses in range',(SELECT count(*) FROM nv.recording WHERE state='ready' AND quality='complete' AND saved>=s AND saved<e+1),
 'Retakes in range',(SELECT count(*) FROM nv.recording WHERE state='ready' AND quality='retake' AND saved>=s AND saved<e+1),
 'Processing errors in range',(SELECT count(*) FROM nv.recording WHERE quality='processing_error' AND saved>=s AND saved<e+1),
 'Patients flagged by a reviewer',(SELECT count(*) FROM (SELECT DISTINCT ON(patient) follow_up FROM nv.review ORDER BY patient,created DESC) x WHERE follow_up),
 'Stored WAV bytes',(SELECT coalesce(sum(bytes),0) FROM nv.recording WHERE state='ready'));
END $$;
CREATE FUNCTION nv.activity(s date,e date,unit text) RETURNS TABLE(period date,registrations bigint,tests bigint) LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH d AS (SELECT created AS t,1 AS n,0 AS v FROM nv.account UNION ALL SELECT started,0,1 FROM nv.test_session)
 SELECT date_trunc(unit,t)::date,sum(n),sum(v) FROM d WHERE nv.can('reports') AND unit IN ('day','week','month') AND t>=s AND t<e+1 GROUP BY 1 ORDER BY 1
$$;
CREATE FUNCTION nv.distribution(s date,e date) RETURNS TABLE(model text,label text,tests bigint) LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT k,coalesce(a.snapshot->'result'->k->>'label','Unscored'),count(*) FROM nv.recording r JOIN nv.analysis a ON a.recording=r.id
 CROSS JOIN unnest(ARRAY['screening','bigvsan','duevoci']) AS k
 WHERE nv.can('reports') AND r.state='ready' AND r.saved>=s AND r.saved<e+1 AND
 ((a.snapshot->>'task'='passage' AND k='duevoci') OR (a.snapshot->>'task'='vowel' AND k<>'duevoci'))
 GROUP BY 1,2 ORDER BY 1,2
$$;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA nv FROM PUBLIC;
GRANT EXECUTE ON FUNCTION nv.session_valid(),nv.lock_phone_identity(),nv.admin_drop_take(uuid,boolean),nv.overview(date,date),nv.activity(date,date,text),nv.distribution(date,date) TO nv_runtime;
COMMIT;
