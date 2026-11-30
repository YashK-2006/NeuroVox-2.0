BEGIN;
CREATE OR REPLACE FUNCTION nv.overview(s date,e date) RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF NOT nv.can('reports') THEN RAISE insufficient_privilege; END IF;
 RETURN jsonb_build_object(
 'Registered accounts',(SELECT count(*) FROM nv.account WHERE issuer<>'urn:neurovox:staff'),
 'Active accounts',(SELECT count(*) FROM nv.account WHERE issuer<>'urn:neurovox:staff' AND active),
 'Registered today',(SELECT count(*) FROM nv.account WHERE issuer<>'urn:neurovox:staff' AND created>=CURRENT_DATE),
 'Registered in 7 days',(SELECT count(*) FROM nv.account WHERE issuer<>'urn:neurovox:staff' AND created>=CURRENT_DATE-6),
 'Registered in 30 days',(SELECT count(*) FROM nv.account WHERE issuer<>'urn:neurovox:staff' AND created>=CURRENT_DATE-29),
 'Google sign-in accounts',(SELECT count(*) FROM nv.account WHERE issuer='https://accounts.google.com'),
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
CREATE OR REPLACE FUNCTION nv.activity(s date,e date,unit text) RETURNS TABLE(period date,registrations bigint,tests bigint) LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH d AS (SELECT created AS t,1 AS n,0 AS v FROM nv.account WHERE issuer<>'urn:neurovox:staff' UNION ALL SELECT started,0,1 FROM nv.test_session)
 SELECT date_trunc(unit,t)::date,sum(n),sum(v) FROM d WHERE nv.can('reports') AND unit IN ('day','week','month') AND t>=s AND t<e+1 GROUP BY 1 ORDER BY 1
$$;
COMMIT;
