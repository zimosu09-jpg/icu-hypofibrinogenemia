\set ON_ERROR_STOP on
\if :{?fibrinogen_threshold}
\else
\set fibrinogen_threshold 200
\endif
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '2400s';
SET LOCAL lock_timeout = '3s';

-- Treatment-context metadata for the exact ordered MIMIC-IV cohort. Because the
-- local inputevents relation has no stay_id/itemid index, the four validated
-- plasma/cryoprecipitate items are filtered in one bounded sequential scan and
-- then hash-joined to the cohort. No identifiers or source times are emitted.
WITH ranked_stays AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.intime,
        a.dischtime,
        a.hospital_expire_flag,
        row_number() OVER (
            PARTITION BY i.subject_id
            ORDER BY i.intime, i.stay_id
        ) AS patient_stay_rank
    FROM mimiciv_icu.icustays AS i
    INNER JOIN mimiciv_hosp.admissions AS a
        ON a.hadm_id = i.hadm_id
),
adult_first AS MATERIALIZED (
    SELECT
        r.subject_id,
        r.hadm_id,
        r.stay_id,
        r.intime,
        r.dischtime,
        r.hospital_expire_flag,
        ag.age,
        p.gender
    FROM ranked_stays AS r
    INNER JOIN mimiciv_derived.age AS ag
        ON ag.hadm_id = r.hadm_id
    INNER JOIN mimiciv_hosp.patients AS p
        ON p.subject_id = r.subject_id
    WHERE r.patient_stay_rank = 1
      AND ag.age >= 18
),
index_fibrinogen AS MATERIALIZED (
    SELECT DISTINCT ON (b.stay_id)
        b.subject_id,
        b.hadm_id,
        b.stay_id,
        b.intime,
        b.hospital_expire_flag,
        b.age,
        b.gender,
        l.charttime AS cutoff_time,
        l.valuenum AS index_fibrinogen
    FROM adult_first AS b
    INNER JOIN mimiciv_hosp.labevents AS l
        ON l.hadm_id = b.hadm_id
       AND l.itemid = 51214
       AND l.charttime >= b.intime
       AND l.charttime <= b.intime + interval '24 hours'
    WHERE l.valuenum > 20
      AND l.valuenum < :'fibrinogen_threshold'::double precision
      AND lower(trim(coalesce(l.valueuom, 'mg/dL'))) = 'mg/dl'
      AND b.dischtime > l.charttime
      AND b.hospital_expire_flag IN (0, 1)
    ORDER BY b.stay_id, l.charttime, l.labevent_id
),
target_inputevents AS MATERIALIZED (
    SELECT
        ie.stay_id,
        ie.starttime,
        ie.itemid
    FROM mimiciv_icu.inputevents AS ie
    WHERE ie.itemid IN (220970, 220971, 225171, 226371)
      AND ie.amount > 0
      AND coalesce(ie.statusdescription, '') <> 'Rewritten'
),
treatment_context AS MATERIALIZED (
    SELECT
        c.stay_id,
        bool_or(ie.itemid IN (220970, 220971)) AS plasma_flag,
        bool_or(ie.itemid IN (225171, 226371)) AS cryoprecipitate_flag
    FROM index_fibrinogen AS c
    LEFT JOIN target_inputevents AS ie
        ON ie.stay_id = c.stay_id
       AND ie.starttime >= c.intime
       AND ie.starttime <= c.cutoff_time
    GROUP BY c.stay_id
)
SELECT
    mod(abs(hashtext(c.subject_id::text)::bigint), 1000)::integer AS split_bucket,
    c.hospital_expire_flag::integer AS outcome,
    c.age::double precision AS age,
    CASE WHEN c.gender = 'F' THEN 1.0 WHEN c.gender = 'M' THEN 0.0 ELSE NULL END AS female,
    extract(epoch FROM (c.cutoff_time - c.intime)) / 3600.0 AS hours_to_hypofibrinogenemia,
    c.index_fibrinogen::double precision AS index_fibrinogen,
    coalesce(tc.plasma_flag, false)::integer AS plasma_flag,
    coalesce(tc.cryoprecipitate_flag, false)::integer AS cryoprecipitate_flag,
    (
        coalesce(tc.plasma_flag, false)
        OR coalesce(tc.cryoprecipitate_flag, false)
    )::integer AS documented_preindex_plasma_cryo
FROM index_fibrinogen AS c
INNER JOIN treatment_context AS tc ON tc.stay_id = c.stay_id
ORDER BY split_bucket, c.stay_id;

COMMIT;
