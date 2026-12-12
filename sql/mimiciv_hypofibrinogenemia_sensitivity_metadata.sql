\set ON_ERROR_STOP on
\if :{?fibrinogen_threshold}
\else
\set fibrinogen_threshold 200
\endif
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '1200s';
SET LOCAL lock_timeout = '3s';

-- Sensitivity-only metadata for the exact ordered cohort emitted by
-- mimiciv_hypofibrinogenemia_model_rows.sql. The output contains no direct
-- identifiers or source timestamps and is reconciled against multiple
-- non-identifying cohort signatures before use.
WITH ranked_stays AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.intime,
        i.first_careunit,
        a.admittime,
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
        r.first_careunit,
        r.dischtime,
        r.hospital_expire_flag,
        ag.age,
        p.gender,
        p.anchor_year_group
    FROM ranked_stays AS r
    INNER JOIN mimiciv_derived.age AS ag
        ON ag.hadm_id = r.hadm_id
    INNER JOIN mimiciv_hosp.patients AS p
        ON p.subject_id = r.subject_id
    WHERE r.patient_stay_rank = 1
      AND ag.age >= 18
),
fibrinogen_labs AS MATERIALIZED (
    SELECT
        l.hadm_id,
        l.charttime,
        l.labevent_id,
        l.valuenum
    FROM mimiciv_hosp.labevents AS l
    WHERE l.itemid = 51214
      AND l.valuenum > 20
      AND l.valuenum <= 1500
      AND lower(trim(coalesce(l.valueuom, 'mg/dL'))) = 'mg/dl'
),
index_fibrinogen AS MATERIALIZED (
    SELECT DISTINCT ON (b.stay_id)
        b.subject_id,
        b.hadm_id,
        b.stay_id,
        b.intime,
        b.dischtime,
        b.hospital_expire_flag,
        b.age,
        b.gender,
        b.first_careunit,
        b.anchor_year_group,
        l.charttime AS cutoff_time,
        l.labevent_id AS cutoff_labevent_id,
        l.valuenum AS index_fibrinogen
    FROM adult_first AS b
    INNER JOIN fibrinogen_labs AS l
        ON l.hadm_id = b.hadm_id
       AND l.charttime >= b.intime
       AND l.charttime <= b.intime + interval '24 hours'
    WHERE l.valuenum > 20
      AND l.valuenum < :'fibrinogen_threshold'::double precision
      AND b.dischtime > l.charttime
      AND b.hospital_expire_flag IN (0, 1)
    ORDER BY b.stay_id, l.charttime, l.labevent_id
),
fibrinogen_process AS MATERIALIZED (
    SELECT
        c.stay_id,
        count(l.labevent_id)::integer AS preindex_fibrinogen_count
    FROM index_fibrinogen AS c
    INNER JOIN fibrinogen_labs AS l
        ON l.hadm_id = c.hadm_id
       AND l.charttime >= c.intime
       AND l.charttime <= c.cutoff_time
    GROUP BY c.stay_id
)
SELECT
    mod(abs(hashtext(c.subject_id::text)::bigint), 1000)::integer AS split_bucket,
    :'fibrinogen_threshold'::double precision AS fibrinogen_threshold,
    c.anchor_year_group::text AS calendar_era,
    c.first_careunit::text AS icu_type,
    fp.preindex_fibrinogen_count,
    c.hospital_expire_flag::integer AS outcome,
    c.age::double precision AS age,
    CASE WHEN c.gender = 'F' THEN 1.0 WHEN c.gender = 'M' THEN 0.0 ELSE NULL END AS female,
    extract(epoch FROM (c.cutoff_time - c.intime)) / 3600.0 AS hours_to_hypofibrinogenemia,
    c.index_fibrinogen::double precision AS index_fibrinogen
FROM index_fibrinogen AS c
INNER JOIN fibrinogen_process AS fp ON fp.stay_id = c.stay_id
ORDER BY split_bucket, c.stay_id;

COMMIT;
