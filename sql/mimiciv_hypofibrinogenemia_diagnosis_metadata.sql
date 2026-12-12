\set ON_ERROR_STOP on
\if :{?fibrinogen_threshold}
\else
\set fibrinogen_threshold 200
\endif
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '2400s';
SET LOCAL lock_timeout = '3s';

-- Retrospective discharge-code strata for the exact ordered MIMIC-IV cohort.
-- Diagnosis codes are never model inputs and no identifiers are emitted.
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
        b.hospital_expire_flag,
        b.age,
        b.gender,
        l.charttime AS cutoff_time,
        l.valuenum AS index_fibrinogen
    FROM adult_first AS b
    INNER JOIN fibrinogen_labs AS l
        ON l.hadm_id = b.hadm_id
       AND l.charttime >= b.intime
       AND l.charttime <= b.intime + interval '24 hours'
    WHERE l.valuenum < :'fibrinogen_threshold'::double precision
      AND b.dischtime > l.charttime
      AND b.hospital_expire_flag IN (0, 1)
    ORDER BY b.stay_id, l.charttime, l.labevent_id
),
normalized_diagnoses AS MATERIALIZED (
    SELECT
        d.hadm_id,
        d.icd_version,
        replace(upper(coalesce(d.icd_code, '')), '.', '') AS code
    FROM mimiciv_hosp.diagnoses_icd AS d
),
diagnosis_flags AS MATERIALIZED (
    SELECT
        c.stay_id,
        bool_or(
            (
                d.icd_version = 9
                AND d.code ~ '^[0-9]{3}'
                AND substring(d.code FROM 1 FOR 3) BETWEEN '800' AND '959'
                AND substring(d.code FROM 1 FOR 3) NOT BETWEEN '905' AND '909'
            )
            OR (d.icd_version = 10 AND d.code ~ '^(S|T[0-7])')
        ) AS trauma_flag,
        bool_or(
            (d.icd_version = 9 AND d.code ~ '^(038|9959[12]|78552)')
            OR (d.icd_version = 10 AND d.code ~ '^(A40|A41|R652[01])')
        ) AS sepsis_flag,
        bool_or(
            (d.icd_version = 9 AND d.code ~ '^(571[256]|572[2348]|456[012])')
            OR (d.icd_version = 10 AND d.code ~ '^(K70|K73|K74|K760|K766|K767|I85)')
        ) AS chronic_liver_disease_flag,
        bool_or(
            (d.icd_version = 9 AND d.code ~ '^20[0-8]')
            OR (d.icd_version = 10 AND d.code ~ '^C(8[1-9]|9[0-6])')
        ) AS hematologic_malignancy_flag
    FROM index_fibrinogen AS c
    LEFT JOIN normalized_diagnoses AS d
        ON d.hadm_id = c.hadm_id
    GROUP BY c.stay_id
)
SELECT
    mod(abs(hashtext(c.subject_id::text)::bigint), 1000)::integer AS split_bucket,
    c.hospital_expire_flag::integer AS outcome,
    c.age::double precision AS age,
    CASE WHEN c.gender = 'F' THEN 1.0 WHEN c.gender = 'M' THEN 0.0 ELSE NULL END AS female,
    extract(epoch FROM (c.cutoff_time - c.intime)) / 3600.0 AS hours_to_hypofibrinogenemia,
    c.index_fibrinogen::double precision AS index_fibrinogen,
    coalesce(df.trauma_flag, false)::integer AS trauma_flag,
    coalesce(df.sepsis_flag, false)::integer AS sepsis_flag,
    coalesce(df.chronic_liver_disease_flag, false)::integer AS chronic_liver_disease_flag,
    coalesce(df.hematologic_malignancy_flag, false)::integer AS hematologic_malignancy_flag
FROM index_fibrinogen AS c
INNER JOIN diagnosis_flags AS df ON df.stay_id = c.stay_id
ORDER BY split_bucket, c.stay_id;

COMMIT;
