\set ON_ERROR_STOP on
\if :{?fibrinogen_threshold}
\else
\set fibrinogen_threshold 200
\endif
BEGIN TRANSACTION READ ONLY;
-- Execution-only safety ceiling; the cohort, feature and estimator contract is unchanged.
SET LOCAL statement_timeout = '2400s';
SET LOCAL lock_timeout = '3s';

WITH ranked_stays AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.icustay_id,
        i.intime,
        i.outtime,
        i.first_careunit,
        a.admittime,
        a.dischtime,
        a.deathtime,
        a.hospital_expire_flag,
        p.gender,
        CASE
            WHEN extract(epoch FROM (i.intime - p.dob)) / 31557600.0 > 89 THEN 90.0
            ELSE extract(epoch FROM (i.intime - p.dob)) / 31557600.0
        END AS age,
        row_number() OVER (
            PARTITION BY i.subject_id
            ORDER BY i.intime, i.icustay_id
        ) AS patient_stay_rank
    FROM mimiciii.icustays AS i
    INNER JOIN mimiciii.admissions AS a
        ON a.hadm_id = i.hadm_id
    INNER JOIN mimiciii.patients AS p
        ON p.subject_id = i.subject_id
),
adult_first AS MATERIALIZED (
    SELECT
        r.subject_id,
        r.hadm_id,
        r.icustay_id,
        r.intime,
        r.outtime,
        r.first_careunit,
        r.admittime,
        r.dischtime,
        r.deathtime,
        r.hospital_expire_flag,
        r.gender,
        r.age
    FROM ranked_stays AS r
    WHERE r.patient_stay_rank = 1
      AND r.age >= 18
),
index_fibrinogen AS MATERIALIZED (
    SELECT DISTINCT ON (b.icustay_id)
        b.subject_id,
        b.hadm_id,
        b.icustay_id,
        b.intime,
        b.admittime,
        b.dischtime,
        b.deathtime,
        b.hospital_expire_flag,
        b.gender,
        b.age,
        b.first_careunit,
        l.charttime AS cutoff_time,
        l.row_id AS cutoff_row_id,
        l.valuenum AS index_fibrinogen
    FROM adult_first AS b
    INNER JOIN mimiciii.labevents AS l
        ON l.hadm_id = b.hadm_id
       AND l.charttime >= b.intime
       AND l.charttime <= least(b.intime + interval '24 hours', b.outtime)
       AND l.itemid = 51214
    WHERE l.valuenum > 20
      AND l.valuenum < :'fibrinogen_threshold'::double precision
      AND lower(btrim(coalesce(l.valueuom, 'mg/dl'))) = 'mg/dl'
      AND b.dischtime > l.charttime
      AND (
          b.hospital_expire_flag = 0
          OR (
              b.hospital_expire_flag = 1
              AND b.deathtime IS NOT NULL
              AND b.deathtime > l.charttime
          )
      )
    ORDER BY b.icustay_id, l.charttime, l.row_id
),
lab_features AS MATERIALIZED (
    SELECT
        c.icustay_id,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 51222 AND l.valuenum BETWEEN 2 AND 25))[1] AS hemoglobin,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 51265 AND l.valuenum > 0 AND l.valuenum <= 2000))[1] AS platelet,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid IN (51300, 51301) AND l.valuenum > 0 AND l.valuenum <= 300))[1] AS wbc,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50862 AND l.valuenum BETWEEN 0.5 AND 8))[1] AS albumin,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50882 AND l.valuenum BETWEEN 2 AND 60))[1] AS bicarbonate,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 51006 AND l.valuenum BETWEEN 1 AND 300))[1] AS bun,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50893 AND l.valuenum BETWEEN 2 AND 20))[1] AS calcium,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50902 AND l.valuenum BETWEEN 50 AND 150))[1] AS chloride,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50912 AND l.valuenum BETWEEN 0.1 AND 30))[1] AS creatinine,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50931 AND l.valuenum BETWEEN 20 AND 1500))[1] AS glucose,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50983 AND l.valuenum BETWEEN 90 AND 200))[1] AS sodium,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50971 AND l.valuenum BETWEEN 1 AND 10))[1] AS potassium,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50885 AND l.valuenum BETWEEN 0.1 AND 80))[1] AS bilirubin,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 50813 AND l.valuenum BETWEEN 0.1 AND 30))[1] AS lactate,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 51237 AND l.valuenum BETWEEN 0.5 AND 20))[1] AS inr,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 51274 AND l.valuenum BETWEEN 5 AND 150))[1] AS pt,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.row_id DESC)
            FILTER (WHERE l.itemid = 51275 AND l.valuenum BETWEEN 5 AND 300))[1] AS ptt
    FROM index_fibrinogen AS c
    INNER JOIN mimiciii.labevents AS l
        ON l.hadm_id = c.hadm_id
       AND l.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
       AND l.charttime <= c.cutoff_time
       AND l.itemid IN (
           51222, 51265, 51300, 51301, 50862, 50882, 51006, 50893,
           50902, 50912, 50931, 50983, 50971, 50885, 50813,
           51237, 51274, 51275
       )
    GROUP BY c.icustay_id
),
vital_features AS MATERIALIZED (
    SELECT
        c.icustay_id,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY ce.valuenum)
            FILTER (WHERE ce.itemid IN (211, 220045) AND ce.valuenum BETWEEN 20 AND 250) AS heart_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY ce.valuenum)
            FILTER (WHERE ce.itemid IN (52, 456, 443, 6702, 220052, 220181)
                AND ce.valuenum BETWEEN 20 AND 200) AS mean_bp,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY ce.valuenum)
            FILTER (WHERE ce.itemid IN (615, 618, 220210, 224690)
                AND ce.valuenum BETWEEN 4 AND 80) AS resp_rate,
        percentile_cont(0.5) WITHIN GROUP (
            ORDER BY CASE
                WHEN ce.itemid IN (678, 223761) THEN (ce.valuenum - 32.0) * 5.0 / 9.0
                ELSE ce.valuenum
            END
        ) FILTER (
            WHERE (
                ce.itemid IN (676, 223762) AND ce.valuenum BETWEEN 25 AND 45
            ) OR (
                ce.itemid IN (678, 223761) AND ce.valuenum BETWEEN 77 AND 113
            )
        ) AS temperature,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY ce.valuenum)
            FILTER (WHERE ce.itemid IN (646, 220277) AND ce.valuenum BETWEEN 40 AND 100) AS spo2
    FROM index_fibrinogen AS c
    INNER JOIN mimiciii.chartevents AS ce
        ON ce.icustay_id = c.icustay_id
       AND ce.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
       AND ce.charttime <= c.cutoff_time
       AND ce.itemid IN (
           211, 220045, 52, 456, 443, 6702, 220052, 220181,
           615, 618, 220210, 224690, 676, 678, 223761, 223762,
           646, 220277
       )
       AND coalesce(ce.error, 0) <> 1
    GROUP BY c.icustay_id
),
fibrinogen_process AS MATERIALIZED (
    SELECT
        c.icustay_id,
        count(l.row_id)::integer AS preindex_fibrinogen_count
    FROM index_fibrinogen AS c
    INNER JOIN mimiciii.labevents AS l
        ON l.hadm_id = c.hadm_id
       AND l.itemid = 51214
       AND l.charttime >= c.intime
       AND l.charttime <= c.cutoff_time
       AND l.valuenum > 20
       AND l.valuenum <= 1500
       AND lower(trim(coalesce(l.valueuom, 'mg/dL'))) = 'mg/dl'
    GROUP BY c.icustay_id
),
diagnosis_flags AS MATERIALIZED (
    SELECT
        c.icustay_id,
        bool_or(
            replace(upper(coalesce(d.icd9_code, '')), '.', '') ~ '^[0-9]{3}'
            AND substring(replace(d.icd9_code, '.', '') FROM 1 FOR 3) BETWEEN '800' AND '959'
            AND substring(replace(d.icd9_code, '.', '') FROM 1 FOR 3) NOT BETWEEN '905' AND '909'
        ) AS trauma_flag,
        bool_or(
            replace(upper(coalesce(d.icd9_code, '')), '.', '') ~ '^(038|9959[12]|78552)'
        ) AS sepsis_flag,
        bool_or(
            replace(upper(coalesce(d.icd9_code, '')), '.', '') ~ '^(571[256]|572[2348]|456[012])'
        ) AS chronic_liver_disease_flag,
        bool_or(
            replace(upper(coalesce(d.icd9_code, '')), '.', '') ~ '^20[0-8]'
        ) AS hematologic_malignancy_flag
    FROM index_fibrinogen AS c
    LEFT JOIN mimiciii.diagnoses_icd AS d
        ON d.hadm_id = c.hadm_id
    GROUP BY c.icustay_id
)
SELECT
    :'fibrinogen_threshold'::double precision AS fibrinogen_threshold,
    'unavailable'::text AS calendar_era,
    c.first_careunit::text AS icu_type,
    fp.preindex_fibrinogen_count,
    coalesce(df.trauma_flag, false)::integer AS trauma_flag,
    coalesce(df.sepsis_flag, false)::integer AS sepsis_flag,
    coalesce(df.chronic_liver_disease_flag, false)::integer AS chronic_liver_disease_flag,
    coalesce(df.hematologic_malignancy_flag, false)::integer AS hematologic_malignancy_flag,
    c.hospital_expire_flag::integer AS outcome,
    c.age::double precision AS age,
    CASE WHEN c.gender = 'F' THEN 1.0 WHEN c.gender = 'M' THEN 0.0 ELSE NULL END AS female,
    extract(epoch FROM (c.cutoff_time - c.intime)) / 3600.0 AS hours_to_hypofibrinogenemia,
    c.index_fibrinogen::double precision AS index_fibrinogen,
    l.hemoglobin,
    l.platelet,
    l.wbc,
    l.albumin,
    l.bicarbonate,
    l.bun,
    l.calcium,
    l.chloride,
    l.creatinine,
    l.glucose,
    l.sodium,
    l.potassium,
    l.bilirubin,
    l.lactate,
    l.inr,
    l.pt,
    l.ptt,
    v.heart_rate,
    v.mean_bp,
    v.resp_rate,
    v.temperature,
    v.spo2,
    CASE WHEN EXISTS (
        SELECT 1
        FROM mimiciii_derived.ventilation_durations AS vd
        WHERE vd.icustay_id = c.icustay_id
          AND vd.starttime <= c.cutoff_time
          AND vd.endtime > c.cutoff_time
    ) THEN 1.0 ELSE 0.0 END AS invasive_ventilation
FROM index_fibrinogen AS c
LEFT JOIN lab_features AS l ON l.icustay_id = c.icustay_id
LEFT JOIN vital_features AS v ON v.icustay_id = c.icustay_id
INNER JOIN fibrinogen_process AS fp ON fp.icustay_id = c.icustay_id
LEFT JOIN diagnosis_flags AS df ON df.icustay_id = c.icustay_id
ORDER BY c.icustay_id;

COMMIT;
