\set ON_ERROR_STOP on
\if :{?fibrinogen_threshold}
\else
\set fibrinogen_threshold 200
\endif
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '2400s';
SET LOCAL lock_timeout = '3s';

-- Model-feature-only adapter for the remaining sensitivity analyses. SOFA,
-- diagnosis and treatment metadata are deliberately excluded from this query.
WITH ranked_stays AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.intime,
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
        r.admittime,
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
coag_labs AS MATERIALIZED (
    SELECT
        l.hadm_id,
        l.charttime,
        l.labevent_id,
        l.itemid,
        l.valuenum,
        l.valueuom
    FROM mimiciv_hosp.labevents AS l
    WHERE l.itemid IN (51214, 51237, 51274, 51275)
      AND l.valuenum IS NOT NULL
),
index_fibrinogen AS MATERIALIZED (
    SELECT DISTINCT ON (b.stay_id)
        b.subject_id,
        b.hadm_id,
        b.stay_id,
        b.intime,
        b.admittime,
        b.dischtime,
        b.hospital_expire_flag,
        b.age,
        b.gender,
        c.charttime AS cutoff_time,
        c.labevent_id AS cutoff_labevent_id,
        c.valuenum AS index_fibrinogen
    FROM adult_first AS b
    INNER JOIN coag_labs AS c
        ON c.hadm_id = b.hadm_id
       AND c.charttime >= b.intime
       AND c.charttime <= b.intime + interval '24 hours'
    WHERE c.itemid = 51214
      AND c.valuenum > 20
      AND c.valuenum < :'fibrinogen_threshold'::double precision
      AND lower(trim(coalesce(c.valueuom, 'mg/dL'))) = 'mg/dl'
      AND b.dischtime > c.charttime
      AND b.hospital_expire_flag IN (0, 1)
    ORDER BY b.stay_id, c.charttime, c.labevent_id
),
cbc_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.hemoglobin ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.hemoglobin BETWEEN 2 AND 25))[1] AS hemoglobin,
        (array_agg(x.platelet ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.platelet > 0 AND x.platelet <= 2000))[1] AS platelet,
        (array_agg(x.wbc ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.wbc > 0 AND x.wbc <= 200))[1] AS wbc
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.complete_blood_count AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
chem_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.albumin ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.albumin BETWEEN 0.5 AND 8))[1] AS albumin,
        (array_agg(x.bicarbonate ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.bicarbonate BETWEEN 2 AND 60))[1] AS bicarbonate,
        (array_agg(x.bun ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.bun BETWEEN 1 AND 300))[1] AS bun,
        (array_agg(x.calcium ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.calcium BETWEEN 2 AND 20))[1] AS calcium,
        (array_agg(x.chloride ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.chloride BETWEEN 50 AND 150))[1] AS chloride,
        (array_agg(x.creatinine ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.creatinine BETWEEN 0.1 AND 30))[1] AS creatinine,
        (array_agg(x.glucose ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.glucose BETWEEN 20 AND 1500))[1] AS glucose,
        (array_agg(x.sodium ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.sodium BETWEEN 90 AND 200))[1] AS sodium,
        (array_agg(x.potassium ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.potassium BETWEEN 1 AND 10))[1] AS potassium
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.chemistry AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
bilirubin_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.bilirubin_total ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.bilirubin_total BETWEEN 0.1 AND 80))[1] AS bilirubin
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.enzyme AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
lactate_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.lactate ORDER BY x.charttime DESC)
            FILTER (WHERE x.lactate BETWEEN 0.1 AND 30))[1] AS lactate
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.bg AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
vital_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.heart_rate)
            FILTER (WHERE v.heart_rate BETWEEN 20 AND 250) AS heart_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY coalesce(v.mbp, v.mbp_ni))
            FILTER (WHERE coalesce(v.mbp, v.mbp_ni) BETWEEN 20 AND 200) AS mean_bp,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.resp_rate)
            FILTER (WHERE v.resp_rate BETWEEN 4 AND 80) AS resp_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.temperature)
            FILTER (WHERE v.temperature BETWEEN 25 AND 45) AS temperature,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.spo2)
            FILTER (WHERE v.spo2 BETWEEN 40 AND 100) AS spo2
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.vitalsign AS v
        ON v.stay_id = c.stay_id
       AND v.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
       AND v.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
coag_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.valuenum ORDER BY x.charttime DESC, x.labevent_id DESC)
            FILTER (WHERE x.itemid = 51237 AND x.valuenum BETWEEN 0.5 AND 20))[1] AS inr,
        (array_agg(x.valuenum ORDER BY x.charttime DESC, x.labevent_id DESC)
            FILTER (WHERE x.itemid = 51274 AND x.valuenum BETWEEN 5 AND 100))[1] AS pt,
        (array_agg(x.valuenum ORDER BY x.charttime DESC, x.labevent_id DESC)
            FILTER (WHERE x.itemid = 51275 AND x.valuenum BETWEEN 5 AND 200))[1] AS ptt
    FROM index_fibrinogen AS c
    INNER JOIN coag_labs AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
)
SELECT
    mod(abs(hashtext(c.subject_id::text)::bigint), 1000)::integer AS split_bucket,
    c.hospital_expire_flag::integer AS outcome,
    c.age::double precision AS age,
    CASE WHEN c.gender = 'F' THEN 1.0 WHEN c.gender = 'M' THEN 0.0 ELSE NULL END AS female,
    extract(epoch FROM (c.cutoff_time - c.intime)) / 3600.0 AS hours_to_hypofibrinogenemia,
    c.index_fibrinogen::double precision AS index_fibrinogen,
    cb.hemoglobin,
    cb.platelet,
    cb.wbc,
    ch.albumin,
    ch.bicarbonate,
    ch.bun,
    ch.calcium,
    ch.chloride,
    ch.creatinine,
    ch.glucose,
    ch.sodium,
    ch.potassium,
    bl.bilirubin,
    la.lactate,
    cf.inr,
    cf.pt,
    cf.ptt,
    vf.heart_rate,
    vf.mean_bp,
    vf.resp_rate,
    vf.temperature,
    vf.spo2,
    CASE WHEN EXISTS (
        SELECT 1
        FROM mimiciv_derived.ventilation AS ve
        WHERE ve.stay_id = c.stay_id
          AND ve.ventilation_status = 'InvasiveVent'
          AND ve.starttime <= c.cutoff_time
          AND ve.endtime > c.cutoff_time
    ) THEN 1.0 ELSE 0.0 END AS invasive_ventilation
FROM index_fibrinogen AS c
LEFT JOIN cbc_features AS cb ON cb.stay_id = c.stay_id
LEFT JOIN chem_features AS ch ON ch.stay_id = c.stay_id
LEFT JOIN bilirubin_features AS bl ON bl.stay_id = c.stay_id
LEFT JOIN lactate_features AS la ON la.stay_id = c.stay_id
LEFT JOIN vital_features AS vf ON vf.stay_id = c.stay_id
LEFT JOIN coag_features AS cf ON cf.stay_id = c.stay_id
ORDER BY split_bucket, c.stay_id;

COMMIT;
