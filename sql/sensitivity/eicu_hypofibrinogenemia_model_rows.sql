\set ON_ERROR_STOP on
\if :{?cohort_mode}
\else
\set cohort_mode historical
\endif
\if :{?fibrinogen_threshold}
\else
\set fibrinogen_threshold 200
\endif
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '2400s';
SET LOCAL lock_timeout = '3s';

WITH historical_first_unit AS (
    SELECT
        p.patientunitstayid,
        p.uniquepid,
        p.hospitalid,
        p.hospitaladmitoffset,
        p.hospitaldischargeoffset,
        p.hospitaldischargestatus,
        p.unittype,
        p.gender,
        CASE
            WHEN p.age = '> 89' THEN 90
            WHEN p.age ~ '^[0-9]+$' THEN p.age::integer
            ELSE NULL
        END AS age,
        row_number() OVER (
            PARTITION BY p.uniquepid
            ORDER BY p.patientunitstayid
        ) AS patient_admission_rank
    FROM public.patient AS p
    WHERE p.unitvisitnumber = 1
),
protocol_aligned_unit AS (
    SELECT
        p.patientunitstayid,
        p.uniquepid,
        p.hospitalid,
        p.hospitaladmitoffset,
        p.hospitaldischargeoffset,
        p.hospitaldischargestatus,
        p.unittype,
        p.gender,
        CASE
            WHEN p.age = '> 89' THEN 90
            WHEN p.age ~ '^[0-9]+$' THEN p.age::integer
            ELSE NULL
        END AS age,
        row_number() OVER (
            PARTITION BY p.patienthealthsystemstayid
            ORDER BY p.unitvisitnumber, p.patientunitstayid
        ) AS admission_unit_rank
    FROM public.patient AS p
),
base AS MATERIALIZED (
    SELECT
        a.patientunitstayid,
        a.uniquepid,
        a.hospitalid,
        a.hospitaladmitoffset,
        a.hospitaldischargeoffset,
        a.hospitaldischargestatus,
        a.unittype,
        a.gender,
        a.age
    FROM historical_first_unit AS a
    WHERE :'cohort_mode' = 'historical'
      AND a.patient_admission_rank = 1
      AND a.age >= 18

    UNION ALL

    SELECT
        a.patientunitstayid,
        a.uniquepid,
        a.hospitalid,
        a.hospitaladmitoffset,
        a.hospitaldischargeoffset,
        a.hospitaldischargestatus,
        a.unittype,
        a.gender,
        a.age
    FROM protocol_aligned_unit AS a
    WHERE :'cohort_mode' = 'aligned'
      AND a.admission_unit_rank = 1
      AND a.age >= 18
),
index_fibrinogen AS MATERIALIZED (
    SELECT DISTINCT ON (b.patientunitstayid)
        b.patientunitstayid,
        b.uniquepid,
        b.hospitalid,
        b.hospitaladmitoffset,
        b.hospitaldischargeoffset,
        b.hospitaldischargestatus,
        b.unittype,
        b.gender,
        b.age,
        l.labresultoffset AS cutoff_offset,
        l.labid AS cutoff_labid,
        l.labresult AS index_fibrinogen
    FROM base AS b
    INNER JOIN public.lab AS l
        ON l.patientunitstayid = b.patientunitstayid
       AND l.labresultoffset BETWEEN 0 AND 1440
       AND l.labname = 'fibrinogen'
    WHERE l.labresult > 20
      AND l.labresult < :'fibrinogen_threshold'::double precision
      AND lower(trim(coalesce(l.labmeasurenamesystem, 'mg/dL'))) = 'mg/dl'
      AND b.hospitaldischargeoffset > l.labresultoffset
      AND b.hospitaldischargestatus IN ('Alive', 'Expired')
    ORDER BY b.patientunitstayid, l.labresultoffset, l.labid
),
lab_features AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'Hgb' AND l.labresult BETWEEN 2 AND 25))[1] AS hemoglobin,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'platelets x 1000' AND l.labresult > 0 AND l.labresult <= 2000))[1] AS platelet,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'WBC x 1000' AND l.labresult > 0 AND l.labresult <= 200))[1] AS wbc,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'albumin' AND l.labresult BETWEEN 0.5 AND 8))[1] AS albumin,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'bicarbonate' AND l.labresult BETWEEN 2 AND 60))[1] AS bicarbonate,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'BUN' AND l.labresult BETWEEN 1 AND 300))[1] AS bun,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'calcium' AND l.labresult BETWEEN 2 AND 20))[1] AS calcium,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'chloride' AND l.labresult BETWEEN 50 AND 150))[1] AS chloride,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'creatinine' AND l.labresult BETWEEN 0.1 AND 30))[1] AS creatinine,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'glucose' AND l.labresult BETWEEN 20 AND 1500))[1] AS glucose,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'sodium' AND l.labresult BETWEEN 90 AND 200))[1] AS sodium,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'potassium' AND l.labresult BETWEEN 1 AND 10))[1] AS potassium,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'total bilirubin' AND l.labresult BETWEEN 0.1 AND 80))[1] AS bilirubin,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'lactate' AND l.labresult BETWEEN 0.1 AND 30))[1] AS lactate,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'PT - INR' AND l.labresult BETWEEN 0.5 AND 20))[1] AS inr,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'PT' AND l.labresult BETWEEN 5 AND 100))[1] AS pt,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'PTT' AND l.labresult BETWEEN 5 AND 200))[1] AS ptt
    FROM index_fibrinogen AS c
    INNER JOIN public.lab AS l
        ON l.patientunitstayid = c.patientunitstayid
       AND l.labresultoffset >= greatest(c.hospitaladmitoffset, c.cutoff_offset - 1440)
       AND l.labresultoffset <= c.cutoff_offset
       AND l.labname IN (
           'Hgb', 'platelets x 1000', 'WBC x 1000', 'albumin', 'bicarbonate', 'BUN', 'calcium',
           'chloride', 'creatinine', 'glucose', 'sodium', 'potassium',
           'total bilirubin', 'lactate', 'PT - INR', 'PT', 'PTT'
       )
    GROUP BY c.patientunitstayid
),
periodic_vitals AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.heartrate)
            FILTER (WHERE v.heartrate BETWEEN 20 AND 250) AS heart_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.systemicmean)
            FILTER (WHERE v.systemicmean BETWEEN 20 AND 200) AS periodic_mean_bp,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.respiration)
            FILTER (WHERE v.respiration BETWEEN 4 AND 80) AS resp_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.temperature)
            FILTER (WHERE v.temperature BETWEEN 25 AND 45) AS temperature,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.sao2)
            FILTER (WHERE v.sao2 BETWEEN 40 AND 100) AS spo2
    FROM index_fibrinogen AS c
    INNER JOIN public.vitalperiodic AS v
        ON v.patientunitstayid = c.patientunitstayid
       AND v.observationoffset >= greatest(0, c.cutoff_offset - 360)
       AND v.observationoffset <= c.cutoff_offset
    GROUP BY c.patientunitstayid
),
aperiodic_bp AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.noninvasivemean)
            FILTER (WHERE v.noninvasivemean BETWEEN 20 AND 200) AS noninvasive_mean_bp
    FROM index_fibrinogen AS c
    INNER JOIN public.vitalaperiodic AS v
        ON v.patientunitstayid = c.patientunitstayid
       AND v.observationoffset >= greatest(0, c.cutoff_offset - 360)
       AND v.observationoffset <= c.cutoff_offset
    GROUP BY c.patientunitstayid
),
ventilation_features AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        1.0::double precision AS invasive_ventilation
    FROM index_fibrinogen AS c
    INNER JOIN public.respiratorycare AS rc
        ON rc.patientunitstayid = c.patientunitstayid
       AND (
           (
               nullif(rc.ventstartoffset, 0) <= c.cutoff_offset
               AND nullif(rc.ventendoffset, 0) > c.cutoff_offset
           )
           OR (
               nullif(rc.priorventstartoffset, 0) <= c.cutoff_offset
               AND nullif(rc.priorventendoffset, 0) > c.cutoff_offset
           )
           OR (
               rc.respcarestatusoffset BETWEEN greatest(0, c.cutoff_offset - 360)
                   AND c.cutoff_offset
               AND (
                   lower(coalesce(rc.airwaytype, '')) ~ 'endotracheal|tracheostomy|ett|trach'
                   OR rc.airwaysize IS NOT NULL
                   OR rc.airwayposition IS NOT NULL
                   OR rc.cuffpressure IS NOT NULL
                   OR rc.setapneatv IS NOT NULL
               )
           )
       )
    GROUP BY c.patientunitstayid
),
fibrinogen_process AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        count(l.labid)::integer AS preindex_fibrinogen_count
    FROM index_fibrinogen AS c
    INNER JOIN public.lab AS l
        ON l.patientunitstayid = c.patientunitstayid
       AND l.labname = 'fibrinogen'
       AND l.labresultoffset BETWEEN 0 AND c.cutoff_offset
       AND l.labresult > 20
       AND l.labresult <= 1500
       AND lower(trim(coalesce(l.labmeasurenamesystem, 'mg/dL'))) = 'mg/dl'
    GROUP BY c.patientunitstayid
),
diagnosis_codes AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        replace(upper(trim(code.value)), '.', '') AS code
    FROM index_fibrinogen AS c
    INNER JOIN public.diagnosis AS d
        ON d.patientunitstayid = c.patientunitstayid
       AND d.diagnosisoffset BETWEEN 0 AND c.cutoff_offset
    CROSS JOIN LATERAL regexp_split_to_table(coalesce(d.icd9code, ''), ',') AS code(value)
),
diagnosis_flags AS MATERIALIZED (
    SELECT
        c.patientunitstayid,
        coalesce(bool_or(
            dc.code ~ '^[0-9]{3}'
            AND substring(dc.code FROM 1 FOR 3) BETWEEN '800' AND '959'
            AND substring(dc.code FROM 1 FOR 3) NOT BETWEEN '905' AND '909'
        ), false) AS trauma_flag,
        coalesce(bool_or(dc.code ~ '^(038|9959[12]|78552)'), false) AS sepsis_flag,
        coalesce(bool_or(dc.code ~ '^(571[256]|572[2348]|456[012])'), false) AS chronic_liver_disease_flag,
        coalesce(bool_or(dc.code ~ '^20[0-8]'), false) AS hematologic_malignancy_flag
    FROM index_fibrinogen AS c
    LEFT JOIN diagnosis_codes AS dc
        ON dc.patientunitstayid = c.patientunitstayid
    GROUP BY c.patientunitstayid
)
SELECT
    :'cohort_mode'::text AS cohort_rule,
    :'fibrinogen_threshold'::double precision AS fibrinogen_threshold,
    dense_rank() OVER (ORDER BY c.hospitalid)::integer AS site_cluster,
    c.unittype::text AS icu_type,
    fp.preindex_fibrinogen_count,
    coalesce(df.trauma_flag, false)::integer AS trauma_flag,
    coalesce(df.sepsis_flag, false)::integer AS sepsis_flag,
    coalesce(df.chronic_liver_disease_flag, false)::integer AS chronic_liver_disease_flag,
    coalesce(df.hematologic_malignancy_flag, false)::integer AS hematologic_malignancy_flag,
    CASE WHEN c.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END::integer AS outcome,
    c.age::double precision AS age,
    CASE WHEN c.gender = 'Female' THEN 1.0 WHEN c.gender = 'Male' THEN 0.0 ELSE NULL END AS female,
    c.cutoff_offset / 60.0 AS hours_to_hypofibrinogenemia,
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
    pv.heart_rate,
    coalesce(ab.noninvasive_mean_bp, pv.periodic_mean_bp) AS mean_bp,
    pv.resp_rate,
    pv.temperature,
    pv.spo2,
    coalesce(ve.invasive_ventilation, 0.0) AS invasive_ventilation
FROM index_fibrinogen AS c
LEFT JOIN lab_features AS l ON l.patientunitstayid = c.patientunitstayid
LEFT JOIN periodic_vitals AS pv ON pv.patientunitstayid = c.patientunitstayid
LEFT JOIN aperiodic_bp AS ab ON ab.patientunitstayid = c.patientunitstayid
LEFT JOIN ventilation_features AS ve ON ve.patientunitstayid = c.patientunitstayid
INNER JOIN fibrinogen_process AS fp ON fp.patientunitstayid = c.patientunitstayid
LEFT JOIN diagnosis_flags AS df ON df.patientunitstayid = c.patientunitstayid
ORDER BY site_cluster, c.patientunitstayid;

COMMIT;
