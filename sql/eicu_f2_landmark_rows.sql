\set ON_ERROR_STOP on
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '1200s';
SET LOCAL lock_timeout = '3s';

WITH ranked_units AS (
    SELECT
        p.patientunitstayid,
        p.uniquepid,
        p.hospitaldischargeoffset,
        p.hospitaldischargestatus,
        p.gender,
        CASE
            WHEN p.age = '> 89' THEN 90
            WHEN p.age ~ '^[0-9]+$' THEN p.age::integer
            ELSE NULL
        END AS age,
        row_number() OVER (
            PARTITION BY p.uniquepid
            ORDER BY p.patientunitstayid
        ) AS patient_stay_rank
    FROM public.patient AS p
    WHERE p.unitvisitnumber = 1
),
adult_first AS MATERIALIZED (
    SELECT
        r.patientunitstayid,
        r.uniquepid,
        r.hospitaldischargeoffset,
        r.hospitaldischargestatus,
        r.gender,
        r.age
    FROM ranked_units AS r
    WHERE r.patient_stay_rank = 1
      AND r.age >= 18
      AND r.hospitaldischargeoffset > 1440
      AND r.hospitaldischargestatus IN ('Alive', 'Expired')
),
exposure AS MATERIALIZED (
    SELECT
        b.patientunitstayid,
        b.uniquepid,
        b.hospitaldischargeoffset,
        b.hospitaldischargestatus,
        b.gender,
        b.age,
        min(l.labresult)::double precision AS fibrinogen_min,
        count(*)::integer AS fibrinogen_measurement_count
    FROM adult_first AS b
    INNER JOIN public.lab AS l
        ON l.patientunitstayid = b.patientunitstayid
       AND l.labresultoffset BETWEEN 0 AND 1440
       AND l.labname = 'fibrinogen'
       AND l.labresult > 20
       AND l.labresult <= 1500
       AND lower(trim(coalesce(l.labmeasurenamesystem, 'mg/dL'))) = 'mg/dl'
    GROUP BY
        b.patientunitstayid, b.uniquepid, b.hospitaldischargeoffset,
        b.hospitaldischargestatus, b.gender, b.age
),
lab_adjusters AS MATERIALIZED (
    SELECT
        e.patientunitstayid,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'creatinine' AND l.labresult BETWEEN 0.1 AND 30))[1] AS creatinine,
        (array_agg(l.labresult ORDER BY l.labresultoffset DESC, l.labid DESC)
            FILTER (WHERE l.labname = 'lactate' AND l.labresult BETWEEN 0.1 AND 30))[1] AS lactate
    FROM exposure AS e
    INNER JOIN public.lab AS l
        ON l.patientunitstayid = e.patientunitstayid
       AND l.labresultoffset BETWEEN 0 AND 1440
       AND l.labname IN ('creatinine', 'lactate')
       AND l.labresult IS NOT NULL
    GROUP BY e.patientunitstayid
),
periodic_map AS MATERIALIZED (
    SELECT
        e.patientunitstayid,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.systemicmean)
            FILTER (WHERE v.systemicmean BETWEEN 20 AND 200) AS mean_bp
    FROM exposure AS e
    INNER JOIN public.vitalperiodic AS v
        ON v.patientunitstayid = e.patientunitstayid
       AND v.observationoffset BETWEEN 0 AND 1440
    GROUP BY e.patientunitstayid
),
aperiodic_map AS MATERIALIZED (
    SELECT
        e.patientunitstayid,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.noninvasivemean)
            FILTER (WHERE v.noninvasivemean BETWEEN 20 AND 200) AS mean_bp
    FROM exposure AS e
    INNER JOIN public.vitalaperiodic AS v
        ON v.patientunitstayid = e.patientunitstayid
       AND v.observationoffset BETWEEN 0 AND 1440
    GROUP BY e.patientunitstayid
),
ventilation_adjuster AS MATERIALIZED (
    SELECT
        e.patientunitstayid,
        1.0::double precision AS invasive_ventilation
    FROM exposure AS e
    INNER JOIN public.respiratorycare AS rc
        ON rc.patientunitstayid = e.patientunitstayid
       AND (
           (nullif(rc.ventstartoffset, 0) <= 1440 AND nullif(rc.ventendoffset, 0) > 1440)
           OR (nullif(rc.priorventstartoffset, 0) <= 1440 AND nullif(rc.priorventendoffset, 0) > 1440)
           OR (
               rc.respcarestatusoffset BETWEEN 1080 AND 1440
               AND (
                   lower(coalesce(rc.airwaytype, '')) ~ 'endotracheal|tracheostomy|ett|trach'
                   OR rc.airwaysize IS NOT NULL
                   OR rc.airwayposition IS NOT NULL
                   OR rc.cuffpressure IS NOT NULL
                   OR rc.setapneatv IS NOT NULL
               )
           )
       )
    GROUP BY e.patientunitstayid
)
SELECT
    e.fibrinogen_min,
    (e.fibrinogen_min < 200)::integer AS low_fibrinogen,
    e.fibrinogen_measurement_count,
    e.age::double precision AS age,
    CASE WHEN e.gender = 'Female' THEN 1.0 WHEN e.gender = 'Male' THEN 0.0 ELSE NULL END AS female,
    coalesce(a.mean_bp, p.mean_bp) AS mean_bp,
    l.creatinine,
    l.lactate,
    coalesce(v.invasive_ventilation, 0.0) AS invasive_ventilation,
    CASE WHEN e.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END::integer AS outcome,
    least(
        7.0,
        greatest(1.0 / 1440.0, (e.hospitaldischargeoffset - 1440) / 1440.0)
    )::double precision AS followup_days,
    CASE
        WHEN e.hospitaldischargestatus = 'Expired'
         AND e.hospitaldischargeoffset <= 1440 + 10080
        THEN 1 ELSE 0
    END::integer AS death_within_7d
FROM exposure AS e
LEFT JOIN lab_adjusters AS l ON l.patientunitstayid = e.patientunitstayid
LEFT JOIN periodic_map AS p ON p.patientunitstayid = e.patientunitstayid
LEFT JOIN aperiodic_map AS a ON a.patientunitstayid = e.patientunitstayid
LEFT JOIN ventilation_adjuster AS v ON v.patientunitstayid = e.patientunitstayid
ORDER BY e.fibrinogen_min, e.fibrinogen_measurement_count;

COMMIT;
