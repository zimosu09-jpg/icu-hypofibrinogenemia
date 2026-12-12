\set ON_ERROR_STOP on
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '1200s';
SET LOCAL lock_timeout = '3s';

WITH ranked_stays AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.intime,
        a.admittime,
        a.dischtime,
        a.deathtime,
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
        r.deathtime,
        r.hospital_expire_flag,
        r.intime + interval '24 hours' AS landmark_time,
        ag.age,
        p.gender
    FROM ranked_stays AS r
    INNER JOIN mimiciv_derived.age AS ag
        ON ag.hadm_id = r.hadm_id
    INNER JOIN mimiciv_hosp.patients AS p
        ON p.subject_id = r.subject_id
    WHERE r.patient_stay_rank = 1
      AND ag.age >= 18
      AND r.dischtime > r.intime + interval '24 hours'
      AND (
          r.hospital_expire_flag = 0
          OR r.deathtime > r.intime + interval '24 hours'
      )
),
exposure AS MATERIALIZED (
    SELECT
        b.subject_id,
        b.hadm_id,
        b.stay_id,
        b.intime,
        b.admittime,
        b.dischtime,
        b.deathtime,
        b.hospital_expire_flag,
        b.landmark_time,
        b.age,
        b.gender,
        min(l.valuenum)::double precision AS fibrinogen_min,
        count(*)::integer AS fibrinogen_measurement_count
    FROM adult_first AS b
    INNER JOIN mimiciv_hosp.labevents AS l
        ON l.hadm_id = b.hadm_id
       AND l.itemid = 51214
       AND l.charttime >= b.intime
       AND l.charttime <= b.landmark_time
       AND l.valuenum > 20
       AND l.valuenum <= 1500
       AND lower(trim(coalesce(l.valueuom, 'mg/dL'))) = 'mg/dl'
    GROUP BY
        b.subject_id, b.hadm_id, b.stay_id, b.intime, b.admittime,
        b.dischtime, b.deathtime, b.hospital_expire_flag, b.landmark_time,
        b.age, b.gender
),
lab_adjusters AS MATERIALIZED (
    SELECT
        e.stay_id,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.labevent_id DESC)
            FILTER (WHERE l.itemid = 50912 AND l.valuenum BETWEEN 0.1 AND 30))[1] AS creatinine,
        (array_agg(l.valuenum ORDER BY l.charttime DESC, l.labevent_id DESC)
            FILTER (WHERE l.itemid = 50813 AND l.valuenum BETWEEN 0.1 AND 30))[1] AS lactate
    FROM exposure AS e
    INNER JOIN mimiciv_hosp.labevents AS l
        ON l.hadm_id = e.hadm_id
       AND l.charttime >= greatest(e.admittime, e.intime)
       AND l.charttime <= e.landmark_time
       AND l.itemid IN (50813, 50912)
       AND l.valuenum IS NOT NULL
    GROUP BY e.stay_id
),
map_adjuster AS MATERIALIZED (
    SELECT
        e.stay_id,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY coalesce(v.mbp, v.mbp_ni))
            FILTER (WHERE coalesce(v.mbp, v.mbp_ni) BETWEEN 20 AND 200) AS mean_bp
    FROM exposure AS e
    INNER JOIN mimiciv_derived.vitalsign AS v
        ON v.stay_id = e.stay_id
       AND v.charttime >= e.intime
       AND v.charttime <= e.landmark_time
    GROUP BY e.stay_id
)
SELECT
    e.fibrinogen_min,
    (e.fibrinogen_min < 200)::integer AS low_fibrinogen,
    e.fibrinogen_measurement_count,
    e.age::double precision AS age,
    CASE WHEN e.gender = 'F' THEN 1.0 WHEN e.gender = 'M' THEN 0.0 ELSE NULL END AS female,
    m.mean_bp,
    l.creatinine,
    l.lactate,
    CASE WHEN EXISTS (
        SELECT 1
        FROM mimiciv_derived.ventilation AS ve
        WHERE ve.stay_id = e.stay_id
          AND ve.ventilation_status = 'InvasiveVent'
          AND ve.starttime <= e.landmark_time
          AND ve.endtime > e.landmark_time
    ) THEN 1.0 ELSE 0.0 END AS invasive_ventilation,
    e.hospital_expire_flag::integer AS outcome,
    least(
        7.0,
        greatest(
            1.0 / 1440.0,
            extract(epoch FROM (
                CASE WHEN e.hospital_expire_flag = 1 THEN e.deathtime ELSE e.dischtime END
                - e.landmark_time
            )) / 86400.0
        )
    )::double precision AS followup_days,
    CASE
        WHEN e.hospital_expire_flag = 1
         AND e.deathtime <= e.landmark_time + interval '7 days'
        THEN 1 ELSE 0
    END::integer AS death_within_7d
FROM exposure AS e
LEFT JOIN lab_adjusters AS l ON l.stay_id = e.stay_id
LEFT JOIN map_adjuster AS m ON m.stay_id = e.stay_id
ORDER BY e.fibrinogen_min, e.fibrinogen_measurement_count;

COMMIT;
