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
      AND c.valuenum < 200
      AND lower(trim(coalesce(c.valueuom, 'mg/dL'))) = 'mg/dl'
      AND b.dischtime > c.charttime
      AND b.hospital_expire_flag IN (0, 1)
    ORDER BY b.stay_id, c.charttime, c.labevent_id
),
cbc_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.hemoglobin ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (
                WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
                  AND x.hemoglobin BETWEEN 2 AND 25
            ))[1] AS hemoglobin,
        (array_agg(x.platelet ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (
                WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
                  AND x.platelet > 0 AND x.platelet <= 2000
            ))[1] AS platelet,
        (array_agg(x.wbc ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (
                WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
                  AND x.wbc > 0 AND x.wbc <= 200
            ))[1] AS wbc,
        max(CASE
            WHEN x.platelet < 20 THEN 4
            WHEN x.platelet < 50 THEN 3
            WHEN x.platelet < 100 THEN 2
            WHEN x.platelet < 150 THEN 1
            ELSE 0
        END) FILTER (
            WHERE x.charttime >= c.intime
              AND x.platelet > 0 AND x.platelet <= 2000
        ) AS sofa_coagulation,
        count(x.platelet) FILTER (
            WHERE x.charttime >= c.intime
              AND x.platelet > 0 AND x.platelet <= 2000
        ) > 0 AS sofa_coagulation_observed
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.complete_blood_count AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= least(
            greatest(c.admittime, c.cutoff_time - interval '24 hours'),
            c.intime
       )
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
chem_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.albumin ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.albumin BETWEEN 0.5 AND 8))[1] AS albumin,
        (array_agg(x.bicarbonate ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.bicarbonate BETWEEN 2 AND 60))[1] AS bicarbonate,
        (array_agg(x.bun ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.bun BETWEEN 1 AND 300))[1] AS bun,
        (array_agg(x.calcium ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.calcium BETWEEN 2 AND 20))[1] AS calcium,
        (array_agg(x.chloride ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.chloride BETWEEN 50 AND 150))[1] AS chloride,
        (array_agg(x.creatinine ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.creatinine BETWEEN 0.1 AND 30))[1] AS creatinine,
        (array_agg(x.glucose ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.glucose BETWEEN 20 AND 1500))[1] AS glucose,
        (array_agg(x.sodium ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.sodium BETWEEN 90 AND 200))[1] AS sodium,
        (array_agg(x.potassium ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours') AND x.potassium BETWEEN 1 AND 10))[1] AS potassium,
        max(CASE
            WHEN x.creatinine >= 5.0 THEN 4
            WHEN x.creatinine >= 3.5 THEN 3
            WHEN x.creatinine >= 2.0 THEN 2
            WHEN x.creatinine >= 1.2 THEN 1
            ELSE 0
        END) FILTER (
            WHERE x.charttime >= c.intime
              AND x.creatinine BETWEEN 0.1 AND 30
        ) AS sofa_renal,
        count(x.creatinine) FILTER (
            WHERE x.charttime >= c.intime
              AND x.creatinine BETWEEN 0.1 AND 30
        ) > 0 AS sofa_renal_observed
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.chemistry AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= least(
            greatest(c.admittime, c.cutoff_time - interval '24 hours'),
            c.intime
       )
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
bilirubin_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        (array_agg(x.bilirubin_total ORDER BY x.charttime DESC, x.specimen_id DESC)
            FILTER (
                WHERE x.charttime >= greatest(c.admittime, c.cutoff_time - interval '24 hours')
                  AND x.bilirubin_total BETWEEN 0.1 AND 80
            ))[1] AS bilirubin,
        max(CASE
            WHEN x.bilirubin_total >= 12 THEN 4
            WHEN x.bilirubin_total >= 6 THEN 3
            WHEN x.bilirubin_total >= 2 THEN 2
            WHEN x.bilirubin_total >= 1.2 THEN 1
            ELSE 0
        END) FILTER (
            WHERE x.charttime >= c.intime
              AND x.bilirubin_total BETWEEN 0.1 AND 80
        ) AS sofa_liver,
        count(x.bilirubin_total) FILTER (
            WHERE x.charttime >= c.intime
              AND x.bilirubin_total BETWEEN 0.1 AND 80
        ) > 0 AS sofa_liver_observed
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.enzyme AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= least(
            greatest(c.admittime, c.cutoff_time - interval '24 hours'),
            c.intime
       )
       AND x.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
target_ventilation AS MATERIALIZED (
    SELECT
        c.stay_id,
        v.starttime,
        v.endtime
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.ventilation AS v
        ON v.stay_id = c.stay_id
       AND v.ventilation_status = 'InvasiveVent'
       AND v.starttime <= c.cutoff_time
       AND v.endtime >= c.intime
),
ventilation_at_index AS MATERIALIZED (
    SELECT
        c.stay_id,
        count(v.stay_id) FILTER (
            WHERE v.starttime <= c.cutoff_time
              AND v.endtime > c.cutoff_time
        ) > 0 AS invasive_ventilation
    FROM index_fibrinogen AS c
    LEFT JOIN target_ventilation AS v ON v.stay_id = c.stay_id
    GROUP BY c.stay_id
),
bg_points AS MATERIALIZED (
    SELECT
        c.stay_id,
        c.admittime,
        c.cutoff_time,
        x.charttime,
        x.specimen,
        x.lactate,
        x.pao2fio2ratio,
        bool_or(v.stay_id IS NOT NULL) AS invasive_ventilation
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.bg AS x
        ON x.hadm_id = c.hadm_id
       AND x.charttime >= least(
            greatest(c.admittime, c.cutoff_time - interval '24 hours'),
            c.intime
       )
       AND x.charttime <= c.cutoff_time
    LEFT JOIN target_ventilation AS v
        ON v.stay_id = c.stay_id
       AND v.starttime <= x.charttime
       AND v.endtime >= x.charttime
    GROUP BY
        c.stay_id, c.admittime, c.cutoff_time,
        x.charttime, x.specimen, x.lactate, x.pao2fio2ratio
),
bg_features AS MATERIALIZED (
    SELECT
        stay_id,
        (array_agg(lactate ORDER BY charttime DESC)
            FILTER (
                WHERE charttime >= greatest(admittime, cutoff_time - interval '24 hours')
                  AND lactate BETWEEN 0.1 AND 30
            ))[1] AS lactate,
        max(CASE
            WHEN pao2fio2ratio IS NULL OR specimen <> 'ART.' THEN NULL
            WHEN invasive_ventilation AND pao2fio2ratio < 100 THEN 4
            WHEN invasive_ventilation AND pao2fio2ratio < 200 THEN 3
            WHEN pao2fio2ratio < 300 THEN 2
            WHEN pao2fio2ratio < 400 THEN 1
            ELSE 0
        END) AS sofa_respiration,
        count(pao2fio2ratio) FILTER (
            WHERE specimen = 'ART.' AND pao2fio2ratio IS NOT NULL
        ) > 0 AS sofa_respiration_observed
    FROM bg_points
    GROUP BY stay_id
),
vital_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.heart_rate)
            FILTER (
                WHERE v.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
                  AND v.heart_rate BETWEEN 20 AND 250
            ) AS heart_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY coalesce(v.mbp, v.mbp_ni))
            FILTER (
                WHERE v.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
                  AND coalesce(v.mbp, v.mbp_ni) BETWEEN 20 AND 200
            ) AS mean_bp,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.resp_rate)
            FILTER (
                WHERE v.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
                  AND v.resp_rate BETWEEN 4 AND 80
            ) AS resp_rate,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.temperature)
            FILTER (
                WHERE v.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
                  AND v.temperature BETWEEN 25 AND 45
            ) AS temperature,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY v.spo2)
            FILTER (
                WHERE v.charttime >= greatest(c.intime, c.cutoff_time - interval '6 hours')
                  AND v.spo2 BETWEEN 40 AND 100
            ) AS spo2,
        min(coalesce(v.mbp, v.mbp_ni)) FILTER (
            WHERE coalesce(v.mbp, v.mbp_ni) BETWEEN 20 AND 200
        ) AS sofa_map_min,
        count(coalesce(v.mbp, v.mbp_ni)) FILTER (
            WHERE coalesce(v.mbp, v.mbp_ni) BETWEEN 20 AND 200
        ) > 0 AS sofa_map_observed
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.vitalsign AS v
        ON v.stay_id = c.stay_id
       AND v.charttime >= c.intime
       AND v.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
gcs_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        min(g.gcs) FILTER (WHERE g.gcs BETWEEN 3 AND 15) AS sofa_gcs_min
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.gcs AS g
        ON g.stay_id = c.stay_id
       AND g.charttime >= c.intime
       AND g.charttime <= c.cutoff_time
    GROUP BY c.stay_id
),
vaso_events AS MATERIALIZED (
    SELECT c.stay_id, 'epinephrine'::text AS drug, max(x.vaso_rate) AS max_rate
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.epinephrine AS x
        ON x.stay_id = c.stay_id
       AND x.endtime >= c.intime
       AND x.starttime <= c.cutoff_time
    GROUP BY c.stay_id
    UNION ALL
    SELECT c.stay_id, 'norepinephrine'::text AS drug, max(x.vaso_rate) AS max_rate
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.norepinephrine AS x
        ON x.stay_id = c.stay_id
       AND x.endtime >= c.intime
       AND x.starttime <= c.cutoff_time
    GROUP BY c.stay_id
    UNION ALL
    SELECT c.stay_id, 'dopamine'::text AS drug, max(x.vaso_rate) AS max_rate
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.dopamine AS x
        ON x.stay_id = c.stay_id
       AND x.endtime >= c.intime
       AND x.starttime <= c.cutoff_time
    GROUP BY c.stay_id
    UNION ALL
    SELECT c.stay_id, 'dobutamine'::text AS drug, max(x.vaso_rate) AS max_rate
    FROM index_fibrinogen AS c
    INNER JOIN mimiciv_derived.dobutamine AS x
        ON x.stay_id = c.stay_id
       AND x.endtime >= c.intime
       AND x.starttime <= c.cutoff_time
    GROUP BY c.stay_id
),
vaso_features AS MATERIALIZED (
    SELECT
        c.stay_id,
        coalesce(max(v.max_rate) FILTER (WHERE v.drug = 'epinephrine'), 0) AS epinephrine_max,
        coalesce(max(v.max_rate) FILTER (WHERE v.drug = 'norepinephrine'), 0) AS norepinephrine_max,
        coalesce(max(v.max_rate) FILTER (WHERE v.drug = 'dopamine'), 0) AS dopamine_max,
        coalesce(max(v.max_rate) FILTER (WHERE v.drug = 'dobutamine'), 0) AS dobutamine_max
    FROM index_fibrinogen AS c
    LEFT JOIN vaso_events AS v ON v.stay_id = c.stay_id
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
),
sofa_components AS MATERIALIZED (
    SELECT
        c.stay_id,
        coalesce(bg.sofa_respiration, 0) AS sofa_respiration,
        coalesce(cb.sofa_coagulation, 0) AS sofa_coagulation,
        coalesce(bl.sofa_liver, 0) AS sofa_liver,
        CASE
            WHEN va.epinephrine_max > 0.1
              OR va.norepinephrine_max > 0.1
              OR va.dopamine_max > 15 THEN 4
            WHEN va.epinephrine_max > 0
              OR va.norepinephrine_max > 0
              OR va.dopamine_max > 5 THEN 3
            WHEN va.dopamine_max > 0
              OR va.dobutamine_max > 0 THEN 2
            WHEN vf.sofa_map_min < 70 THEN 1
            ELSE 0
        END AS sofa_cardiovascular,
        CASE
            WHEN gf.sofa_gcs_min IS NULL THEN 0
            WHEN gf.sofa_gcs_min < 6 THEN 4
            WHEN gf.sofa_gcs_min < 10 THEN 3
            WHEN gf.sofa_gcs_min < 13 THEN 2
            WHEN gf.sofa_gcs_min < 15 THEN 1
            ELSE 0
        END AS sofa_cns,
        coalesce(ch.sofa_renal, 0) AS sofa_renal,
        (
            coalesce(bg.sofa_respiration_observed, false)::integer
            + coalesce(cb.sofa_coagulation_observed, false)::integer
            + coalesce(bl.sofa_liver_observed, false)::integer
            + (
                coalesce(vf.sofa_map_observed, false)
                OR va.epinephrine_max > 0
                OR va.norepinephrine_max > 0
                OR va.dopamine_max > 0
                OR va.dobutamine_max > 0
            )::integer
            + (gf.sofa_gcs_min IS NOT NULL)::integer
            + coalesce(ch.sofa_renal_observed, false)::integer
        ) AS sofa_components_observed
    FROM index_fibrinogen AS c
    LEFT JOIN cbc_features AS cb ON cb.stay_id = c.stay_id
    LEFT JOIN chem_features AS ch ON ch.stay_id = c.stay_id
    LEFT JOIN bilirubin_features AS bl ON bl.stay_id = c.stay_id
    LEFT JOIN bg_features AS bg ON bg.stay_id = c.stay_id
    LEFT JOIN vital_features AS vf ON vf.stay_id = c.stay_id
    LEFT JOIN gcs_features AS gf ON gf.stay_id = c.stay_id
    LEFT JOIN vaso_features AS va ON va.stay_id = c.stay_id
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
    bg.lactate,
    cf.inr,
    cf.pt,
    cf.ptt,
    vf.heart_rate,
    vf.mean_bp,
    vf.resp_rate,
    vf.temperature,
    vf.spo2,
    CASE WHEN vi.invasive_ventilation THEN 1.0 ELSE 0.0 END AS invasive_ventilation,
    (
        sc.sofa_respiration
        + sc.sofa_coagulation
        + sc.sofa_liver
        + sc.sofa_cardiovascular
        + sc.sofa_cns
        + sc.sofa_renal
    )::integer AS available_at_index_sofa,
    sc.sofa_components_observed
FROM index_fibrinogen AS c
LEFT JOIN cbc_features AS cb ON cb.stay_id = c.stay_id
LEFT JOIN chem_features AS ch ON ch.stay_id = c.stay_id
LEFT JOIN bilirubin_features AS bl ON bl.stay_id = c.stay_id
LEFT JOIN bg_features AS bg ON bg.stay_id = c.stay_id
LEFT JOIN vital_features AS vf ON vf.stay_id = c.stay_id
LEFT JOIN coag_features AS cf ON cf.stay_id = c.stay_id
LEFT JOIN ventilation_at_index AS vi ON vi.stay_id = c.stay_id
INNER JOIN sofa_components AS sc ON sc.stay_id = c.stay_id
ORDER BY split_bucket, c.stay_id;

COMMIT;
