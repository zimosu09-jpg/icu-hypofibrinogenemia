\set ON_ERROR_STOP on
BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '2400s';
SET LOCAL lock_timeout = '3s';

/*
Treatment-context adapter for both eICU cohort rules in one intakeoutput scan.
Only positive-volume plasma/cryoprecipitate records at offsets 0 through the
first qualifying fibrinogen offset are counted. Orders and plans are excluded.
Raw hospital and encounter identifiers are used only inside the transaction.
*/
WITH historical_first_unit AS (
    SELECT
        p.patientunitstayid,
        p.uniquepid,
        p.hospitalid,
        p.hospitaldischargeoffset,
        p.hospitaldischargestatus,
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
        p.hospitalid,
        p.hospitaldischargeoffset,
        p.hospitaldischargestatus,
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
        'historical'::text AS cohort_rule,
        a.patientunitstayid,
        a.hospitalid,
        a.hospitaldischargeoffset,
        a.hospitaldischargestatus
    FROM historical_first_unit AS a
    WHERE a.patient_admission_rank = 1
      AND a.age >= 18

    UNION ALL

    SELECT
        'aligned'::text AS cohort_rule,
        a.patientunitstayid,
        a.hospitalid,
        a.hospitaldischargeoffset,
        a.hospitaldischargestatus
    FROM protocol_aligned_unit AS a
    WHERE a.admission_unit_rank = 1
      AND a.age >= 18
),
index_fibrinogen AS MATERIALIZED (
    SELECT DISTINCT ON (b.cohort_rule, b.patientunitstayid)
        b.cohort_rule,
        b.patientunitstayid,
        b.hospitalid,
        b.hospitaldischargestatus,
        l.labresultoffset AS cutoff_offset
    FROM base AS b
    INNER JOIN public.lab AS l
        ON l.patientunitstayid = b.patientunitstayid
       AND l.labresultoffset BETWEEN 0 AND 1440
       AND l.labname = 'fibrinogen'
    WHERE l.labresult > 20
      AND l.labresult < 200
      AND lower(trim(coalesce(l.labmeasurenamesystem, 'mg/dL'))) = 'mg/dl'
      AND b.hospitaldischargeoffset > l.labresultoffset
      AND b.hospitaldischargestatus IN ('Alive', 'Expired')
    ORDER BY b.cohort_rule, b.patientunitstayid, l.labresultoffset, l.labid
),
candidate_administrations AS MATERIALIZED (
    SELECT
        io.patientunitstayid,
        io.intakeoutputoffset,
        lower(coalesce(io.celllabel, '') || '|' || coalesce(io.cellpath, '')) AS source_text
    FROM public.intakeoutput AS io
    WHERE io.intakeoutputoffset >= 0
      AND coalesce(io.cellvaluenumeric, 0) > 0
      AND lower(coalesce(io.celllabel, '') || '|' || coalesce(io.cellpath, ''))
            !~ 'plasmalyte|plasmapheresis'
      AND lower(coalesce(io.celllabel, '') || '|' || coalesce(io.cellpath, ''))
            ~ '(^|[^a-z])(ffp|fresh frozen plasma|transfuse plasma)([^a-z]|$)|cryo|cryoprecipitate'
),
treatment AS MATERIALIZED (
    SELECT
        c.cohort_rule,
        c.patientunitstayid,
        bool_or(
            (
                a.source_text LIKE '%fresh frozen plasma%'
                OR a.source_text LIKE '%transfuse plasma%'
                OR a.source_text LIKE '%ffp%'
            )
        ) AS preindex_plasma,
        bool_or(
            a.source_text LIKE '%cryoprecipitate%'
            OR a.source_text LIKE '%cryo%'
        ) AS preindex_cryoprecipitate
    FROM index_fibrinogen AS c
    INNER JOIN candidate_administrations AS a
        ON a.patientunitstayid = c.patientunitstayid
       AND a.intakeoutputoffset <= c.cutoff_offset
    GROUP BY c.cohort_rule, c.patientunitstayid
),
ordered AS (
    SELECT
        c.cohort_rule,
        dense_rank() OVER (
            PARTITION BY c.cohort_rule ORDER BY c.hospitalid
        )::integer AS site_cluster,
        c.patientunitstayid,
        CASE WHEN c.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END::integer AS outcome,
        coalesce(t.preindex_plasma, false)::integer AS preindex_plasma,
        coalesce(t.preindex_cryoprecipitate, false)::integer AS preindex_cryoprecipitate
    FROM index_fibrinogen AS c
    LEFT JOIN treatment AS t
        ON t.cohort_rule = c.cohort_rule
       AND t.patientunitstayid = c.patientunitstayid
)
SELECT
    cohort_rule,
    site_cluster,
    outcome,
    preindex_plasma,
    preindex_cryoprecipitate,
    CASE
        WHEN preindex_plasma = 1 OR preindex_cryoprecipitate = 1
        THEN 1 ELSE 0
    END::integer AS preindex_known_hemostatic_treatment
FROM ordered
ORDER BY cohort_rule, site_cluster, patientunitstayid;

COMMIT;
