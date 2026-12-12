"""Build landmark analysis aggregates for Supplementary Figure S13.

Clinical rows are streamed from allowlisted read-only SQL into memory only.  The
script writes cohort summaries, model contrasts, histogram cells and survival
curves; it never writes an individual row, identifier, timestamp or prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import platform
import subprocess
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import scipy
import statsmodels
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.tools.sm_exceptions import ConvergenceWarning


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT
PSQL = Path(os.environ.get("HYP_PSQL") or shutil.which("psql") or "psql")
SQL = {
    "mimiciv": ROOT / "sql" / "mimiciv_f2_landmark_rows.sql",
    "mimiciii": ROOT / "sql" / "mimiciii_f2_landmark_rows.sql",
    "eicu": ROOT / "sql" / "eicu_f2_landmark_rows.sql",
}
DATABASE_ROLE = {name: "local read-only role" for name in SQL}
COHORT_LABEL = {
    "mimiciv": "MIMIC-IV",
    "mimiciii": "MIMIC-III transport",
    "eicu": "eICU",
}
REQUIRED_COLUMNS = {
    "fibrinogen_min",
    "low_fibrinogen",
    "fibrinogen_measurement_count",
    "age",
    "female",
    "mean_bp",
    "creatinine",
    "lactate",
    "invasive_ventilation",
    "outcome",
    "followup_days",
    "death_within_7d",
}
FORBIDDEN_COLUMNS = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "icustay_id",
    "patientunitstayid",
    "uniquepid",
    "hospitalid",
    "charttime",
    "deathtime",
    "dischtime",
}
REFERENCE_FIBRINOGEN = 200.0
KNOT_QUANTILES = (0.05, 0.35, 0.65, 0.95)
MIN_DISCLOSABLE_CELL = 10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    return value


def run_psql(database: str) -> pd.DataFrame:
    command = [
        str(PSQL),
        "-X",
        "-w",
        "-q",
        "--csv",
        "--set=ON_ERROR_STOP=1",
        "--dbname",
        database,
        "--file",
        str(SQL[database]),
    ]
    completed = subprocess.run(
        command,
        cwd=WORKSPACE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
        env=os.environ.copy(),
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{database} SQL failed: {completed.stderr.strip()}")
    if completed.stderr.strip():
        raise RuntimeError(
            f"Unexpected {database} SQL stderr: {completed.stderr.strip()}"
        )
    frame = pd.read_csv(io.StringIO(completed.stdout))
    if FORBIDDEN_COLUMNS.intersection(frame.columns):
        raise RuntimeError("An identifier or timestamp crossed the in-memory boundary")
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise RuntimeError(f"{database} extraction lacks columns: {sorted(missing)}")
    if frame.empty:
        raise RuntimeError(f"{database} measured landmark cohort is empty")
    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for binary in ("low_fibrinogen", "outcome", "death_within_7d"):
        observed = set(frame[binary].dropna().unique())
        if not observed.issubset({0, 1}):
            raise RuntimeError(f"{database} {binary} is not binary: {observed}")
    if frame["outcome"].nunique() != 2:
        raise RuntimeError(f"{database} has one outcome class")
    if not frame["fibrinogen_min"].between(20, 1500, inclusive="right").all():
        raise RuntimeError(f"{database} has fibrinogen outside the frozen range")
    if not frame["followup_days"].between(1 / 1440, 7.0).all():
        raise RuntimeError(f"{database} has invalid landmark follow-up")
    return frame


def analysis_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required_complete = [
        "fibrinogen_min",
        "age",
        "female",
        "invasive_ventilation",
        "outcome",
        "followup_days",
        "death_within_7d",
    ]
    use = frame.dropna(subset=required_complete).copy()
    use = use[
        use["age"].between(18, 110)
        & use["female"].isin([0, 1])
        & use["invasive_ventilation"].isin([0, 1])
    ].copy()
    if len(use) < MIN_DISCLOSABLE_CELL:
        raise RuntimeError("Too few complete landmark observations")
    return use.reset_index(drop=True)


def adjuster_matrix(
    frame: pd.DataFrame,
    medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    use = frame.copy()
    if medians is None:
        medians = {}
        for column in ("age", "mean_bp", "creatinine", "lactate"):
            value = float(use[column].median(skipna=True))
            if not np.isfinite(value):
                raise RuntimeError(f"No finite median for {column}")
            medians[column] = value
    matrix = pd.DataFrame(index=use.index)
    matrix["age_per_10y"] = (use["age"] - medians["age"]) / 10.0
    matrix["female"] = use["female"].astype(float)
    for column in ("mean_bp", "creatinine", "lactate"):
        matrix[f"{column}_missing"] = use[column].isna().astype(float)
        filled = use[column].fillna(medians[column]).astype(float)
        if column == "mean_bp":
            matrix["mean_bp_per_10"] = (filled - medians[column]) / 10.0
        else:
            matrix[f"log_{column}"] = np.log(filled) - np.log(medians[column])
    matrix["invasive_ventilation"] = use["invasive_ventilation"].astype(float)
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite adjusted design matrix")
    return matrix, medians


def frozen_knots(mimiciv: pd.DataFrame) -> np.ndarray:
    knots = np.quantile(
        mimiciv["fibrinogen_min"].to_numpy(dtype=float), KNOT_QUANTILES
    )
    if len(np.unique(np.round(knots, 8))) != 4:
        raise RuntimeError(f"Spline knots are not unique: {knots}")
    if not knots[0] < REFERENCE_FIBRINOGEN < knots[-1]:
        raise RuntimeError(
            f"Reference {REFERENCE_FIBRINOGEN} is outside boundary knots {knots}"
        )
    return knots.astype(float)


def spline_basis(values: np.ndarray, knots: np.ndarray) -> pd.DataFrame:
    inner = (float(knots[1]), float(knots[2]))
    data = {"fibrinogen_min": np.asarray(values, dtype=float)}
    formula = (
        "cr(fibrinogen_min, "
        f"knots=({inner[0]:.12g}, {inner[1]:.12g}), "
        f"lower_bound={float(knots[0]):.12g}, "
        f"upper_bound={float(knots[3]):.12g}) - 1"
    )
    matrix = patsy.dmatrix(formula, data, return_type="dataframe")
    # The unconstrained natural-spline basis spans a constant.  Retaining every
    # column together with an explicit GLM intercept is rank deficient, so use
    # one reference-coded basis column less.  Fixed knots/bounds keep this
    # transformation identical in all cohorts and prediction grids.
    matrix = matrix.iloc[:, :-1]
    matrix.columns = [f"spline_{i + 1}" for i in range(matrix.shape[1])]
    return matrix.reset_index(drop=True)


def fit_continuous_curve(
    cohort: str,
    frame: pd.DataFrame,
    knots: np.ndarray,
    grid: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    use = analysis_frame(frame)
    adjusters, medians = adjuster_matrix(use)
    basis = spline_basis(use["fibrinogen_min"].to_numpy(dtype=float), knots)
    design = sm.add_constant(pd.concat([basis, adjusters], axis=1), has_constant="add")
    retained_columns = ["const"] + [
        column
        for column in design.columns
        if column != "const" and float(design[column].std(ddof=0)) > 1e-12
    ]
    design = design[retained_columns]
    design_array = design.to_numpy(dtype=float)
    if np.linalg.matrix_rank(design_array) != design_array.shape[1]:
        raise RuntimeError(f"{cohort} adjusted spline design is rank deficient")
    result = sm.GLM(
        use["outcome"].astype(int).to_numpy(),
        design,
        family=sm.families.Binomial(link=sm.families.links.Logit()),
    ).fit(maxiter=200, cov_type="HC3")
    if not result.converged:
        raise RuntimeError(f"{cohort} spline GLM did not converge")
    covariance = np.asarray(result.cov_params(), dtype=float)
    if not np.isfinite(covariance).all():
        raise RuntimeError(f"{cohort} spline GLM covariance is not finite")

    template = pd.DataFrame(
        {
            "age": np.repeat(medians["age"], len(grid)),
            "female": np.zeros(len(grid)),
            "mean_bp": np.repeat(medians["mean_bp"], len(grid)),
            "creatinine": np.repeat(medians["creatinine"], len(grid)),
            "lactate": np.repeat(medians["lactate"], len(grid)),
            "invasive_ventilation": np.zeros(len(grid)),
        }
    )
    grid_adjusters, _ = adjuster_matrix(template, medians)
    grid_design = sm.add_constant(
        pd.concat([spline_basis(grid, knots), grid_adjusters], axis=1),
        has_constant="add",
    ).reindex(columns=design.columns)
    reference = template.iloc[[0]].copy()
    reference["fibrinogen_min"] = REFERENCE_FIBRINOGEN
    reference_adjusters, _ = adjuster_matrix(reference, medians)
    reference_design = sm.add_constant(
        pd.concat(
            [
                spline_basis(np.array([REFERENCE_FIBRINOGEN]), knots),
                reference_adjusters,
            ],
            axis=1,
        ),
        has_constant="add",
    ).reindex(columns=design.columns)
    differences = grid_design.to_numpy(dtype=float) - reference_design.to_numpy(
        dtype=float
    )[0]
    log_or = differences @ np.asarray(result.params, dtype=float)
    variances = np.einsum("ij,jk,ik->i", differences, covariance, differences)
    standard_error = np.sqrt(np.clip(variances, 0.0, None))
    z = float(norm.ppf(0.975))
    curve = pd.DataFrame(
        {
            "cohort": cohort,
            "fibrinogen_mg_dl": grid,
            "odds_ratio": np.exp(log_or),
            "lower_95": np.exp(log_or - z * standard_error),
            "upper_95": np.exp(log_or + z * standard_error),
            "reference_mg_dl": REFERENCE_FIBRINOGEN,
            "n": len(use),
            "events": int(use["outcome"].sum()),
        }
    )
    diagnostics = {
        "n": len(use),
        "events": int(use["outcome"].sum()),
        "converged": bool(result.converged),
        "iterations": int(result.fit_history.get("iteration", -1)),
        "deviance": float(result.deviance),
        "aic": float(result.aic),
        "condition_number": float(np.linalg.cond(design_array)),
        "retained_design_columns": list(design.columns),
        "adjuster_medians": medians,
    }
    return curve, diagnostics


def histogram_rows(
    cohort: str,
    frame: pd.DataFrame,
    lower: float,
    upper: float,
    bins: int = 30,
) -> pd.DataFrame:
    values = frame["fibrinogen_min"].to_numpy(dtype=float)
    values = values[(values >= lower) & (values <= upper)]
    counts, edges = np.histogram(values, bins=np.linspace(lower, upper, bins + 1))
    widths = np.diff(edges)
    total = int(counts.sum())
    rows = pd.DataFrame(
        {
            "cohort": cohort,
            "bin_lower_mg_dl": edges[:-1],
            "bin_upper_mg_dl": edges[1:],
            "bin_mid_mg_dl": (edges[:-1] + edges[1:]) / 2.0,
            "count": counts.astype(int),
            "density": counts / np.maximum(total * widths, 1.0),
        }
    )
    rows = rows[rows["count"] >= MIN_DISCLOSABLE_CELL].copy()
    if rows.empty:
        raise RuntimeError(f"{cohort} has no disclosure-safe histogram cells")
    return rows


def km_curve(
    cohort: str,
    group: str,
    durations: np.ndarray,
    events: np.ndarray,
    grid: np.ndarray,
) -> pd.DataFrame:
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    if len(durations) < MIN_DISCLOSABLE_CELL or events.sum() < MIN_DISCLOSABLE_CELL:
        raise RuntimeError(f"{cohort}/{group} has a small survival cell")
    event_times = np.unique(durations[events == 1])
    survival = 1.0
    greenwood = 0.0
    event_state: list[tuple[float, float, float, float]] = []
    z = float(norm.ppf(0.975))
    for time in event_times:
        at_risk = int(np.sum(durations >= time))
        deaths = int(np.sum((durations == time) & (events == 1)))
        if at_risk <= 0 or deaths <= 0:
            continue
        survival *= 1.0 - deaths / at_risk
        if at_risk > deaths:
            greenwood += deaths / (at_risk * (at_risk - deaths))
        if 0.0 < survival < 1.0 and greenwood > 0.0:
            loglog = np.log(-np.log(survival))
            se = np.sqrt(greenwood) / abs(np.log(survival))
            lower = np.exp(-np.exp(loglog + z * se))
            upper = np.exp(-np.exp(loglog - z * se))
        else:
            lower = survival
            upper = survival
        event_state.append((float(time), survival, lower, upper))
    rows: list[dict[str, Any]] = []
    for time in grid:
        eligible = [state for state in event_state if state[0] <= time]
        if eligible:
            _, survival_at_time, lower, upper = eligible[-1]
        else:
            survival_at_time = lower = upper = 1.0
        rows.append(
            {
                "cohort": cohort,
                "group": group,
                "time_days": float(time),
                "survival": float(survival_at_time),
                "lower_95": float(lower),
                "upper_95": float(upper),
                "n_risk": int(np.sum(durations >= time)),
            }
        )
    return pd.DataFrame(rows)


def fit_survival(
    cohort: str, frame: pd.DataFrame, grid: np.ndarray
) -> tuple[pd.DataFrame, dict[str, Any]]:
    use = analysis_frame(frame)
    group_summary = (
        use.groupby("low_fibrinogen", observed=True)
        .agg(n=("outcome", "size"), deaths_7d=("death_within_7d", "sum"))
        .reset_index()
    )
    if len(group_summary) != 2:
        raise RuntimeError(f"{cohort} lacks both fibrinogen groups")
    if (group_summary[["n", "deaths_7d"]].min(axis=0) < MIN_DISCLOSABLE_CELL).any():
        raise RuntimeError(f"{cohort} has a disclosure-small survival group")
    curves = []
    labels = {0: "Normal: all measurements >=200 mg/dL", 1: "Low: any <200 mg/dL"}
    for code, label in labels.items():
        subset = use[use["low_fibrinogen"] == code]
        curves.append(
            km_curve(
                cohort,
                label,
                subset["followup_days"].to_numpy(dtype=float),
                subset["death_within_7d"].to_numpy(dtype=int),
                grid,
            )
        )
    adjusters, medians = adjuster_matrix(use)
    exog = pd.concat(
        [use[["low_fibrinogen"]].astype(float).reset_index(drop=True), adjusters],
        axis=1,
    )
    retained_columns = [
        column for column in exog.columns if float(exog[column].std(ddof=0)) > 1e-12
    ]
    exog = exog[retained_columns]
    if "low_fibrinogen" not in exog.columns:
        raise RuntimeError(f"{cohort} low-fibrinogen group has zero variance")
    exog_array = exog.to_numpy(dtype=float)
    if np.linalg.matrix_rank(exog_array) != exog_array.shape[1]:
        raise RuntimeError(f"{cohort} Cox design is rank deficient")
    model = PHReg(
        use["followup_days"].to_numpy(dtype=float),
        exog_array,
        status=use["death_within_7d"].to_numpy(dtype=int),
        ties="efron",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        result = model.fit(disp=0, method="bfgs", maxiter=500)
    convergence_warnings = [
        warning for warning in caught if issubclass(warning.category, ConvergenceWarning)
    ]
    mle_retvals = getattr(result, "mle_retvals", {})
    if convergence_warnings or mle_retvals.get("converged") is False:
        messages = [str(warning.message) for warning in convergence_warnings]
        raise RuntimeError(f"{cohort} Cox model did not converge: {messages}")
    if not np.isfinite(result.params).all() or not np.isfinite(result.cov_params()).all():
        raise RuntimeError(f"{cohort} Cox estimates are not finite")
    low_index = retained_columns.index("low_fibrinogen")
    coefficient = float(result.params[low_index])
    confidence = np.asarray(result.conf_int(), dtype=float)[low_index]
    summary = {
        "n": len(use),
        "deaths_7d": int(use["death_within_7d"].sum()),
        "low_n": int((use["low_fibrinogen"] == 1).sum()),
        "low_deaths_7d": int(
            use.loc[use["low_fibrinogen"] == 1, "death_within_7d"].sum()
        ),
        "normal_n": int((use["low_fibrinogen"] == 0).sum()),
        "normal_deaths_7d": int(
            use.loc[use["low_fibrinogen"] == 0, "death_within_7d"].sum()
        ),
        "adjusted_hazard_ratio": float(np.exp(coefficient)),
        "lower_95": float(np.exp(confidence[0])),
        "upper_95": float(np.exp(confidence[1])),
        "p_value": float(result.pvalues[low_index]),
        "converged": True,
        "condition_number": float(np.linalg.cond(exog_array)),
        "retained_design_columns": retained_columns,
        "adjuster_medians": medians,
    }
    return pd.concat(curves, ignore_index=True), summary


def cohort_qa(database: str, frame: pd.DataFrame) -> dict[str, Any]:
    exposure = frame["fibrinogen_min"].astype(float)
    missingness = {
        column: float(frame[column].isna().mean())
        for column in ("age", "female", "mean_bp", "creatinine", "lactate")
    }
    return {
        "database": database,
        "cohort": COHORT_LABEL[database],
        "n": len(frame),
        "subsequent_in_hospital_deaths": int(frame["outcome"].sum()),
        "low_n": int(frame["low_fibrinogen"].sum()),
        "normal_n": int((frame["low_fibrinogen"] == 0).sum()),
        "seven_day_deaths": int(frame["death_within_7d"].sum()),
        "fibrinogen_quantiles_mg_dl": {
            str(q): float(exposure.quantile(q)) for q in (0, 0.01, 0.05, 0.5, 0.95, 0.99, 1)
        },
        "measurement_count_quantiles": {
            str(q): float(frame["fibrinogen_measurement_count"].quantile(q))
            for q in (0, 0.5, 0.95, 1)
        },
        "missingness_fraction": missingness,
        "followup_days_min": float(frame["followup_days"].min()),
        "followup_days_max": float(frame["followup_days"].max()),
    }


def write_cohort_aggregate(
    path: Path,
    current: pd.DataFrame,
    append_existing: bool,
) -> None:
    combined = current.copy()
    if append_existing and path.exists():
        existing = pd.read_csv(path)
        if "cohort" not in existing or "cohort" not in current:
            raise RuntimeError(f"Cannot cohort-merge {path}")
        replace = set(current["cohort"].astype(str))
        existing = existing[~existing["cohort"].astype(str).isin(replace)]
        combined = pd.concat([existing, current], ignore_index=True)
    combined.to_csv(path, index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--databases",
        nargs="+",
        choices=tuple(SQL),
        default=["mimiciv", "mimiciii", "eicu"],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "gate4a_real" / "f2_acidemia_exact",
    )
    parser.add_argument(
        "--reference-manifest",
        type=Path,
        default=None,
        help="Previously frozen MIMIC-IV manifest for an external-only append run.",
    )
    parser.add_argument(
        "--append-existing",
        action="store_true",
        help="Merge current cohort aggregates into an existing output directory.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not PSQL.exists():
        raise RuntimeError(f"psql not found: {PSQL}")

    frames: dict[str, pd.DataFrame] = {}
    for database in args.databases:
        print(f"Reading {database} landmark rows into memory only ...", flush=True)
        frames[database] = run_psql(database)
        print(
            f"{database}: n={len(frames[database])}, "
            f"events={int(frames[database]['outcome'].sum())}",
            flush=True,
        )
    reference_payload: dict[str, Any] = {}
    if "mimiciv" in frames:
        knots = frozen_knots(analysis_frame(frames["mimiciv"]))
        mimiciv_values = frames["mimiciv"]["fibrinogen_min"].to_numpy(dtype=float)
        plot_lower = float(max(20.000001, np.quantile(mimiciv_values, 0.01)))
        plot_upper = float(min(800.0, np.quantile(mimiciv_values, 0.99)))
    elif args.reference_manifest is not None:
        reference_payload = json.loads(
            args.reference_manifest.read_text(encoding="utf-8")
        )
        if "mimiciv" not in reference_payload.get("databases", []):
            raise RuntimeError("Reference manifest does not contain MIMIC-IV")
        knots = np.asarray(reference_payload["spline_knots_mg_dl"], dtype=float)
        plot_lower, plot_upper = map(
            float, reference_payload["plot_support_mg_dl"]
        )
    else:
        raise RuntimeError(
            "MIMIC-IV or --reference-manifest is required to freeze spline knots"
        )
    if not plot_lower < REFERENCE_FIBRINOGEN < plot_upper:
        raise RuntimeError("Frozen Supplementary Figure S13 curve support does not contain 200 mg/dL")
    continuous_grid = np.linspace(plot_lower, plot_upper, 121)
    survival_grid = np.linspace(0.0, 7.0, 141)

    curves = []
    histograms = []
    survival_curves = []
    qa = {}
    diagnostics = {}
    survival_summaries = []
    for database, raw in frames.items():
        label = COHORT_LABEL[database]
        qa[database] = cohort_qa(database, raw)
        curve, curve_diagnostics = fit_continuous_curve(
            label, raw, knots, continuous_grid
        )
        curves.append(curve)
        diagnostics[database] = curve_diagnostics
        histograms.append(histogram_rows(label, raw, plot_lower, plot_upper))
        km, survival_summary = fit_survival(label, raw, survival_grid)
        survival_curves.append(km)
        survival_summaries.append({"cohort": label, **survival_summary})

    write_cohort_aggregate(
        args.output_dir / "f2_continuous_or_curve.csv",
        pd.concat(curves, ignore_index=True),
        args.append_existing,
    )
    write_cohort_aggregate(
        args.output_dir / "f2_fibrinogen_histogram.csv",
        pd.concat(histograms, ignore_index=True),
        args.append_existing,
    )
    write_cohort_aggregate(
        args.output_dir / "f2_km_curve.csv",
        pd.concat(survival_curves, ignore_index=True),
        args.append_existing,
    )
    write_cohort_aggregate(
        args.output_dir / "f2_survival_summary.csv",
        pd.DataFrame(survival_summaries),
        args.append_existing,
    )
    existing_manifest: dict[str, Any] = {}
    existing_manifest_path = args.output_dir / "f2_manifest.json"
    if args.append_existing and existing_manifest_path.exists():
        existing_manifest = json.loads(
            existing_manifest_path.read_text(encoding="utf-8")
        )
    existing_databases = list(existing_manifest.get("databases", []))
    combined_databases = list(dict.fromkeys([*existing_databases, *frames.keys()]))
    combined_qa = dict(existing_manifest.get("qa", {}))
    combined_qa.update(qa)
    combined_diagnostics = dict(
        existing_manifest.get("continuous_model_diagnostics", {})
    )
    combined_diagnostics.update(diagnostics)
    combined_sql_hashes = dict(existing_manifest.get("sql_sha256", {}))
    combined_sql_hashes.update({name: sha256(SQL[name]) for name in frames})
    manifest = {
        "analysis": "Supplementary Figure S13 for early ICU fibrinogen",
        "role": "descriptive measured-cohort association after a 24-hour landmark",
        "databases": combined_databases,
        "database_roles": {name: DATABASE_ROLE[name] for name in combined_databases},
        "external_outcomes_used_for_tuning": False,
        "reference_fibrinogen_mg_dl": REFERENCE_FIBRINOGEN,
        "mimiciv_outcome_blind_knot_quantiles": KNOT_QUANTILES,
        "spline_knots_mg_dl": knots,
        "plot_support_mg_dl": [plot_lower, plot_upper],
        "adjustment": [
            "age_per_10y",
            "female",
            "mean_bp_per_10",
            "log_creatinine",
            "log_lactate",
            "invasive_ventilation",
            "mean_bp_missing",
            "creatinine_missing",
            "lactate_missing",
        ],
        "qa": combined_qa,
        "continuous_model_diagnostics": combined_diagnostics,
        "sql_sha256": combined_sql_hashes,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "patsy": patsy.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "row_level_artifacts_written": False,
        "small_cell_threshold": MIN_DISCLOSABLE_CELL,
    }
    (args.output_dir / "f2_manifest.json").write_text(
        json.dumps(json_safe(manifest), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for frame in frames.values():
        del frame
    print(f"Wrote aggregate Supplementary Figure S13 sources to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
