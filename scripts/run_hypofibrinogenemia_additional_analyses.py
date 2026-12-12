#!/usr/bin/env python3
"""Run bounded additional analyses for the hypofibrinogenemia study.

The script performs no database writes and persists no patient-level rows,
identifiers, dates, site identifiers, or predictions. MIMIC-IV alone supplies
all fitted probability mappings and thresholds. eICU is evaluation-only.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


SEED = 42
BOOTSTRAPS = 1000
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT
PSQL = Path(os.environ.get("HYP_PSQL") or shutil.which("psql") or "psql")
PYTHON_ENV = Path(sys.prefix)
OUTPUT = ROOT / "outputs" / "gate4a_additional_20260831"
SQL = {
    "mimiciv_model": ROOT / "sql" / "comparators" / "mimiciv_hypofibrinogenemia_model_rows.sql",
    "eicu_model": ROOT / "sql" / "comparators" / "eicu_hypofibrinogenemia_model_rows.sql",
    "eicu_treatment": ROOT / "sql" / "eicu_hypofibrinogenemia_treatment_rows.sql",
}
LOCK = {
    "full_ensemble": ROOT / "outputs" / "gate4a_real" / "full" / "locked_model.pkl",
    "mini_model": ROOT / "outputs" / "gate4a_real" / "compact" / "locked_model.pkl",
}
LOCK_METADATA = {
    "full_ensemble": ROOT / "outputs" / "gate4a_real" / "full" / "locked_model_metadata.json",
    "mini_model": ROOT / "outputs" / "gate4a_real" / "compact" / "locked_model_metadata.json",
}

FULL_FEATURES = [
    "age", "female", "hours_to_hypofibrinogenemia", "index_fibrinogen",
    "hemoglobin", "platelet", "wbc", "albumin", "bicarbonate", "bun",
    "calcium", "chloride", "creatinine", "sodium", "potassium",
    "bilirubin", "lactate", "pt", "ptt", "heart_rate", "mean_bp",
    "resp_rate", "spo2", "invasive_ventilation",
]
MINI_FEATURES = [
    "bicarbonate", "index_fibrinogen", "invasive_ventilation", "chloride",
    "albumin", "sodium", "ptt", "spo2", "bilirubin", "bun", "lactate",
    "creatinine", "heart_rate",
]
MODEL_LABELS = {
    "full_ensemble": "Locked full ensemble",
    "mini_model": "Mini-model (compact 13-variable ensemble)",
    "penalized_logistic": "L2-penalized logistic regression",
    "sofa": "Available-at-index SOFA-compatible",
}
EXPECTED_EICU = {
    "n": 2132,
    "events": 420,
    "full_auroc": 0.8762502781486425,
    "mini_auroc": 0.864376112594571,
}
EXPECTED_MIMICIV_TEST = {
    "n": 1596,
    "events": 231,
    "full_auroc": 0.9126143697572268,
    "mini_auroc": 0.9061446490017919,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def stream_sql(database: str, path: Path, variables: dict[str, str] | None = None) -> pd.DataFrame:
    command = [
        str(PSQL), "-X", "-w", "-q", "--csv", "--set=ON_ERROR_STOP=1",
        "--dbname=" + database,
    ]
    for key, value in (variables or {}).items():
        command.append("--set=" + key + "=" + value)
    command.append("--file=" + str(path))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
        env=os.environ.copy(),
    )
    if completed.returncode:
        raise RuntimeError(database + " SQL failed: " + completed.stderr.strip())
    if completed.stderr.strip():
        raise RuntimeError(database + " SQL emitted stderr: " + completed.stderr.strip())
    frame = pd.read_csv(io.StringIO(completed.stdout))
    forbidden = {
        "subject_id", "hadm_id", "stay_id", "icustay_id", "patientunitstayid",
        "uniquepid", "hospitalid", "charttime", "cutoff_time", "cutoff_offset",
    }
    if forbidden.intersection(frame.columns):
        raise RuntimeError("An identifier or source time crossed the in-memory boundary")
    if frame.empty or frame["outcome"].nunique() != 2:
        raise RuntimeError(database + " cohort is empty or single-class")
    return frame


def split_positions(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.arange(len(y))
    fitcal, test = train_test_split(
        positions, test_size=0.25, random_state=SEED, stratify=y
    )
    fit, calibration = train_test_split(
        fitcal, test_size=0.20, random_state=SEED, stratify=y[fitcal]
    )
    return np.asarray(fit), np.asarray(calibration), np.asarray(test)


def estimator_probability(estimator: Any, x: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        predicted = estimator.predict_proba(x)
        return np.asarray(predicted[:, 1], dtype=float)
    score = np.asarray(estimator.decision_function(x), dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(score, -50, 50)))


def selected_probability(lock: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    features = list(lock["features"])
    x = frame[features].astype(float)
    component = [
        estimator_probability(lock["winner_models"][name], x)
        for name in lock["locked_components"]
    ]
    return np.mean(np.vstack(component), axis=0)


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.nanargmax(f1))])


def calibration_parameters(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    logit = np.log(np.clip(p, 1e-8, 1 - 1e-8) / np.clip(1 - p, 1e-8, 1))

    def objective(beta: np.ndarray) -> float:
        eta = np.clip(beta[0] + beta[1] * logit, -40, 40)
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    result = minimize(objective, np.array([0.0, 1.0]), method="BFGS")
    if not np.isfinite(result.fun):
        return math.nan, math.nan
    return float(result.x[0]), float(result.x[1])


def metric_set(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    ranking: np.ndarray | None = None,
) -> dict[str, float | int]:
    rank = p if ranking is None else ranking
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    intercept, slope = calibration_parameters(y, p)
    return {
        "n": int(len(y)),
        "events": int(y.sum()),
        "event_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, rank)),
        "auprc": float(average_precision_score(y, rank)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else math.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else math.nan,
        "ppv": float(tp / (tp + fp)) if tp + fp else math.nan,
        "npv": float(tn / (tn + fn)) if tn + fn else math.nan,
        "f1": float(f1_score(y, pred)),
    }


def basic_metrics(
    y: np.ndarray,
    p: np.ndarray,
    ranking: np.ndarray,
) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(y, ranking)),
        "auprc": float(average_precision_score(y, ranking)),
        "brier": float(brier_score_loss(y, p)),
    }


def percentile(values: list[float]) -> tuple[float, float]:
    array = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    return float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))


def bootstrap_indices(
    y: np.ndarray,
    groups: np.ndarray | None,
    replicates: int = BOOTSTRAPS,
) -> list[np.ndarray]:
    rng = np.random.RandomState(SEED)
    draws: list[np.ndarray] = []
    if groups is None:
        while len(draws) < replicates:
            index = rng.randint(0, len(y), len(y))
            if np.unique(y[index]).size == 2:
                draws.append(index)
        return draws
    unique_groups = np.unique(groups)
    group_rows = {group: np.flatnonzero(groups == group) for group in unique_groups}
    while len(draws) < replicates:
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        index = np.concatenate([group_rows[group] for group in sampled])
        if np.unique(y[index]).size == 2:
            draws.append(index)
    return draws


def add_bootstrap_intervals(
    point: dict[str, float | int],
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    ranking: np.ndarray,
    draws: list[np.ndarray],
) -> dict[str, float | int]:
    store = {name: [] for name in ("auroc", "auprc", "brier")}
    for index in draws:
        result = basic_metrics(y[index], p[index], ranking[index])
        for name in store:
            store[name].append(float(result[name]))
    output = dict(point)
    for name, values in store.items():
        low, high = percentile(values)
        output[name + "_low"] = low
        output[name + "_high"] = high
    output["bootstrap_replicates"] = len(draws)
    return output


def paired_difference(
    cohort: str,
    reference: str,
    comparator: str,
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    rankings: dict[str, np.ndarray],
    thresholds: dict[str, float],
    draws: list[np.ndarray],
    bootstrap_unit: str,
) -> dict[str, Any]:
    reference_point = metric_set(
        y, predictions[reference], thresholds[reference], rankings[reference]
    )
    comparator_point = metric_set(
        y, predictions[comparator], thresholds[comparator], rankings[comparator]
    )
    row: dict[str, Any] = {
        "cohort": cohort,
        "reference": MODEL_LABELS[reference],
        "comparator": MODEL_LABELS[comparator],
        "bootstrap_unit": bootstrap_unit,
        "bootstrap_replicates": len(draws),
    }
    for name in ("auroc", "auprc", "brier"):
        values = []
        for index in draws:
            a = basic_metrics(
                y[index], predictions[reference][index], rankings[reference][index]
            )[name]
            b = basic_metrics(
                y[index], predictions[comparator][index], rankings[comparator][index]
            )[name]
            values.append(float(a) - float(b))
        low, high = percentile(values)
        array = np.asarray(values)
        row["delta_" + name] = float(reference_point[name]) - float(comparator_point[name])
        row["delta_" + name + "_low"] = low
        row["delta_" + name + "_high"] = high
        row["delta_" + name + "_p"] = min(
            1.0, 2 * min(float(np.mean(array <= 0)), float(np.mean(array >= 0)))
        )
    return row


def curve_rows(
    cohort: str,
    model: str,
    y: np.ndarray,
    ranking: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fpr, tpr, _ = roc_curve(y, ranking)
    rows.extend({
        "cohort": cohort, "model": MODEL_LABELS[model], "curve": "ROC",
        "x": float(x), "y": float(z),
    } for x, z in zip(fpr, tpr))
    precision, recall, _ = precision_recall_curve(y, ranking)
    rows.extend({
        "cohort": cohort, "model": MODEL_LABELS[model], "curve": "PRC",
        "x": float(x), "y": float(z),
    } for x, z in zip(recall, precision))
    return rows


def evaluate_eicu(
    cohort_label: str,
    frame: pd.DataFrame,
    locks: dict[str, dict[str, Any]],
    logistic_model: Any,
    thresholds: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    y = frame["outcome"].astype(int).to_numpy()
    predictions = {
        "full_ensemble": selected_probability(locks["full_ensemble"], frame),
        "mini_model": selected_probability(locks["mini_model"], frame),
        "penalized_logistic": estimator_probability(
            logistic_model, frame[FULL_FEATURES].astype(float)
        ),
    }
    rankings = dict(predictions)
    groups = frame["site_cluster"].astype(int).to_numpy()
    draws = bootstrap_indices(y, groups)
    metric_rows = []
    for model in predictions:
        point = metric_set(y, predictions[model], thresholds[model], rankings[model])
        point = add_bootstrap_intervals(
            point, y, predictions[model], thresholds[model], rankings[model], draws
        )
        metric_rows.append({
            "cohort": cohort_label,
            "model": MODEL_LABELS[model],
            "bootstrap_unit": "hospital",
            **point,
        })
    difference_rows = [
        paired_difference(
            cohort_label, "full_ensemble", comparator, y, predictions, rankings,
            thresholds, draws, "hospital",
        )
        for comparator in ("mini_model", "penalized_logistic")
    ]
    treatment_rows: list[dict[str, Any]] = []
    for subset_label, keep in (
        ("All eligible", np.ones(len(frame), dtype=bool)),
        ("No documented pre-index plasma/cryoprecipitate", frame["preindex_known_hemostatic_treatment"].to_numpy() == 0),
        ("Documented pre-index plasma/cryoprecipitate", frame["preindex_known_hemostatic_treatment"].to_numpy() == 1),
    ):
        ys = y[keep]
        sites = groups[keep]
        safe_to_report = len(ys) >= 50 and int(ys.sum()) >= 10 and int((1 - ys).sum()) >= 10
        for model in predictions:
            row: dict[str, Any] = {
                "cohort": cohort_label,
                "subset": subset_label,
                "model": MODEL_LABELS[model],
                "n": int(len(ys)),
                "events": int(ys.sum()),
                "reportable": safe_to_report,
            }
            if safe_to_report:
                ps = predictions[model][keep]
                result = metric_set(ys, ps, thresholds[model], ps)
                subset_draws = bootstrap_indices(ys, sites)
                result = add_bootstrap_intervals(
                    result, ys, ps, thresholds[model], ps, subset_draws
                )
                row.update(result)
            treatment_rows.append(row)
    sizes = frame.groupby("site_cluster", observed=True)["outcome"].agg(["size", "sum"])
    site_summary = [{
        "cohort": cohort_label,
        "hospital_clusters": int(len(sizes)),
        "median_cluster_n": float(sizes["size"].median()),
        "q1_cluster_n": float(sizes["size"].quantile(0.25)),
        "q3_cluster_n": float(sizes["size"].quantile(0.75)),
        "clusters_with_n_ge_20": int((sizes["size"] >= 20).sum()),
        "clusters_with_both_outcome_classes": int(((sizes["sum"] > 0) & (sizes["sum"] < sizes["size"])).sum()),
        "preindex_treatment_n": int(frame["preindex_known_hemostatic_treatment"].sum()),
        "preindex_plasma_n": int(frame["preindex_plasma"].sum()),
        "preindex_cryoprecipitate_n": int(frame["preindex_cryoprecipitate"].sum()),
    }]
    curves = []
    for model in predictions:
        curves.extend(curve_rows(cohort_label, model, y, rankings[model]))
    return metric_rows, difference_rows, treatment_rows, site_summary + curves


def main() -> int:
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with LOCK["full_ensemble"].open("rb") as handle:
        full_lock = pickle.load(handle)
    with LOCK["mini_model"].open("rb") as handle:
        mini_lock = pickle.load(handle)
    locks = {"full_ensemble": full_lock, "mini_model": mini_lock}
    if list(full_lock["features"]) != FULL_FEATURES:
        raise RuntimeError("Full-model feature contract changed")
    if list(mini_lock["features"]) != MINI_FEATURES:
        raise RuntimeError("Mini-model feature contract changed")

    logistic_name = "Logistic Regression(C=10.0)"
    if logistic_name not in full_lock["winner_models"]:
        raise RuntimeError("Prespecified development-only logistic family winner is absent")
    logistic_model = full_lock["winner_models"][logistic_name]

    mimiciv = stream_sql("mimiciv", SQL["mimiciv_model"])
    required_sofa = {"split_bucket", "outcome", "available_at_index_sofa", "sofa_components_observed"}
    if required_sofa.difference(mimiciv.columns):
        raise RuntimeError("Integrated model/SOFA extraction lacks required fields")
    sofa = mimiciv[list(required_sofa)].copy()

    y4 = mimiciv["outcome"].astype(int).to_numpy()
    fit, calibration, test = split_positions(y4)
    sofa_mapping = LogisticRegression(
        C=1.0e6, solver="lbfgs", max_iter=2000, random_state=SEED
    )
    sofa_mapping.fit(
        sofa.iloc[fit][["available_at_index_sofa"]].astype(float), y4[fit]
    )

    calibration_predictions = {
        "full_ensemble": selected_probability(full_lock, mimiciv.iloc[calibration]),
        "mini_model": selected_probability(mini_lock, mimiciv.iloc[calibration]),
        "penalized_logistic": estimator_probability(
            logistic_model, mimiciv.iloc[calibration][FULL_FEATURES].astype(float)
        ),
        "sofa": sofa_mapping.predict_proba(
            sofa.iloc[calibration][["available_at_index_sofa"]].astype(float)
        )[:, 1],
    }
    thresholds = {
        "full_ensemble": float(full_lock["threshold"]),
        "mini_model": float(mini_lock["threshold"]),
        "penalized_logistic": choose_threshold(
            y4[calibration], calibration_predictions["penalized_logistic"]
        ),
        "sofa": choose_threshold(y4[calibration], calibration_predictions["sofa"]),
    }

    test_frame = mimiciv.iloc[test].reset_index(drop=True)
    test_sofa = sofa.iloc[test].reset_index(drop=True)
    y_test = test_frame["outcome"].astype(int).to_numpy()
    predictions = {
        "full_ensemble": selected_probability(full_lock, test_frame),
        "mini_model": selected_probability(mini_lock, test_frame),
        "penalized_logistic": estimator_probability(
            logistic_model, test_frame[FULL_FEATURES].astype(float)
        ),
        "sofa": sofa_mapping.predict_proba(
            test_sofa[["available_at_index_sofa"]].astype(float)
        )[:, 1],
    }
    rankings = dict(predictions)
    rankings["sofa"] = test_sofa["available_at_index_sofa"].astype(float).to_numpy()
    mimiciv_reproduction = {
        "n": int(len(y_test)) == EXPECTED_MIMICIV_TEST["n"],
        "events": int(y_test.sum()) == EXPECTED_MIMICIV_TEST["events"],
        "full_auroc": abs(
            roc_auc_score(y_test, predictions["full_ensemble"])
            - EXPECTED_MIMICIV_TEST["full_auroc"]
        ) <= 1e-12,
        "mini_auroc": abs(
            roc_auc_score(y_test, predictions["mini_model"])
            - EXPECTED_MIMICIV_TEST["mini_auroc"]
        ) <= 1e-12,
    }
    if not all(mimiciv_reproduction.values()):
        raise RuntimeError(
            "Integrated MIMIC-IV extraction changed the frozen model cohort/features: "
            + repr(mimiciv_reproduction)
        )
    patient_draws = bootstrap_indices(y_test, None)
    metric_rows: list[dict[str, Any]] = []
    difference_rows: list[dict[str, Any]] = []
    curve_source: list[dict[str, Any]] = []
    for model in predictions:
        point = metric_set(y_test, predictions[model], thresholds[model], rankings[model])
        point = add_bootstrap_intervals(
            point, y_test, predictions[model], thresholds[model], rankings[model], patient_draws
        )
        metric_rows.append({
            "cohort": "MIMIC-IV internal test",
            "model": MODEL_LABELS[model],
            "bootstrap_unit": "patient",
            **point,
        })
        curve_source.extend(curve_rows("MIMIC-IV internal test", model, y_test, rankings[model]))
    for comparator in ("mini_model", "penalized_logistic", "sofa"):
        difference_rows.append(paired_difference(
            "MIMIC-IV internal test", "full_ensemble", comparator, y_test,
            predictions, rankings, thresholds, patient_draws, "patient",
        ))

    sofa_coverage = {
        "cohort": "MIMIC-IV full cohort",
        "n": int(len(sofa)),
        "mean_components_observed": float(sofa["sofa_components_observed"].mean()),
        "median_components_observed": float(sofa["sofa_components_observed"].median()),
        "q1_components_observed": float(sofa["sofa_components_observed"].quantile(0.25)),
        "q3_components_observed": float(sofa["sofa_components_observed"].quantile(0.75)),
        "complete_n": int((sofa["sofa_components_observed"] == 6).sum()),
        "complete_fraction": float((sofa["sofa_components_observed"] == 6).mean()),
    }
    sofa_mapping_summary = {
        "training_cohort": "MIMIC-IV 60% model-fitting partition only",
        "intercept": float(sofa_mapping.intercept_[0]),
        "coefficient": float(sofa_mapping.coef_[0, 0]),
        "urine_output_component": "excluded to prevent crossing t0",
    }
    checkpoint_hashes = {
        "mimiciv_integrated_model_sofa_sql": sha256(SQL["mimiciv_model"]),
        "full_lock": sha256(LOCK["full_ensemble"]),
        "mini_lock": sha256(LOCK["mini_model"]),
    }
    pd.DataFrame(metric_rows).to_csv(
        OUTPUT / "checkpoint_mimiciv_metrics.csv", index=False
    )
    pd.DataFrame(difference_rows).to_csv(
        OUTPUT / "checkpoint_mimiciv_paired_comparisons.csv", index=False
    )
    pd.DataFrame(curve_source).to_csv(
        OUTPUT / "checkpoint_mimiciv_curve_source_data.csv", index=False
    )
    pd.DataFrame([sofa_coverage]).to_csv(
        OUTPUT / "sofa_component_coverage.csv", index=False
    )
    (OUTPUT / "checkpoint_mimiciv_state.json").write_text(
        json.dumps(safe({
            "status": "PASS",
            "thresholds": thresholds,
            "mimiciv_locked_model_reproduction": mimiciv_reproduction,
            "sofa_mapping": sofa_mapping_summary,
            "hashes": checkpoint_hashes,
            "contains_patient_level_rows": False,
            "contains_row_predictions": False,
        }), indent=2),
        encoding="utf-8",
    )

    eicu_historical = stream_sql(
        "eicu", SQL["eicu_model"], {"cohort_mode": "historical"}
    )
    eicu_aligned = stream_sql(
        "eicu", SQL["eicu_model"], {"cohort_mode": "aligned"}
    )
    required_external = {
        "site_cluster", "cohort_rule", *FULL_FEATURES,
    }
    for label, frame in (("historical", eicu_historical), ("aligned", eicu_aligned)):
        missing = required_external.difference(frame.columns)
        if missing:
            raise RuntimeError(label + " eICU extraction lacks " + repr(sorted(missing)))

    treatment_rows_all = stream_sql("eicu", SQL["eicu_treatment"])
    required_treatment = {
        "cohort_rule", "site_cluster", "outcome", "preindex_plasma",
        "preindex_cryoprecipitate", "preindex_known_hemostatic_treatment",
    }
    missing_treatment = required_treatment.difference(treatment_rows_all.columns)
    if missing_treatment:
        raise RuntimeError(
            "eICU treatment extraction lacks " + repr(sorted(missing_treatment))
        )
    for rule, frame in (("historical", eicu_historical), ("aligned", eicu_aligned)):
        treatment = treatment_rows_all.loc[
            treatment_rows_all["cohort_rule"] == rule
        ].reset_index(drop=True)
        frame.reset_index(drop=True, inplace=True)
        if len(treatment) != len(frame):
            raise RuntimeError(rule + " eICU treatment/model row counts differ")
        if not np.array_equal(
            treatment["outcome"].astype(int).to_numpy(),
            frame["outcome"].astype(int).to_numpy(),
        ):
            raise RuntimeError(rule + " eICU treatment/model outcome order differs")
        if not np.array_equal(
            treatment["site_cluster"].astype(int).to_numpy(),
            frame["site_cluster"].astype(int).to_numpy(),
        ):
            raise RuntimeError(rule + " eICU treatment/model site order differs")
        for column in (
            "preindex_plasma", "preindex_cryoprecipitate",
            "preindex_known_hemostatic_treatment",
        ):
            frame[column] = treatment[column].astype(int).to_numpy()

    reproduction = {
        "n": int(len(eicu_historical)) == EXPECTED_EICU["n"],
        "events": int(eicu_historical["outcome"].sum()) == EXPECTED_EICU["events"],
    }
    historical_full_probability = selected_probability(full_lock, eicu_historical)
    historical_mini_probability = selected_probability(mini_lock, eicu_historical)
    reproduction["full_auroc"] = abs(
        roc_auc_score(eicu_historical["outcome"], historical_full_probability)
        - EXPECTED_EICU["full_auroc"]
    ) <= 1e-12
    reproduction["mini_auroc"] = abs(
        roc_auc_score(eicu_historical["outcome"], historical_mini_probability)
        - EXPECTED_EICU["mini_auroc"]
    ) <= 1e-12
    if not all(reproduction.values()):
        raise RuntimeError("Historical eICU locked-model reproduction failed: " + repr(reproduction))

    treatment_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    for cohort_label, frame in (
        ("eICU historical implemented rule", eicu_historical),
        ("eICU protocol-aligned first unit per hospital admission", eicu_aligned),
    ):
        m, d, t, site_and_curves = evaluate_eicu(
            cohort_label, frame, locks, logistic_model, thresholds
        )
        metric_rows.extend(m)
        difference_rows.extend(d)
        treatment_rows.extend(t)
        for row in site_and_curves:
            if "curve" in row:
                curve_source.append(row)
            else:
                site_rows.append(row)

    protocol_rows = []
    for cohort in (
        "eICU historical implemented rule",
        "eICU protocol-aligned first unit per hospital admission",
    ):
        protocol_rows.extend([row for row in metric_rows if row["cohort"] == cohort])

    pd.DataFrame(metric_rows).to_csv(OUTPUT / "additional_analysis_metrics.csv", index=False)
    pd.DataFrame(difference_rows).to_csv(OUTPUT / "paired_model_comparisons.csv", index=False)
    pd.DataFrame(treatment_rows).to_csv(OUTPUT / "treatment_timing_sensitivity.csv", index=False)
    pd.DataFrame(site_rows).to_csv(OUTPUT / "eicu_cluster_summary.csv", index=False)
    pd.DataFrame(protocol_rows).to_csv(OUTPUT / "eicu_protocol_deviation_metrics.csv", index=False)
    pd.DataFrame(curve_source).to_csv(OUTPUT / "additional_curve_source_data.csv", index=False)
    pd.DataFrame([sofa_coverage]).to_csv(
        OUTPUT / "sofa_component_coverage.csv", index=False
    )
    pd.DataFrame([{
        "source": "MIMIC-IV",
        "plasma_cryoprecipitate_status": "not executed: d_items SELECT unavailable to the local read-only role; item identities cannot be validated",
        "fibrinogen_concentrate_status": "not executed: no administration-level allowlisted mapping",
        "causal_effect_claim": False,
    }, {
        "source": "eICU",
        "plasma_cryoprecipitate_status": "executed from positive-volume intakeoutput records at offsets 0 through t0",
        "fibrinogen_concentrate_status": "not available as a validated administration-level structured path",
        "causal_effect_claim": False,
    }]).to_csv(OUTPUT / "treatment_mapping_status.csv", index=False)

    manifest = {
        "status": "PASS",
        "analysis": "hypofibrinogenemia bounded additional analyses",
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAPS,
        "eicu_bootstrap_unit": "hospital",
        "patient_level_artifact_written": False,
        "row_level_prediction_artifact_written": False,
        "site_identifier_artifact_written": False,
        "external_data_used_for_fitting_selection_calibration_or_threshold": False,
        "mimiciv_locked_model_reproduction": mimiciv_reproduction,
        "eicu_historical_reproduction": reproduction,
        "thresholds": thresholds,
        "sofa_mapping": sofa_mapping_summary,
        "penalized_logistic": {
            "name": logistic_name,
            "penalty": "L2",
            "C": 10.0,
            "selection": "prespecified family winner selected by five-fold OOF AUPRC in MIMIC-IV fitting partition",
            "calibration": "existing frozen MIMIC-IV calibration-partition sigmoid mapping",
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "environment": str(PYTHON_ENV),
        },
        "hashes": {
            "script": sha256(Path(__file__)),
            "mimiciv_integrated_model_sofa_sql": sha256(SQL["mimiciv_model"]),
            "eicu_model_sql": sha256(SQL["eicu_model"]),
            "eicu_treatment_sql": sha256(SQL["eicu_treatment"]),
            "full_lock": sha256(LOCK["full_ensemble"]),
            "mini_lock": sha256(LOCK["mini_model"]),
            "full_lock_metadata": sha256(LOCK_METADATA["full_ensemble"]),
            "mini_lock_metadata": sha256(LOCK_METADATA["mini_model"]),
        },
        "elapsed_seconds": time.time() - started,
    }
    (OUTPUT / "additional_analysis_manifest.json").write_text(
        json.dumps(safe(manifest), indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS",
        "output": str(OUTPUT),
        "elapsed_seconds": manifest["elapsed_seconds"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
