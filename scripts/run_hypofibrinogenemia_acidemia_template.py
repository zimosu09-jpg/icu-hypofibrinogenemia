#!/usr/bin/env python3
"""Develop the primary 13-predictor ensemble and the 24-predictor comparator.

1. MIMIC-IV is split once into 60% model fitting, 15% calibration/threshold
   selection, and 25% untouched internal testing.
2. LASSO feature selection and all 211 prespecified algorithm configurations are
   evaluated only in the 60% fitting partition.
3. The best configuration in each of 14 algorithm families is retained and all
   equal-weight combinations of one to three distinct families are ranked by
   five-fold out-of-fold AUPRC in the fitting partition.
4. Components are fitted on the 60% partition, Platt-calibrated in the 15%
   partition, and the F1-maximising operating threshold is fixed there.
5. Only after the full and compact models are locked is eICU read.

No identifiers, row-level features, row-level predictions, OOF arrays, dates, or
SHAP matrices are exported as tables. Keep fitted objects and all generated
outputs in the authorized environment. Never redistribute fitted estimators.
"""

from __future__ import annotations

import argparse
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
from itertools import combinations
from pathlib import Path

from model_identity import DEVELOPMENT, record_local_digest, validate_features, validate_model_spec
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT
ACIDEMIA_TEMPLATE = ROOT
PSQL = Path(os.environ.get("HYP_PSQL") or shutil.which("psql") or "psql")
SQL = {
    "mimiciv": ROOT / "sql" / "mimiciv_hypofibrinogenemia_model_rows.sql",
    "eicu": ROOT / "sql" / "eicu_hypofibrinogenemia_model_rows.sql",
}

SEED = 42
FOLDS = 5
LASSO_FOLDS = 10
LASSO_LAMBDAS = 100
BOOTSTRAP_REPLICATES = 1000
COEF_EPS = 1e-4
COMPACT_N = 13

ALL_FEATURES = [
    "age",
    "female",
    "hours_to_hypofibrinogenemia",
    "index_fibrinogen",
    "hemoglobin",
    "platelet",
    "wbc",
    "albumin",
    "bicarbonate",
    "bun",
    "calcium",
    "chloride",
    "creatinine",
    "glucose",
    "sodium",
    "potassium",
    "bilirubin",
    "lactate",
    "inr",
    "pt",
    "ptt",
    "heart_rate",
    "mean_bp",
    "resp_rate",
    "temperature",
    "spo2",
    "invasive_ventilation",
]

# Temperature is excluded before screening. INR remains among the 26 candidates.
MAPPABLE_FEATURES = [x for x in ALL_FEATURES if x not in {"temperature"}]

DISPLAY_NAMES = {
    "age": "Age",
    "female": "Female sex",
    "hours_to_hypofibrinogenemia": "Hours to hypofibrinogenemia",
    "index_fibrinogen": "Index fibrinogen",
    "hemoglobin": "Hemoglobin",
    "platelet": "Platelet count",
    "wbc": "White blood cell count",
    "albumin": "Albumin",
    "bicarbonate": "Bicarbonate",
    "bun": "Blood urea nitrogen",
    "calcium": "Total calcium",
    "chloride": "Chloride",
    "creatinine": "Creatinine",
    "glucose": "Glucose",
    "sodium": "Sodium",
    "potassium": "Potassium",
    "bilirubin": "Total bilirubin",
    "lactate": "Lactate",
    "inr": "International normalized ratio",
    "pt": "Prothrombin time",
    "ptt": "Activated partial thromboplastin time",
    "heart_rate": "Heart rate",
    "mean_bp": "Mean arterial pressure",
    "resp_rate": "Respiratory rate",
    "spo2": "Oxygen saturation",
    "invasive_ventilation": "Invasive ventilation",
}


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
        return float(value)
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    return value


def run_psql(database: str) -> pd.DataFrame:
    """Stream one read-only SQL result into memory and reject identifiers."""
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
        raise RuntimeError("%s SQL failed: %s" % (database, completed.stderr.strip()))
    if completed.stderr.strip():
        raise RuntimeError("Unexpected %s SQL stderr: %s" % (database, completed.stderr.strip()))
    frame = pd.read_csv(io.StringIO(completed.stdout))
    forbidden = {
        "subject_id",
        "hadm_id",
        "stay_id",
        "icustay_id",
        "patientunitstayid",
        "uniquepid",
        "hospitalid",
    }
    if forbidden.intersection(frame.columns):
        raise RuntimeError("An identifier crossed the in-memory extraction boundary")
    required = {"outcome", *ALL_FEATURES}
    if database == "mimiciv":
        required.add("split_bucket")
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError("%s extraction lacks columns: %s" % (database, sorted(missing)))
    if frame.empty or frame["outcome"].nunique() != 2:
        raise RuntimeError("%s cohort is empty or has one outcome class" % database)
    if not set(frame["outcome"].dropna().unique()).issubset({0, 1}):
        raise RuntimeError("%s outcome is not binary" % database)
    return frame


def clone_estimator_safely(estimator: Any) -> Any:
    """Clone estimators while normalizing third-party NumPy scalar parameters."""
    try:
        return clone(estimator)
    except RuntimeError:
        params = estimator.get_params(deep=False)
        normalized = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in params.items()
        }
        return estimator.__class__(**normalized)


def make_pipeline(estimator: Any) -> Pipeline:
    """Exact repaired-acidemia preprocessing order."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", clone_estimator_safely(estimator)),
        ]
    )


def probability(estimator: Any, x: pd.DataFrame | np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        p = estimator.predict_proba(x)
        return np.asarray(p[:, 1] if np.ndim(p) == 2 else p, dtype=float)
    if hasattr(estimator, "decision_function"):
        score = np.asarray(estimator.decision_function(x), dtype=float)
        score = np.clip(score, -50, 50)
        return 1.0 / (1.0 + np.exp(-score))
    return np.clip(np.asarray(estimator.predict(x), dtype=float), 0, 1)


def family(name: str) -> str:
    return name.split("(", 1)[0].strip()


def lock_registry_randomness(registry: dict[str, Any]) -> dict[str, dict[str, int]]:
    audit: dict[str, dict[str, int]] = {}
    for name, estimator in registry.items():
        params = estimator.get_params(deep=False)
        updates: dict[str, int] = {}
        if "random_state" in params:
            updates["random_state"] = SEED
        if "random_seed" in params or estimator.__class__.__name__.startswith("CatBoost"):
            updates["random_seed"] = SEED
        if "n_jobs" in params:
            updates["n_jobs"] = 4
        if updates:
            estimator.set_params(**updates)
        audit[name] = updates
    return audit


def split_positions(outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.arange(len(outcome))
    fitcal, test = train_test_split(
        positions,
        test_size=0.25,
        random_state=SEED,
        stratify=outcome,
    )
    fit, calibration = train_test_split(
        fitcal,
        test_size=0.20,
        random_state=SEED,
        stratify=outcome[fitcal],
    )
    return np.asarray(fit), np.asarray(calibration), np.asarray(test)


def fit_only_feature_selection(
    mimiciv: pd.DataFrame,
    fit_positions: np.ndarray,
    calibration_positions: np.ndarray,
    test_positions: np.ndarray,
    output: Path,
) -> tuple[list[str], list[str], dict[str, Any]]:
    candidate = list(MAPPABLE_FEATURES)
    x_candidates = mimiciv.iloc[fit_positions][candidate].astype(float)
    missingness = x_candidates.isna().mean()
    unique_count = x_candidates.nunique(dropna=True)
    screened = [
        name
        for name in candidate
        if missingness[name] <= 0.70 and unique_count[name] > 1
    ]
    y_fit = mimiciv.iloc[fit_positions]["outcome"].astype(int).to_numpy()
    lambdas = np.logspace(-4, 4, LASSO_LAMBDAS)
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    penalty="l1",
                    solver="saga",
                    max_iter=5000,
                    tol=1e-4,
                    random_state=SEED,
                ),
            ),
        ]
    )
    search = GridSearchCV(
        pipeline,
        {"model__C": 1.0 / lambdas},
        scoring="neg_log_loss",
        cv=StratifiedKFold(
            n_splits=LASSO_FOLDS,
            shuffle=True,
            random_state=SEED,
        ),
        n_jobs=4,
        refit=True,
        return_train_score=False,
    )
    search.fit(x_candidates[screened], y_fit)
    coefficients = search.best_estimator_.named_steps["model"].coef_.ravel()
    selected = [
        name
        for name, coefficient in zip(screened, coefficients)
        if abs(float(coefficient)) > COEF_EPS
    ]
    if not selected:
        raise RuntimeError("Fit-only LASSO retained no predictors")

    coefficient_table = pd.DataFrame(
        {
            "feature": screened,
            "display_name": [DISPLAY_NAMES[x] for x in screened],
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
            "selected": [x in selected for x in screened],
            "fit_missing_rate": [float(missingness[x]) for x in screened],
        }
    ).sort_values(
        ["selected", "absolute_coefficient", "feature"],
        ascending=[False, False, True],
    )
    coefficient_table.to_csv(output / "fit_only_lasso_coefficients.csv", index=False)
    cv_table = pd.DataFrame(
        {
            "lambda": 1.0
            / np.asarray(search.cv_results_["param_model__C"], dtype=float),
            "mean_log_loss": -np.asarray(
                search.cv_results_["mean_test_score"], dtype=float
            ),
            "sd_log_loss": np.asarray(
                search.cv_results_["std_test_score"], dtype=float
            ),
        }
    ).sort_values("lambda")
    cv_table.to_csv(output / "fit_only_lasso_cv.csv", index=False)

    compact = (
        coefficient_table.loc[coefficient_table["selected"]]
        .head(min(COMPACT_N, len(selected)))
        .copy()
    )
    compact.to_csv(output / "compact_feature_ranking.csv", index=False)
    compact_features = compact["feature"].tolist()
    best_c = float(search.best_params_["model__C"])
    payload = {
        "source": "mimiciv_60pct_fit_only_lasso",
        "candidate_features": candidate,
        "screened_features": screened,
        "full_features": selected,
        "compact_features": compact_features,
        "full_n": len(selected),
        "compact_n": len(compact_features),
        "best_C": best_c,
        "best_lambda": 1.0 / best_c,
        "coefficient_epsilon": COEF_EPS,
        "missingness_threshold": 0.70,
        "fit_n": int(len(fit_positions)),
        "calibration_n_not_used": int(len(calibration_positions)),
        "test_n_not_used": int(len(test_positions)),
        "external_rows_read_for_selection": 0,
        "external_outcomes_used_for_selection": False,
        "seed": SEED,
    }
    (output / "selected_features_fit_only.json").write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return selected, compact_features, payload


def build_registry(y_fit: np.ndarray) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    sys.path.insert(0, str(ACIDEMIA_TEMPLATE))
    from pipeline.modeling import formulate_name_by_model, get_models_and_grid

    positives = int(np.sum(y_fit == 1))
    negatives = int(np.sum(y_fit == 0))
    if positives == 0 or negatives == 0:
        raise RuntimeError("Development fitting partition requires both outcome classes")
    grids = get_models_and_grid(float(negatives / positives))
    registry: dict[str, Any] = {}
    for model_name, configuration in grids.items():
        base = configuration["estimator"]
        grid = configuration["param_grid"]
        parameter_sets = list(ParameterGrid(grid)) if grid else [{}]
        for params in parameter_sets:
            estimator = clone_estimator_safely(base)
            estimator.set_params(**params)
            name = formulate_name_by_model(model_name, params)
            registry[name] = estimator
    if len(registry) != 211:
        raise RuntimeError("Expected the acidemia registry of 211 configurations, got %d" % len(registry))
    randomness = lock_registry_randomness(registry)
    return registry, randomness


def oof_candidate_predictions(
    x_fit: pd.DataFrame,
    y_fit: np.ndarray,
    registry: dict[str, Any],
    output: Path,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fixed_splits = list(cv.split(x_fit, y_fit))
    oof: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    candidate_names = sorted(registry)
    (output / "candidate_models.txt").write_text(
        "\n".join(candidate_names) + "\n", encoding="utf-8"
    )
    for number, name in enumerate(candidate_names, start=1):
        print(
            json.dumps(
                {
                    "status": "candidate",
                    "output": output.name,
                    "number": number,
                    "total": len(candidate_names),
                    "model": name,
                }
            ),
            flush=True,
        )
        prediction = np.full(len(y_fit), np.nan, dtype=float)
        for train_index, validation_index in fixed_splits:
            model = make_pipeline(registry[name])
            model.fit(x_fit.iloc[train_index], y_fit[train_index])
            prediction[validation_index] = probability(
                model, x_fit.iloc[validation_index]
            )
        if not np.isfinite(prediction).all():
            raise RuntimeError("Incomplete OOF prediction for %s" % name)
        oof[name] = prediction
        rows.append(
            {
                "name": name,
                "family": family(name),
                "oof_auprc": float(average_precision_score(y_fit, prediction)),
                "oof_auroc": float(roc_auc_score(y_fit, prediction)),
                "oof_brier": float(brier_score_loss(y_fit, prediction)),
                "oof_log_loss": float(
                    log_loss(y_fit, np.clip(prediction, 1e-12, 1 - 1e-12))
                ),
            }
        )

    candidates = pd.DataFrame(rows).sort_values(
        ["oof_auprc", "oof_brier", "oof_log_loss"],
        ascending=[False, True, True],
    )
    candidates.to_csv(output / "development_only_candidate_ranking.csv", index=False)
    family_winners = (
        candidates.sort_values(
            ["family", "oof_auprc", "oof_brier", "oof_log_loss"],
            ascending=[True, False, True, True],
        )
        .groupby("family", as_index=False)
        .head(1)
    )
    if family_winners["family"].nunique() != 14:
        raise RuntimeError("Expected 14 acidemia algorithm families")
    family_winners.to_csv(
        output / "development_only_family_winners.csv", index=False
    )

    ensemble_rows: list[dict[str, Any]] = []
    winner_names = family_winners["name"].tolist()
    for size in (1, 2, 3):
        for combo in combinations(winner_names, size):
            p = np.mean([oof[name] for name in combo], axis=0)
            ensemble_rows.append(
                {
                    "name": " + ".join(combo),
                    "n_components": size,
                    "oof_auprc": float(average_precision_score(y_fit, p)),
                    "oof_auroc": float(roc_auc_score(y_fit, p)),
                    "oof_brier": float(brier_score_loss(y_fit, p)),
                    "oof_log_loss": float(
                        log_loss(y_fit, np.clip(p, 1e-12, 1 - 1e-12))
                    ),
                }
            )
    ensembles = pd.DataFrame(ensemble_rows).sort_values(
        ["oof_auprc", "oof_brier", "oof_log_loss", "n_components"],
        ascending=[False, True, True, True],
    )
    if len(ensembles) != 469:
        raise RuntimeError("Expected 469 one-to-three-family ensembles")
    ensembles.to_csv(output / "development_only_ensemble_ranking.csv", index=False)
    return oof, candidates, family_winners, ensembles


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.nanargmax(f1))])


def calibrate_prefit(model: Pipeline, x_cal: pd.DataFrame, y_cal: np.ndarray) -> Any:
    calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method="sigmoid",
    )
    calibrated.fit(x_cal, y_cal)
    return calibrated


def train_locked_winners(
    x_fit: pd.DataFrame,
    y_fit: np.ndarray,
    x_cal: pd.DataFrame,
    y_cal: np.ndarray,
    registry: dict[str, Any],
    family_winners: pd.DataFrame,
    ensembles: pd.DataFrame,
) -> dict[str, Any]:
    winner_models: dict[str, Any] = {}
    for name in family_winners["name"].tolist():
        model = make_pipeline(registry[name])
        model.fit(x_fit, y_fit)
        winner_models[name] = calibrate_prefit(model, x_cal, y_cal)
    locked_name = str(ensembles.iloc[0]["name"])
    locked_components = [part.strip() for part in locked_name.split("+")]
    p_cal = np.mean(
        [probability(winner_models[name], x_cal) for name in locked_components],
        axis=0,
    )
    return {
        "winner_models": winner_models,
        "locked_name": locked_name,
        "locked_components": locked_components,
        "threshold": choose_threshold(y_cal, p_cal),
    }


def develop_model(
    model_size: str,
    mimiciv: pd.DataFrame,
    features: list[str],
    fit_positions: np.ndarray,
    calibration_positions: np.ndarray,
    output: Path,
) -> dict[str, Any]:
    model_output = output / model_size
    model_output.mkdir(parents=True, exist_ok=True)
    x_fit = mimiciv.iloc[fit_positions][features].astype(float)
    y_fit = mimiciv.iloc[fit_positions]["outcome"].astype(int).to_numpy()
    x_cal = mimiciv.iloc[calibration_positions][features].astype(float)
    y_cal = mimiciv.iloc[calibration_positions]["outcome"].astype(int).to_numpy()
    registry, randomness = build_registry(y_fit)
    _, candidates, family_winners, ensembles = oof_candidate_predictions(
        x_fit, y_fit, registry, model_output
    )
    lock = train_locked_winners(
        x_fit,
        y_fit,
        x_cal,
        y_cal,
        registry,
        family_winners,
        ensembles,
    )
    lock.update(
        {
            "model_size": model_size,
            "features": features,
            "registry_randomness": randomness,
            "candidate_configuration_count": len(candidates),
            "ensemble_count": len(ensembles),
            "family_winners": family_winners,
            "ensemble_ranking": ensembles,
            "output": model_output,
        }
    )
    return lock


def restore_development_lock(
    model_size: str,
    mimiciv: pd.DataFrame,
    features: list[str],
    fit_positions: np.ndarray,
    calibration_positions: np.ndarray,
    output: Path,
) -> dict[str, Any]:
    """Restore a completed development ranking without recomputing OOF arrays."""
    model_output = output / model_size
    required = {
        "candidate": model_output / "development_only_candidate_ranking.csv",
        "family": model_output / "development_only_family_winners.csv",
        "ensemble": model_output / "development_only_ensemble_ranking.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot resume development; missing aggregate ranking files: %s" % missing
        )
    candidates = pd.read_csv(required["candidate"])
    family_winners = pd.read_csv(required["family"])
    ensembles = pd.read_csv(required["ensemble"])
    if len(candidates) != 211 or len(ensembles) != 469:
        raise RuntimeError("Development rankings do not match the acidemia registry contract")
    x_fit = mimiciv.iloc[fit_positions][features].astype(float)
    y_fit = mimiciv.iloc[fit_positions]["outcome"].astype(int).to_numpy()
    x_cal = mimiciv.iloc[calibration_positions][features].astype(float)
    y_cal = mimiciv.iloc[calibration_positions]["outcome"].astype(int).to_numpy()
    registry, randomness = build_registry(y_fit)
    lock = train_locked_winners(
        x_fit,
        y_fit,
        x_cal,
        y_cal,
        registry,
        family_winners,
        ensembles,
    )
    lock.update(
        {
            "model_size": model_size,
            "features": features,
            "registry_randomness": randomness,
            "candidate_configuration_count": len(candidates),
            "ensemble_count": len(ensembles),
            "family_winners": family_winners,
            "ensemble_ranking": ensembles,
            "output": model_output,
            "restored_from_development_aggregate_rankings": True,
        }
    )
    return lock


def calibration_stats(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED,
    )
    try:
        lr.fit(logits, y)
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    except Exception:
        return math.nan, math.nan


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    intercept, slope = calibration_stats(y, p)
    return {
        "n": int(len(y)),
        "events": int(y.sum()),
        "event_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))),
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else math.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else math.nan,
        "ppv": float(tp / (tp + fp)) if tp + fp else math.nan,
        "npv": float(tn / (tn + fn)) if tn + fn else math.nan,
        "f1": float(f1_score(y, pred)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "observed_expected_ratio": float(y.sum() / p.sum()) if p.sum() else math.nan,
    }


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.RandomState(seed)
    names = [
        "auroc",
        "auprc",
        "brier",
        "log_loss",
        "calibration_intercept",
        "calibration_slope",
        "observed_expected_ratio",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "f1",
    ]
    values: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(BOOTSTRAP_REPLICATES):
        index = rng.randint(0, len(y), len(y))
        if np.unique(y[index]).size < 2:
            continue
        y_boot = y[index]
        p_boot = p[index]
        pred = (p_boot >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_boot, pred, labels=[0, 1]
        ).ravel()
        intercept, slope = calibration_stats(y_boot, p_boot)
        result = {
            "auroc": float(roc_auc_score(y_boot, p_boot)),
            "auprc": float(average_precision_score(y_boot, p_boot)),
            "brier": float(brier_score_loss(y_boot, p_boot)),
            "log_loss": float(
                log_loss(y_boot, np.clip(p_boot, 1e-12, 1 - 1e-12))
            ),
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "observed_expected_ratio": (
                float(y_boot.sum() / p_boot.sum())
                if p_boot.sum()
                else math.nan
            ),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else math.nan,
            "specificity": float(tn / (tn + fp)) if tn + fp else math.nan,
            "ppv": float(tp / (tp + fp)) if tp + fp else math.nan,
            "npv": float(tn / (tn + fn)) if tn + fn else math.nan,
            "f1": float(f1_score(y_boot, pred)),
        }
        for name in names:
            if np.isfinite(result[name]):
                values[name].append(float(result[name]))
    return {
        name: [
            float(np.percentile(value, 2.5)),
            float(np.percentile(value, 97.5)),
        ]
        for name, value in values.items()
    }


def selected_probability(lock: dict[str, Any], x: pd.DataFrame) -> np.ndarray:
    return np.mean(
        [
            probability(lock["winner_models"][name], x)
            for name in lock["locked_components"]
        ],
        axis=0,
    )


def aggregate_curve_rows(
    cohort: str,
    model_size: str,
    model: str,
    y: np.ndarray,
    p: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    curves: list[dict[str, Any]] = []
    fpr, tpr, _ = roc_curve(y, p)
    curves.extend(
        {
            "cohort": cohort,
            "model_size": model_size,
            "model": model,
            "curve": "ROC",
            "x": float(x),
            "y": float(z),
        }
        for x, z in zip(fpr, tpr)
    )
    precision, recall, _ = precision_recall_curve(y, p)
    curves.extend(
        {
            "cohort": cohort,
            "model_size": model_size,
            "model": model,
            "curve": "PRC",
            "x": float(x),
            "y": float(z),
        }
        for x, z in zip(recall, precision)
    )

    calibration: list[dict[str, Any]] = []
    observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    for index, (x, z) in enumerate(zip(predicted, observed), start=1):
        calibration.append(
            {
                "cohort": cohort,
                "model_size": model_size,
                "model": model,
                "bin": index,
                "mean_predicted": float(x),
                "observed": float(z),
            }
        )

    dca: list[dict[str, Any]] = []
    n = len(y)
    prevalence = float(np.mean(y))
    for threshold in np.linspace(0.01, 0.80, 160):
        pred = p >= threshold
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        weight = threshold / (1.0 - threshold)
        dca.append(
            {
                "cohort": cohort,
                "model_size": model_size,
                "model": model,
                "threshold": float(threshold),
                "net_benefit": tp / n - fp / n * weight,
                "treat_all": prevalence - (1.0 - prevalence) * weight,
                "treat_none": 0.0,
            }
        )
    return curves, calibration, dca


def fit_single_feature_comparator(
    fit: pd.DataFrame,
    calibration: pd.DataFrame,
    feature: str,
) -> Any:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    solver="lbfgs", max_iter=2000, random_state=SEED
                ),
            ),
        ]
    )
    model.fit(fit[[feature]].astype(float), fit["outcome"].astype(int).to_numpy())
    return calibrate_prefit(
        model,
        calibration[[feature]].astype(float),
        calibration["outcome"].astype(int).to_numpy(),
    )


def evaluation_predictions(
    lock: dict[str, Any],
    cohort_frame: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    x = cohort_frame[lock["features"]].astype(float)
    winner_predictions = {
        name: probability(model, x)
        for name, model in lock["winner_models"].items()
    }
    selected = np.mean(
        [winner_predictions[name] for name in lock["locked_components"]], axis=0
    )
    return winner_predictions, selected


def subgroup_rows(
    cohort: str,
    model_size: str,
    frame: pd.DataFrame,
    probability_values: np.ndarray,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    definitions = {
        "Sex: female": frame["female"] == 1,
        "Sex: male": frame["female"] == 0,
        "Age: >=65 years": frame["age"] >= 65,
        "Age: <65 years": frame["age"] < 65,
        "Fibrinogen: <100 mg/dL": frame["index_fibrinogen"] < 100.0,
        "Fibrinogen: 100-<150 mg/dL": (
            (frame["index_fibrinogen"] >= 100.0)
            & (frame["index_fibrinogen"] < 150.0)
        ),
        "Fibrinogen: 150-<200 mg/dL": frame["index_fibrinogen"] >= 150.0,
        "Platelets: <100": frame["platelet"] < 100,
        "Platelets: >=100": frame["platelet"] >= 100,
        "Invasive ventilation: yes": frame["invasive_ventilation"] == 1,
        "Invasive ventilation: no": frame["invasive_ventilation"] == 0,
        "Detection: <=6 h": frame["hours_to_hypofibrinogenemia"] <= 6,
        "Detection: >6 h": frame["hours_to_hypofibrinogenemia"] > 6,
    }
    rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    dca_rows: list[dict[str, Any]] = []
    y_all = frame["outcome"].astype(int).to_numpy()
    for subgroup, mask in definitions.items():
        use = np.asarray(mask.fillna(False), dtype=bool)
        y = y_all[use]
        p = probability_values[use]
        if len(y) < 50 or y.sum() < 10 or (len(y) - y.sum()) < 10:
            continue
        rows.append(
            {
                "cohort": cohort,
                "model_size": model_size,
                "subgroup": subgroup,
                "n": int(len(y)),
                "events": int(y.sum()),
                "auroc": float(roc_auc_score(y, p)),
                "auprc": float(average_precision_score(y, p)),
                "brier": float(brier_score_loss(y, p)),
            }
        )
        curves, calibration, dca = aggregate_curve_rows(
            cohort, model_size, subgroup, y, p
        )
        curve_rows.extend(curves)
        calibration_rows.extend(calibration)
        dca_rows.extend(dca)
    return rows, curve_rows, calibration_rows, dca_rows


def evaluate_lock(
    lock: dict[str, Any],
    cohorts: list[tuple[str, pd.DataFrame]],
    mimiciv_fit: pd.DataFrame,
    mimiciv_calibration: pd.DataFrame,
) -> dict[str, Any]:
    model_size = lock["model_size"]
    output = lock["output"]
    selected_label = "Best model"
    fibrinogen_model = fit_single_feature_comparator(
        mimiciv_fit, mimiciv_calibration, "index_fibrinogen"
    )

    metric_rows: list[dict[str, Any]] = []
    heatmap_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    dca_rows: list[dict[str, Any]] = []
    subgroup_metric_rows: list[dict[str, Any]] = []
    subgroup_curve_rows: list[dict[str, Any]] = []
    subgroup_calibration_rows: list[dict[str, Any]] = []
    subgroup_dca_rows: list[dict[str, Any]] = []
    confidence_intervals: dict[str, Any] = {}
    top_ensembles = lock["ensemble_ranking"].head(30)

    for cohort_index, (cohort, frame) in enumerate(cohorts):
        y = frame["outcome"].astype(int).to_numpy()
        winner_predictions, selected = evaluation_predictions(lock, frame)
        selected_metrics = point_metrics(y, selected, lock["threshold"])
        metric_rows.append(
            {
                "cohort": cohort,
                "model_size": model_size,
                "model": selected_label,
                **selected_metrics,
            }
        )
        confidence_intervals[cohort] = bootstrap_ci(
            y, selected, lock["threshold"], SEED + 100 * cohort_index
        )
        curves, calibration, dca = aggregate_curve_rows(
            cohort, model_size, selected_label, y, selected
        )
        curve_rows.extend(curves)
        calibration_rows.extend(calibration)
        dca_rows.extend(dca)
        subgroup_metrics, subgroup_curves, subgroup_calibration, subgroup_dca = (
            subgroup_rows(cohort, model_size, frame, selected)
        )
        subgroup_metric_rows.extend(subgroup_metrics)
        subgroup_curve_rows.extend(subgroup_curves)
        subgroup_calibration_rows.extend(subgroup_calibration)
        subgroup_dca_rows.extend(subgroup_dca)

        fibrinogen_probability = probability(
            fibrinogen_model, frame[["index_fibrinogen"]].astype(float)
        )
        fibrinogen_metrics = point_metrics(
            y, fibrinogen_probability, lock["threshold"]
        )
        metric_rows.append(
            {
                "cohort": cohort,
                "model_size": model_size,
                "model": "Fibrinogen-only logistic",
                **fibrinogen_metrics,
            }
        )
        curves, calibration, dca = aggregate_curve_rows(
            cohort,
            model_size,
            "Fibrinogen-only logistic",
            y,
            fibrinogen_probability,
        )
        curve_rows.extend(curves)
        calibration_rows.extend(calibration)
        dca_rows.extend(dca)

        for name, p in winner_predictions.items():
            m = point_metrics(y, p, 0.5)
            heatmap_rows.append(
                {
                    "cohort": cohort,
                    "model_size": model_size,
                    "model": name,
                    "model_group": "family winner",
                    **{k: m[k] for k in ("auprc", "auroc", "brier", "log_loss", "f1")},
                }
            )
        for _, row in top_ensembles.iterrows():
            name = str(row["name"])
            components = [part.strip() for part in name.split("+")]
            p = np.mean([winner_predictions[part] for part in components], axis=0)
            m = point_metrics(y, p, 0.5)
            heatmap_rows.append(
                {
                    "cohort": cohort,
                    "model_size": model_size,
                    "model": name,
                    "model_group": "top development-only ensemble",
                    **{k: m[k] for k in ("auprc", "auroc", "brier", "log_loss", "f1")},
                }
            )
        m = point_metrics(y, fibrinogen_probability, 0.5)
        heatmap_rows.append(
            {
                "cohort": cohort,
                "model_size": model_size,
                "model": "Fibrinogen-only logistic",
                "model_group": "clinical comparator",
                **{k: m[k] for k in ("auprc", "auroc", "brier", "log_loss", "f1")},
            }
        )

    pd.DataFrame(metric_rows).to_csv(output / "locked_validation_metrics.csv", index=False)
    pd.DataFrame(heatmap_rows).to_csv(output / "heatmap_source_data.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(output / "roc_pr_source_data.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(
        output / "calibration_source_data.csv", index=False
    )
    pd.DataFrame(dca_rows).to_csv(output / "dca_source_data.csv", index=False)
    pd.DataFrame(subgroup_metric_rows).to_csv(
        output / "subgroup_metrics.csv", index=False
    )
    pd.DataFrame(subgroup_curve_rows).to_csv(
        output / "subgroup_roc_pr_source_data.csv", index=False
    )
    pd.DataFrame(subgroup_calibration_rows).to_csv(
        output / "subgroup_calibration_source_data.csv", index=False
    )
    pd.DataFrame(subgroup_dca_rows).to_csv(
        output / "subgroup_dca_source_data.csv", index=False
    )
    (output / "bootstrap_95ci.json").write_text(
        json.dumps(json_safe(confidence_intervals), indent=2), encoding="utf-8"
    )
    return {
        "metrics": metric_rows,
        "confidence_intervals": confidence_intervals,
        "subgroups": subgroup_metric_rows,
    }


def model_metadata(
    lock: dict[str, Any],
    feature_selection: dict[str, Any],
    split_counts: dict[str, Any],
    extraction: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "analysis_status": "locked_after_development_only_selection",
        "template": "repaired acidemia full/compact architecture",
        "template_path_sha256": sha256(
            ACIDEMIA_TEMPLATE / "pipeline" / "modeling.py"
        ),
        "selection_data": "MIMIC-IV 60% model-fitting partition only",
        "external_data_used_for_selection": False,
        "external_rows_read_before_lock": 0,
        "seed": SEED,
        "split_proportions": {
            "model_fitting": 0.60,
            "calibration_threshold": 0.15,
            "internal_test": 0.25,
        },
        "split_counts": split_counts,
        "cv_folds": FOLDS,
        "primary_selection_metric": "out-of-fold average precision (AUPRC)",
        "candidate_configuration_count": lock["candidate_configuration_count"],
        "algorithm_family_count": 14,
        "ensemble_count": lock["ensemble_count"],
        "ensemble_policy": "equal-weight combinations of one to three distinct family winners",
        "feature_selection": feature_selection,
        "model_size": lock["model_size"],
        "features": lock["features"],
        "n_features": len(lock["features"]),
        "locked_model": lock["locked_name"],
        "locked_components": lock["locked_components"],
        "calibration": "component-wise Platt sigmoid on the MIMIC-IV 15% calibration partition",
        "threshold_rule": "maximum F1 in the MIMIC-IV calibration partition",
        "locked_threshold": lock["threshold"],
        "extraction": extraction,
        "evaluation": evaluation,
        "clinical_score_status": {
            "fibrinogen_only": "implemented as a prespecified low-information comparator",
            "SOFA": "See the separate available-at-index comparator analysis",
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "provenance": {
            "script_sha256": sha256(Path(__file__)),
            "sql_sha256": {name: sha256(path) for name, path in SQL.items()},
            "patient_level_artifact_written": False,
            "row_level_prediction_artifact_written": False,
            "oof_prediction_cache_written": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEVELOPMENT)
    parser.add_argument("--feature-selection-only", action="store_true")
    parser.add_argument(
        "--resume-development",
        action="store_true",
        help="Reuse completed 211-candidate/469-ensemble aggregate rankings",
    )
    args = parser.parse_args()
    for size in ("compact", "full"):
        folder = args.output_dir / size
        if (folder / "locked_model.pkl").exists():
            raise FileExistsError("Use a fresh development directory to preserve previous fitted models.")
        prior = folder / "development_lock_metadata.json"
        if prior.exists():
            validate_model_spec(size, json.loads(prior.read_text(encoding="utf-8")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    mimiciv = run_psql("mimiciv")
    fit_positions, calibration_positions, test_positions = split_positions(
        mimiciv["outcome"].astype(int).to_numpy()
    )
    split_counts = {
        "model_fitting": {
            "n": int(len(fit_positions)),
            "events": int(mimiciv.iloc[fit_positions]["outcome"].sum()),
        },
        "calibration_threshold": {
            "n": int(len(calibration_positions)),
            "events": int(mimiciv.iloc[calibration_positions]["outcome"].sum()),
        },
        "untouched_internal_test": {
            "n": int(len(test_positions)),
            "events": int(mimiciv.iloc[test_positions]["outcome"].sum()),
        },
    }
    pd.DataFrame(
        [
            {"split": key, **value}
            for key, value in split_counts.items()
        ]
    ).to_csv(args.output_dir / "mimiciv_split_aggregate.csv", index=False)

    full_features, compact_features, selection = fit_only_feature_selection(
        mimiciv,
        fit_positions,
        calibration_positions,
        test_positions,
        args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": "feature_selection_complete",
                "full_n": len(full_features),
                "compact_n": len(compact_features),
                "compact_features": compact_features,
            }
        ),
        flush=True,
    )
    validate_features("full", full_features)
    validate_features("compact", compact_features)
    if args.feature_selection_only:
        return 0

    development_function = (
        restore_development_lock if args.resume_development else develop_model
    )
    full_lock = development_function(
        "full",
        mimiciv,
        full_features,
        fit_positions,
        calibration_positions,
        args.output_dir,
    )
    compact_lock = development_function(
        "compact",
        mimiciv,
        compact_features,
        fit_positions,
        calibration_positions,
        args.output_dir,
    )

    # Verify both selected specifications before writing either lock or querying eICU.
    validate_model_spec("compact", compact_lock)
    validate_model_spec("full", full_lock)

    # Persist the development-only model lock before any external cohort is read.
    for lock in (full_lock, compact_lock):
        development_metadata = {
            "analysis_status": "locked_before_external_evaluation",
            "model_size": lock["model_size"],
            "features": lock["features"],
            "locked_model": lock["locked_name"],
            "locked_components": lock["locked_components"],
            "locked_threshold": lock["threshold"],
            "candidate_configuration_count": lock["candidate_configuration_count"],
            "algorithm_family_count": 14,
            "ensemble_count": lock["ensemble_count"],
            "external_rows_read_for_selection": 0,
            "external_outcomes_used_for_selection": False,
            "seed": SEED,
        }
        (lock["output"] / "development_lock_metadata.json").write_text(
            json.dumps(json_safe(development_metadata), indent=2), encoding="utf-8"
        )
        with (lock["output"] / "locked_model_development_only.pkl").open(
            "wb"
        ) as handle:
            pickle.dump(
                {
                    "winner_models": lock["winner_models"],
                    "locked_model": lock["locked_name"],
                    "locked_components": lock["locked_components"],
                    "threshold": lock["threshold"],
                    "features": lock["features"],
                    "metadata": development_metadata,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    # External cohorts are opened only after both models and thresholds are frozen.
    eicu = run_psql("eicu")
    extraction = {
        "MIMIC-IV": {
            "n": int(len(mimiciv)),
            "events": int(mimiciv["outcome"].sum()),
            "event_rate": float(mimiciv["outcome"].mean()),
        },
        "eICU independent external": {
            "n": int(len(eicu)),
            "events": int(eicu["outcome"].sum()),
            "event_rate": float(eicu["outcome"].mean()),
        },
        "patient_level_artifact_written": False,
    }
    (args.output_dir / "extraction_aggregate.json").write_text(
        json.dumps(json_safe(extraction), indent=2), encoding="utf-8"
    )
    missingness_rows = []
    for cohort, frame in (
        ("MIMIC-IV", mimiciv),
        ("eICU independent external", eicu),
    ):
        for feature in MAPPABLE_FEATURES:
            missingness_rows.append(
                {
                    "cohort": cohort,
                    "feature": feature,
                    "display_name": DISPLAY_NAMES[feature],
                    "missing_fraction": float(frame[feature].isna().mean()),
                }
            )
    pd.DataFrame(missingness_rows).to_csv(
        args.output_dir / "feature_missingness_aggregate.csv", index=False
    )

    evaluation_cohorts = [
        (
            "MIMIC-IV internal test",
            mimiciv.iloc[test_positions].reset_index(drop=True),
        ),
        ("eICU independent external", eicu.reset_index(drop=True)),
    ]
    mimiciv_fit = mimiciv.iloc[fit_positions].reset_index(drop=True)
    mimiciv_calibration = mimiciv.iloc[calibration_positions].reset_index(drop=True)
    full_evaluation = evaluate_lock(
        full_lock, evaluation_cohorts, mimiciv_fit, mimiciv_calibration
    )
    compact_evaluation = evaluate_lock(
        compact_lock, evaluation_cohorts, mimiciv_fit, mimiciv_calibration
    )

    for lock, evaluation in (
        (full_lock, full_evaluation),
        (compact_lock, compact_evaluation),
    ):
        metadata = model_metadata(
            lock,
            selection,
            split_counts,
            extraction,
            evaluation,
        )
        metadata["elapsed_seconds_at_write"] = time.time() - start
        (lock["output"] / "locked_model_metadata.json").write_text(
            json.dumps(json_safe(metadata), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (lock["output"] / "locked_model.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "winner_models": lock["winner_models"],
                    "locked_model": lock["locked_name"],
                    "locked_components": lock["locked_components"],
                    "threshold": lock["threshold"],
                    "features": lock["features"],
                    "metadata": metadata,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        record_local_digest(lock["output"] / "locked_model.pkl")

    print(
        json.dumps(
            {
                "status": "complete",
                "full_model": full_lock["locked_name"],
                "full_threshold": full_lock["threshold"],
                "full_n_features": len(full_lock["features"]),
                "compact_model": compact_lock["locked_name"],
                "compact_threshold": compact_lock["threshold"],
                "compact_n_features": len(compact_lock["features"]),
                "elapsed_seconds": time.time() - start,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
