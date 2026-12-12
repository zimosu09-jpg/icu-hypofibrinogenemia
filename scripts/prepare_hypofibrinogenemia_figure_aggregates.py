"""Prepare privacy-preserving aggregate source data for the supplementary figures.

This script queries MIMIC-IV through the repository read-only adapter and keeps all
row-level data in memory. It writes only feature-level coefficients, correlation
matrices, binned SHAP summaries, and compact-model input ranges. It never writes
identifiers, row-level predictions, dates, or patient-level SHAP values.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import importlib.metadata
from pathlib import Path

from model_identity import DEVELOPMENT, load_study_bundle, validate_features, validate_metadata

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "scripts" / "run_hypofibrinogenemia_acidemia_template.py"
DEFAULT_RESULTS = DEVELOPMENT
MIN_AGGREGATE_CELL_N = 10
UNITS = {
    "age": "years",
    "female": "0/1",
    "hours_to_hypofibrinogenemia": "hours",
    "index_fibrinogen": "mg/dL",
    "hemoglobin": "g/dL",
    "platelet": "10^9/L",
    "wbc": "10^9/L",
    "albumin": "g/dL",
    "bicarbonate": "mmol/L",
    "bun": "mg/dL",
    "calcium": "mg/dL",
    "chloride": "mmol/L",
    "creatinine": "mg/dL",
    "glucose": "mg/dL",
    "sodium": "mmol/L",
    "potassium": "mmol/L",
    "bilirubin": "mg/dL",
    "lactate": "mmol/L",
    "inr": "ratio",
    "pt": "seconds",
    "ptt": "seconds",
    "heart_rate": "beats/min",
    "mean_bp": "mmHg",
    "resp_rate": "breaths/min",
    "temperature": "degrees C",
    "spo2": "%",
    "invasive_ventilation": "0/1",
}


def load_model_module():
    spec = importlib.util.spec_from_file_location(
        "hypofibrinogenemia_locked_pipeline", MODEL_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {MODEL_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_matrix(matrix: pd.DataFrame, path: Path) -> None:
    matrix.rename_axis("feature").reset_index().to_csv(path, index=False)


def lasso_paths(module, frame: pd.DataFrame, fit_positions: np.ndarray, output: Path, selection: dict) -> None:
    screened = selection["screened_features"]
    x = frame.iloc[fit_positions][screened].astype(float)
    y = frame.iloc[fit_positions]["outcome"].astype(int).to_numpy()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    z = scaler.fit_transform(imputer.fit_transform(x))
    rows: list[dict[str, object]] = []
    lambdas = np.logspace(-4, 4, module.LASSO_LAMBDAS)
    for lam in lambdas:
        model = LogisticRegression(
            penalty="l1",
            solver="saga",
            C=float(1.0 / lam),
            max_iter=5000,
            tol=1e-4,
            random_state=module.SEED,
            n_jobs=1,
        )
        model.fit(z, y)
        coefficients = model.coef_.ravel()
        for feature, coefficient in zip(screened, coefficients):
            rows.append(
                {
                    "lambda": float(lam),
                    "feature": feature,
                    "display_name": module.DISPLAY_NAMES.get(feature, feature),
                    "coefficient": float(coefficient),
                    "nonzero": bool(abs(float(coefficient)) > module.COEF_EPS),
                }
            )
    pd.DataFrame(rows).to_csv(output / "lasso_coefficient_paths.csv", index=False)


def ensemble_probability(module, lock: dict, values: np.ndarray, features: list[str]) -> np.ndarray:
    frame = pd.DataFrame(values, columns=features)
    return module.selected_probability(lock, frame)


def continuous_quantile_bins(
    values: np.ndarray,
    preferred_bins: int = 10,
    minimum_cell_n: int = MIN_AGGREGATE_CELL_N,
) -> tuple[np.ndarray, int]:
    """Return deterministic rank bins with no aggregate cell below the privacy floor."""
    n = int(len(values))
    bin_count = min(preferred_bins, n // minimum_cell_n)
    if bin_count < 2:
        return np.array([], dtype=int), 0
    order = np.argsort(values, kind="mergesort")
    sorted_bins = np.floor(np.arange(n) * bin_count / n).astype(int)
    bins = np.empty(n, dtype=int)
    bins[order] = sorted_bins
    counts = np.bincount(bins, minlength=bin_count)
    if counts.min() < minimum_cell_n:
        raise RuntimeError("Privacy-preserving SHAP binning created a small cell")
    return bins, bin_count


def shap_aggregates(
    module,
    frame: pd.DataFrame,
    fit_positions: np.ndarray,
    test_positions: np.ndarray,
    model_size: str,
    results: Path,
    output: Path,
) -> None:
    # Preserve NumPy alias compatibility in the pinned environment.
    if not hasattr(np, "bool"):
        np.bool = bool  # type: ignore[attr-defined]
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    import shap

    lock = load_study_bundle(results / model_size / "locked_model.pkl", model_size)
    features = list(lock["features"])
    fit = frame.iloc[fit_positions][features].astype(float)
    test = frame.iloc[test_positions][features].astype(float)
    rng = np.random.default_rng(module.SEED + (0 if model_size == "full" else 1000))
    background_n = min(60, len(fit))
    explain_n = min(120, len(test))
    background = fit.iloc[
        np.sort(rng.choice(np.arange(len(fit)), size=background_n, replace=False))
    ].to_numpy(dtype=float)
    explain = test.iloc[
        np.sort(rng.choice(np.arange(len(test)), size=explain_n, replace=False))
    ].to_numpy(dtype=float)

    predict_fn = lambda values: ensemble_probability(module, lock, values, features)
    masker = shap.maskers.Independent(background, max_samples=background_n)
    explainer = shap.Explainer(
        predict_fn,
        masker,
        algorithm="permutation",
        feature_names=features,
        seed=module.SEED,
    )
    explanation = explainer(
        explain,
        max_evals=2 * len(features) + 1,
        batch_size="auto",
        silent=True,
    )
    shap_values = np.asarray(explanation.values, dtype=float)
    probabilities = np.asarray(predict_fn(explain), dtype=float)
    bases = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    if shap_values.shape != (explain_n, len(features)) or bases.shape != (explain_n,):
        raise RuntimeError("Unexpected scalar-probability SHAP output shape")
    if not np.isfinite(shap_values).all() or not np.isfinite(bases).all():
        raise RuntimeError("Non-finite SHAP contribution or baseline")
    reconstructed = bases + shap_values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, probabilities, rtol=1.e-7, atol=1.e-8)
    maximum_additivity_error = float(np.max(np.abs(reconstructed - probabilities)))
    synthetic_additivity_error = None

    importance_rows: list[dict[str, object]] = []
    binned_rows: list[dict[str, object]] = []
    for column, feature in enumerate(features):
        values = explain[:, column]
        effects = shap_values[:, column]
        valid = np.isfinite(values) & np.isfinite(effects)
        importance_rows.append(
            {
                "model_size": model_size,
                "feature": feature,
                "display_name": module.DISPLAY_NAMES.get(feature, feature),
                "mean_abs_shap": float(np.nanmean(np.abs(effects))),
                "mean_signed_shap": float(np.nanmean(effects)),
                "n_explained": int(len(effects)),
                "n_nonmissing_feature": None if 0<int(valid.sum())<MIN_AGGREGATE_CELL_N else int(valid.sum()),
            }
        )
        if valid.sum() < 10:
            continue
        valid_values = values[valid]
        valid_effects = effects[valid]
        unique_values = np.unique(valid_values)
        if len(unique_values) <= 5:
            counts = np.asarray(
                [(valid_values == value).sum() for value in unique_values],
                dtype=int,
            )
            if counts.min() < MIN_AGGREGATE_CELL_N:
                continue
            bins = np.searchsorted(unique_values, valid_values)
            bin_count = int(len(unique_values))
            bin_type = "observed category"
        else:
            bins, bin_count = continuous_quantile_bins(valid_values)
            if bin_count == 0:
                continue
            bin_type = "adaptive equal-frequency quantile"
        for bin_index in range(bin_count):
            use = bins == bin_index
            if not np.any(use):
                continue
            binned_rows.append(
                {
                    "model_size": model_size,
                    "feature": feature,
                    "display_name": module.DISPLAY_NAMES.get(feature, feature),
                    "bin_index": bin_index + 1,
                    "bin_total": bin_count,
                    "bin_type": bin_type,
                    "feature_median": float(np.nanmedian(valid_values[use])),
                    "shap_median": float(np.nanmedian(valid_effects[use])),
                    "shap_q25": float(np.nanpercentile(valid_effects[use], 25)),
                    "shap_q75": float(np.nanpercentile(valid_effects[use], 75)),
                    "n": int(use.sum()),
                }
            )

    risk_rows: list[dict[str, object]] = []
    lower = probabilities <= np.quantile(probabilities, 0.25)
    higher = probabilities >= np.quantile(probabilities, 0.75)
    for label, use in (("Lower-risk quartile", lower), ("Higher-risk quartile", higher)):
        for column, feature in enumerate(features):
            values = shap_values[use, column]
            risk_rows.append(
                {
                    "model_size": model_size,
                    "risk_group": label,
                    "feature": feature,
                    "display_name": module.DISPLAY_NAMES.get(feature, feature),
                    "mean_shap": float(np.nanmean(values)),
                    "mean_abs_shap": float(np.nanmean(np.abs(values))),
                    "n": int(use.sum()),
                }
            )

    # Export only synthetic reference profiles for local explanations.
    if model_size == "full":
        requested_profiles = {
            "Synthetic lower-risk profile": {
                "age": 55, "female": 0, "hours_to_hypofibrinogenemia": 2,
                "index_fibrinogen": 190, "hemoglobin": 11, "platelet": 180,
                "wbc": 8, "albumin": 4, "bicarbonate": 25, "bun": 15,
                "calcium": 9, "chloride": 103, "creatinine": 0.8,
                "glucose": 110, "sodium": 140, "potassium": 4,
                "bilirubin": 0.8, "lactate": 1.2, "inr": 1.0, "pt": 12,
                "ptt": 28, "heart_rate": 80, "mean_bp": 80,
                "resp_rate": 16, "spo2": 98, "invasive_ventilation": 0,
            },
            "Synthetic higher-risk profile": {
                "age": 75, "female": 0, "hours_to_hypofibrinogenemia": 10,
                "index_fibrinogen": 80, "hemoglobin": 8, "platelet": 70,
                "wbc": 3.5, "albumin": 2.2, "bicarbonate": 15, "bun": 45,
                "calcium": 7.5, "chloride": 112, "creatinine": 2.5,
                "glucose": 180, "sodium": 145, "potassium": 5,
                "bilirubin": 5, "lactate": 5, "inr": 1.8, "pt": 20,
                "ptt": 60, "heart_rate": 115, "mean_bp": 60,
                "resp_rate": 28, "spo2": 92, "invasive_ventilation": 1,
            },
        }
        fit_medians = fit.median(axis=0, skipna=True)
        fit_q01 = fit.quantile(0.01)
        fit_q99 = fit.quantile(0.99)
        profile_names: list[str] = []
        profile_values: list[list[float]] = []
        for profile_name, requested in requested_profiles.items():
            values: list[float] = []
            for feature in features:
                value = float(requested.get(feature, fit_medians[feature]))
                if feature != "invasive_ventilation":
                    value = float(np.clip(value, fit_q01[feature], fit_q99[feature]))
                values.append(value)
            profile_names.append(profile_name)
            profile_values.append(values)
        profile_array = np.asarray(profile_values, dtype=float)
        profile_explanation = explainer(
            profile_array,
            max_evals=2 * len(features) + 1,
            batch_size="auto",
            silent=True,
        )
        profile_shap = np.asarray(profile_explanation.values, dtype=float)
        profile_base = np.asarray(profile_explanation.base_values, dtype=float).reshape(-1)
        profile_probability = np.asarray(predict_fn(profile_array), dtype=float)
        np.testing.assert_allclose(profile_base + profile_shap.sum(axis=1), profile_probability,
                                   rtol=1.e-7, atol=1.e-8)
        synthetic_additivity_error = float(np.max(np.abs(profile_base + profile_shap.sum(axis=1)-profile_probability)))
        synthetic_rows: list[dict[str, object]] = []
        for row_index, profile_name in enumerate(profile_names):
            for column, feature in enumerate(features):
                synthetic_rows.append(
                    {
                        "model_size": model_size,
                        "profile": profile_name,
                        "synthetic_only": True,
                        "feature": feature,
                        "display_name": module.DISPLAY_NAMES.get(feature, feature),
                        "value": float(profile_array[row_index, column]),
                        "unit": UNITS.get(feature, ""),
                        "shap": float(profile_shap[row_index, column]),
                        "base_value": float(profile_base[row_index]),
                        "predicted_probability": float(profile_probability[row_index]),
                        "additivity_check": float(
                            profile_base[row_index] + profile_shap[row_index].sum()
                        ),
                    }
                )
        pd.DataFrame(synthetic_rows).to_csv(
            output / "full_shap_synthetic_waterfalls.csv", index=False
        )

    pd.DataFrame(importance_rows).sort_values("mean_abs_shap", ascending=False).to_csv(
        output / f"{model_size}_shap_importance.csv", index=False
    )
    pd.DataFrame(binned_rows).to_csv(
        output / f"{model_size}_shap_binned_dependence.csv", index=False
    )
    pd.DataFrame(risk_rows).to_csv(
        output / f"{model_size}_shap_risk_group_summary.csv", index=False
    )
    (output / f"{model_size}_shap_validation.json").write_text(json.dumps({
        "status":"PASS", "model_size":model_size,
        "explained_output":"Positive-class calibrated ensemble probability, including all fitted preprocessing",
        "algorithm":"permutation", "masker":"Independent; marginal training-background masking",
        "background_n":background_n,"background_source":"MIMIC-IV model-fitting partition",
        "explanation_n":explain_n,"explanation_source":"MIMIC-IV internal-test partition",
        "sampling_seed":module.SEED+(0 if model_size=="full" else 1000),
        "explainer_seed":module.SEED,"max_evals":2*len(features)+1,
        "permutation_budget":"one forward/reverse pair; approximate attribution for higher-order interactions",
        "maximum_absolute_additivity_error":maximum_additivity_error,
        "synthetic_profile_maximum_absolute_additivity_error":synthetic_additivity_error,
        "additivity_rtol":1.e-7,"additivity_atol":1.e-8,
        "model_sha256":module.sha256(results/model_size/"locked_model.pkl"),
        "aggregation_script_sha256":module.sha256(Path(__file__)),
        "versions":{name:importlib.metadata.version(name) for name in ("shap","numpy","pandas","scikit-learn")},
        "patient_level_explanations_written":False,
        "interpretation":"Model behavior under the stated marginal masking game, not causal effects or a fairness assessment"
    },indent=2),encoding="utf-8")


def input_ranges(module, frame: pd.DataFrame, fit_positions: np.ndarray, results: Path, output: Path) -> None:
    lock = load_study_bundle(results / "compact" / "locked_model.pkl", "compact")
    rows = []
    fit = frame.iloc[fit_positions]
    for order, feature in enumerate(lock["features"], start=1):
        values = pd.to_numeric(fit[feature], errors="coerce")
        rows.append(
            {
                "input_order": order,
                "feature": feature,
                "display_name": module.DISPLAY_NAMES.get(feature, feature),
                "unit": UNITS.get(feature, ""),
                "q01": float(values.quantile(0.01)),
                "median": float(values.median()),
                "q99": float(values.quantile(0.99)),
                "missing_rate": float(values.isna().mean()),
            }
        )
    pd.DataFrame(rows).to_csv(output / "compact_model_input_ranges.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    selection = json.loads(
        (args.results / "selected_features_fit_only.json").read_text(encoding="utf-8")
    )
    for size in ("full", "compact"):
        validate_features(size, selection[size + "_features"])
        validate_metadata(args.results / size, size)
    if args.output is None:
        args.output = args.results / "figure_source_aggregates"
    args.output.mkdir(parents=True, exist_ok=True)

    module = load_model_module()
    mimiciv = module.run_psql("mimiciv")
    fit_positions, calibration_positions, test_positions = module.split_positions(
        mimiciv["outcome"].astype(int).to_numpy()
    )
    candidate = selection["screened_features"]
    selected = selection["full_features"]
    fit_frame = mimiciv.iloc[fit_positions]
    save_matrix(
        fit_frame[candidate].astype(float).corr(method="pearson", min_periods=30).abs(),
        args.output / "candidate_absolute_correlation.csv",
    )
    save_matrix(
        fit_frame[selected].astype(float).corr(method="pearson", min_periods=30).abs(),
        args.output / "selected_absolute_correlation.csv",
    )
    lasso_paths(module, mimiciv, fit_positions, args.output, selection)
    shap_aggregates(module, mimiciv, fit_positions, test_positions, "full", args.results, args.output)
    shap_aggregates(module, mimiciv, fit_positions, test_positions, "compact", args.results, args.output)
    input_ranges(module, mimiciv, fit_positions, args.results, args.output)
    manifest = {
        "status": "complete",
        "development_source": "MIMIC-IV 60% fitting partition",
        "explanation_source": "MIMIC-IV untouched 25% internal test; deterministic aggregate sample",
        "row_level_artifacts_written": False,
        "fit_n": int(len(fit_positions)),
        "calibration_n_not_used_for_aggregates": int(len(calibration_positions)),
        "test_n": int(len(test_positions)),
        "shap_method": "permutation SHAP on locked equal-weight calibrated ensemble",
        "shap_export": (
            "feature-level and privacy-preserving adaptive-bin aggregates plus two "
            "explicitly synthetic local profiles; no real-patient local explanation"
        ),
        "minimum_aggregate_cell_n": MIN_AGGREGATE_CELL_N,
    }
    (args.output / "aggregate_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
