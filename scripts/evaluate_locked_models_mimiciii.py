#!/usr/bin/env python3
"""Apply the already locked MIMIC-IV models to MIMIC-III.

This adapter deliberately does not repeat feature selection, candidate ranking,
ensemble selection, calibration or threshold choice. Patient rows and row-level
predictions remain in memory; only aggregate metrics and curve coordinates are
written to the requested output directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from model_identity import DEVELOPMENT, STUDY, load_study_bundle
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "scripts" / "run_hypofibrinogenemia_acidemia_template.py"
SPEC = importlib.util.spec_from_file_location("hypofibrinogenemia_model", MODEL_PATH)
MODEL = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODEL)
from transport_extension import configure
configure(MODEL)
MIMICIV_LIGHT_SQL = ROOT / "sql" / "mimiciv_hypofibrinogenemia_sensitivity_model_rows.sql"
MODEL.SQL["mimiciv"] = MIMICIV_LIGHT_SQL


def write_mimiciii_descriptives(frame: pd.DataFrame, output: Path) -> dict[str, str]:
    missingness = pd.DataFrame(
        [
            {
                "cohort": "MIMIC-III transport benchmark",
                "feature": feature,
                "display_name": MODEL.DISPLAY_NAMES[feature],
                "missing_fraction": float(frame[feature].isna().mean()),
            }
            for feature in MODEL.MAPPABLE_FEATURES
        ]
    )
    missingness_path = output / "mimiciii_feature_missingness_aggregate.csv"
    missingness.to_csv(missingness_path, index=False)

    rows: list[dict[str, Any]] = []
    variables = ["outcome", *MODEL.MAPPABLE_FEATURES]
    for variable in variables:
        values = pd.to_numeric(frame[variable], errors="coerce")
        observed = values.dropna()
        binary = variable in {"outcome", "female", "invasive_ventilation"}
        row: dict[str, Any] = {
            "cohort": "MIMIC-III transport benchmark",
            "variable": variable,
            "display_name": "In-hospital death" if variable == "outcome" else MODEL.DISPLAY_NAMES[variable],
            "variable_type": "binary" if binary else "continuous",
            "n_total": int(len(values)),
            "n_nonmissing": int(observed.size),
            "n_missing": int(values.isna().sum()),
            "missing_fraction": float(values.isna().mean()),
            "yes_n": None,
            "yes_percent": None,
            "mean": None,
            "sd": None,
            "median": None,
            "q1": None,
            "q3": None,
        }
        if binary:
            yes = int((observed == 1).sum())
            row["yes_n"] = yes
            row["yes_percent"] = float(100.0 * yes / observed.size) if observed.size else None
        elif observed.size:
            row.update(
                {
                    "mean": float(observed.mean()),
                    "sd": float(observed.std(ddof=1)) if observed.size > 1 else None,
                    "median": float(observed.median()),
                    "q1": float(observed.quantile(0.25)),
                    "q3": float(observed.quantile(0.75)),
                }
            )
        rows.append(row)
    baseline_path = output / "mimiciii_baseline_aggregate.csv"
    pd.DataFrame(rows).to_csv(baseline_path, index=False)
    return {
        missingness_path.name: MODEL.sha256(missingness_path),
        baseline_path.name: MODEL.sha256(baseline_path),
    }


def restore_locked_bundle(model_size: str, locked_root: Path, output: Path) -> dict[str, Any]:
    source = locked_root / model_size
    model_path = source / "locked_model.pkl"
    ranking_path = source / "development_only_ensemble_ranking.csv"
    if not model_path.exists() or not ranking_path.exists():
        raise FileNotFoundError(
            f"Locked {model_size} model or development ranking is missing under {source}"
        )
    bundle = load_study_bundle(model_path, model_size)
    required = {
        "winner_models",
        "locked_model",
        "locked_components",
        "threshold",
        "features",
    }
    missing = required.difference(bundle)
    if missing:
        raise RuntimeError(f"Locked {model_size} bundle lacks keys: {sorted(missing)}")
    ranking = pd.read_csv(ranking_path)
    if ranking.empty or ranking.iloc[0]["name"] != bundle["locked_model"]:
        raise RuntimeError("The ranking and fitted model do not describe the same ensemble.")
    model_output = output / model_size
    model_output.mkdir(parents=True, exist_ok=True)
    return {
        "model_size": model_size,
        "winner_models": bundle["winner_models"],
        "locked_name": bundle["locked_model"],
        "locked_components": bundle["locked_components"],
        "threshold": float(bundle["threshold"]),
        "features": list(bundle["features"]),
        "ensemble_ranking": ranking,
        "output": model_output,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--locked-root",
        type=Path,
        default=DEVELOPMENT,
    )
    parser.add_argument("--output-dir", type=Path, default=STUDY / "mimiciii")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.output_dir.resolve() == args.locked_root.resolve():
        raise ValueError("Use separate development and transport output directories.")
    locks = {
        size: restore_locked_bundle(size, args.locked_root, args.output_dir)
        for size in ("full", "compact")
    }
    # MIMIC-IV is reopened only to reconstruct the frozen fibrinogen-only
    # comparator on the original fitting/calibration partitions.
    mimiciv = MODEL.run_psql("mimiciv")
    fit_positions, calibration_positions, _ = MODEL.split_positions(
        mimiciv["outcome"].astype(int).to_numpy()
    )
    mimiciv_fit = mimiciv.iloc[fit_positions].reset_index(drop=True)
    mimiciv_calibration = mimiciv.iloc[calibration_positions].reset_index(drop=True)

    mimiciii = MODEL.run_psql("mimiciii")
    descriptive_hashes = write_mimiciii_descriptives(mimiciii, args.output_dir)
    cohort = [("MIMIC-III transport benchmark", mimiciii.reset_index(drop=True))]

    evaluations = {
        size: MODEL.evaluate_lock(
            lock,
            cohort,
            mimiciv_fit,
            mimiciv_calibration,
        )
        for size, lock in locks.items()
    }
    manifest = {
        "status": "complete",
        "cohort_role": "temporal/database transport benchmark; not independent external validation",
        "n": int(len(mimiciii)),
        "events": int(mimiciii["outcome"].sum()),
        "event_rate": float(mimiciii["outcome"].mean()),
        "external_data_used_for_selection": False,
        "recalibration_performed": False,
        "threshold_changed": False,
        "patient_level_artifact_written": False,
        "row_level_prediction_artifact_written": False,
        "model_script_sha256": MODEL.sha256(MODEL_PATH),
        "transport_extension_sha256": MODEL.sha256(MODEL_PATH.with_name("transport_extension.py")),
        "mimiciv_lightweight_sql_sha256": MODEL.sha256(MIMICIV_LIGHT_SQL),
        "mimiciii_sql_sha256": MODEL.sha256(MODEL.SQL["mimiciii"]),
        "aggregate_descriptive_sha256": descriptive_hashes,
        "locked_models": {
            size: {
                "name": lock["locked_name"],
                "components": lock["locked_components"],
                "threshold": lock["threshold"],
                "features": lock["features"],
                "metrics": evaluations[size]["metrics"],
            }
            for size, lock in locks.items()
        },
    }
    (args.output_dir / "mimiciii_transport_manifest.json").write_text(
        json.dumps(MODEL.json_safe(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "n": manifest["n"], "events": manifest["events"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
