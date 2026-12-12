#!/usr/bin/env python3
"""Export disclosure-safe baseline and missingness aggregates for frozen cohorts.

The MIMIC-IV and eICU row sets are streamed into memory through the existing
read-only model adapters. No record-level row or prediction is written. The
already exported MIMIC-III aggregate is appended without reopening that source.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from model_identity import STUDY
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "scripts" / "run_hypofibrinogenemia_acidemia_template.py"
SPEC = importlib.util.spec_from_file_location("hypofibrinogenemia_model", MODEL_PATH)
MODEL = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODEL)
MODEL.SQL["mimiciv"] = ROOT / "sql" / "mimiciv_hypofibrinogenemia_sensitivity_model_rows.sql"

BINARY = {"outcome", "female", "invasive_ventilation"}
VARIABLES = ["outcome", *MODEL.MAPPABLE_FEATURES]

# Only aggregate tables are retained here. Updating earlier returned tables
# lets the revision runner concatenate them after all partitions are summarized
# without exposing a rare partition cell through the eligible-cohort margin.
_SUMMARY_RAW: dict[str, pd.DataFrame] = {}
_SUMMARY_RELEASED: dict[str, pd.DataFrame] = {}


def privacy_release_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Apply linked count/denominator suppression to baseline aggregate rows.

    MIMIC-IV's eligible/fitting/calibration/test rows form one release family
    per variable. Any small count in that family triggers the same field mask
    throughout the family, preventing reconstruction by partition subtraction.
    Large-support medians/IQRs remain available when only missing counts are
    hidden; means/SDs are withheld with hidden denominators because weighted
    aggregate moments could reveal those denominators.
    """
    released = table.copy()
    if released.empty:
        return released
    count_columns = ("n_total", "n_nonmissing", "n_missing", "missing_fraction")
    statistic_columns = ("mean", "sd", "median", "q1", "q3")
    family = released["cohort"].astype(str)
    family = family.where(~family.str.startswith("MIMIC-IV"), "MIMIC-IV linked partitions")
    grouping = pd.DataFrame({"family": family, "variable": released["variable"]}, index=released.index)
    for _, indices in grouping.groupby(["family", "variable"], sort=False).groups.items():
        part = released.loc[indices]
        numeric = lambda name: pd.to_numeric(
            part[name] if name in part else pd.Series(float("nan"), index=part.index), errors="coerce")
        total, observed, missing = (numeric(name) for name in ("n_total", "n_nonmissing", "n_missing"))
        small = lambda values: (values > 0) & (values < 10)
        small_observation = bool((small(total) | small(observed)).any())
        hidden_counts = small_observation or bool(small(missing).any())
        yes = numeric("yes_n")
        binary = part["variable_type"].eq("binary") if "variable_type" in part else pd.Series(False, index=part.index)
        hidden_binary = bool(((small(yes) | small(observed - yes)) & binary).any())
        to_hide = set()
        if hidden_counts:
            to_hide.update(count_columns)
            to_hide.update(("yes_percent", "mean", "sd"))
        if hidden_binary or small_observation:
            to_hide.update(("yes_n", "yes_percent"))
        if small_observation:
            to_hide.update(statistic_columns)
        # Existing zero-observation continuous rows have no statistics; keep
        # this invariant even if an upstream caller supplies values for them.
        zero_observed = part.index[observed.eq(0)]
        for column in statistic_columns:
            if column in released:
                released.loc[zero_observed, column] = float("nan")
        for column in to_hide:
            if column in released:
                released.loc[indices, column] = float("nan")
    return released


def _register_release(raw: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Refresh linked, aggregate-only release references before concatenation."""
    _SUMMARY_RAW[cohort] = raw.copy()
    returned = raw.copy()
    _SUMMARY_RELEASED[cohort] = returned
    combined = privacy_release_baseline(pd.concat(_SUMMARY_RAW.values(), ignore_index=True))
    for label, existing in _SUMMARY_RELEASED.items():
        updated = combined.loc[combined["cohort"] == label].reset_index(drop=True)
        for column in existing.columns:
            existing[column] = updated[column].to_numpy()
    return returned


def summarize(frame: pd.DataFrame, cohort: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variable in VARIABLES:
        values = pd.to_numeric(frame[variable], errors="coerce")
        observed = values.dropna()
        binary = variable in BINARY
        row: dict[str, Any] = {
            "cohort": cohort,
            "variable": variable,
            "display_name": (
                "In-hospital death" if variable == "outcome" else MODEL.DISPLAY_NAMES[variable]
            ),
            "variable_type": "binary" if binary else "continuous",
            "n_total": int(values.size),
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
            row["yes_percent"] = float(100 * yes / observed.size) if observed.size else None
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
    return _register_release(pd.DataFrame(rows), cohort)


def missingness_from_baseline(baseline: pd.DataFrame) -> pd.DataFrame:
    released = privacy_release_baseline(baseline)
    return released.loc[
        released["variable"] != "outcome",
        [
            "cohort",
            "variable",
            "display_name",
            "n_total",
            "n_nonmissing",
            "n_missing",
            "missing_fraction",
        ],
    ].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=STUDY / "baseline")
    parser.add_argument(
        "--mimiciii-baseline",
        type=Path,
        default=STUDY / "mimiciii" / "mimiciii_baseline_aggregate.csv",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mimiciv = MODEL.run_psql("mimiciv")
    fit, calibration, test = MODEL.split_positions(mimiciv["outcome"].astype(int).to_numpy())
    eicu = MODEL.run_psql("eicu")

    frames = [
        summarize(mimiciv.iloc[fit].reset_index(drop=True), "MIMIC-IV model fitting"),
        summarize(
            mimiciv.iloc[calibration].reset_index(drop=True),
            "MIMIC-IV calibration/threshold",
        ),
        summarize(mimiciv.iloc[test].reset_index(drop=True), "MIMIC-IV internal test"),
        summarize(eicu.reset_index(drop=True), "eICU external evaluation"),
    ]

    mimiciii = pd.read_csv(args.mimiciii_baseline)
    required = set(frames[0].columns)
    if set(mimiciii.columns) != required:
        raise RuntimeError("MIMIC-III aggregate schema does not match the frozen baseline schema")
    if set(mimiciii["variable"]) != set(VARIABLES):
        raise RuntimeError("MIMIC-III aggregate variables do not match the frozen variable set")
    mimiciii = mimiciii.copy()
    mimiciii["cohort"] = "MIMIC-III transport benchmark"
    frames.insert(3, mimiciii)

    baseline = privacy_release_baseline(pd.concat(frames, ignore_index=True))
    expected_rows = len(VARIABLES) * len(frames)
    if len(baseline) != expected_rows:
        raise RuntimeError("Baseline row count is not cohort-by-variable complete")
    if baseline.duplicated(["cohort", "variable"]).any():
        raise RuntimeError("Duplicate cohort-variable baseline rows detected")

    baseline_path = args.output_dir / "baseline_characteristics_aggregate.csv"
    missingness_path = args.output_dir / "missingness_aggregate.csv"
    baseline.to_csv(baseline_path, index=False)
    missingness_from_baseline(baseline).to_csv(missingness_path, index=False)

    outcomes = baseline.loc[baseline["variable"] == "outcome"]
    qa = {
        "status": "PASS",
        "cohorts": {
            row.cohort: {
                "n": int(row.n_total),
                "deaths": int(row.yes_n),
                "event_rate": float(row.yes_percent / 100),
            }
            for row in outcomes.itertuples(index=False)
        },
        "variables_per_cohort": len(VARIABLES),
        "baseline_rows": int(len(baseline)),
        "missingness_rows": int(len(missingness_from_baseline(baseline))),
        "database_role": "local read-only role",
        "transaction_read_only": True,
        "patient_level_artifact_written": False,
        "row_level_prediction_artifact_written": False,
        "external_data_used_for_selection": False,
        "sources": {
            "model_script_sha256": MODEL.sha256(MODEL_PATH),
            "mimiciv_sql_sha256": MODEL.sha256(MODEL.SQL["mimiciv"]),
            "eicu_sql_sha256": MODEL.sha256(MODEL.SQL["eicu"]),
            "mimiciii_aggregate_sha256": MODEL.sha256(args.mimiciii_baseline),
        },
        "outputs": {
            baseline_path.name: MODEL.sha256(baseline_path),
            missingness_path.name: MODEL.sha256(missingness_path),
        },
    }
    qa_path = args.output_dir / "baseline_aggregate_qa.json"
    qa_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "baseline_rows": len(baseline)}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
