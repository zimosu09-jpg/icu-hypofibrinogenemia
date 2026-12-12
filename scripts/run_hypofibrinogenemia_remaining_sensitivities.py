#!/usr/bin/env python3
"""Evaluate frozen hypofibrinogenemia models in prespecified sensitivity strata.

Patient rows and predictions remain in memory. Only aggregate support, performance,
uncertainty and provenance files are written.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from model_identity import DEVELOPMENT, REFERENCE_SHA, STUDY, load_study_bundle
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PSQL = Path(os.environ.get("HYP_PSQL") or shutil.which("psql") or "psql")
LOCKED = DEVELOPMENT
SQL = {
    "mimiciv": ROOT / "sql" / "mimiciv_hypofibrinogenemia_sensitivity_model_rows.sql",
    "eicu": ROOT / "sql" / "sensitivity" / "eicu_hypofibrinogenemia_model_rows.sql",
    "mimiciii": ROOT / "sql" / "mimiciii_hypofibrinogenemia_model_rows.sql",
}
SENSITIVITY_METADATA_SQL = {
    "mimiciv": ROOT / "sql" / "mimiciv_hypofibrinogenemia_sensitivity_metadata.sql",
}
TREATMENT_METADATA_SQL = {
    "mimiciv": ROOT / "sql" / "mimiciv_hypofibrinogenemia_treatment_metadata.sql",
}
DIAGNOSIS_METADATA_SQL = {
    "mimiciv": ROOT / "sql" / "mimiciv_hypofibrinogenemia_diagnosis_metadata.sql",
}
EXPECTED = {
    "mimiciv": {"n": 1596, "events": 231, "full": 0.9126143697572268, "mini": 0.9061446490017919},
    "eicu": {"n": 2132, "events": 420, "full": 0.8762502781486425, "mini": 0.864376112594571},
}
SEED = 42
BOOTSTRAPS = 1000
MIN_N = 50
MIN_EVENTS = 10
MIN_SURVIVORS = 10


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


MODEL = import_module("hypofibrinogenemia_model", ROOT / "scripts" / "run_hypofibrinogenemia_acidemia_template.py")
ADD = import_module("hypofibrinogenemia_additional", ROOT / "scripts" / "run_hypofibrinogenemia_additional_analyses.py")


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
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_sql(database: str, sql_path: Path) -> pd.DataFrame:
    command = [
        str(PSQL), "-X", "-w", "-q", "--csv", "--set=ON_ERROR_STOP=1",
        "--dbname=" + database, "--set=fibrinogen_threshold=200",
    ]
    if database == "eicu":
        command.append("--set=cohort_mode=historical")
    command.append("--file=" + str(sql_path))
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
        raise RuntimeError(f"{database} SQL failed ({sql_path.name}): {completed.stderr.strip()}")
    if completed.stderr.strip():
        raise RuntimeError(f"{database} SQL emitted stderr ({sql_path.name}): {completed.stderr.strip()}")
    frame = pd.read_csv(io.StringIO(completed.stdout))
    forbidden = {
        "subject_id", "hadm_id", "stay_id", "icustay_id", "patientunitstayid",
        "uniquepid", "hospitalid", "charttime", "cutoff_time", "cutoff_offset",
        "admittime", "dischtime", "deathtime", "row_id", "labevent_id",
    }
    present = forbidden.intersection(frame.columns)
    if present:
        raise RuntimeError(f"identifier or source time crossed boundary: {sorted(present)}")
    return frame


def append_ordered_metadata(
    core: pd.DataFrame,
    metadata: pd.DataFrame,
    additions: list[str],
    label: str,
) -> pd.DataFrame:
    if len(core) != len(metadata):
        raise RuntimeError(
            f"MIMIC-IV {label} row count differs: core={len(core)}, metadata={len(metadata)}"
        )
    signatures = [
        "split_bucket", "outcome", "age", "female",
        "hours_to_hypofibrinogenemia", "index_fibrinogen",
    ]
    mismatches: list[str] = []
    for column in signatures:
        if column not in core or column not in metadata:
            mismatches.append(column + " (missing)")
            continue
        if pd.api.types.is_numeric_dtype(core[column]) and pd.api.types.is_numeric_dtype(metadata[column]):
            equal = np.allclose(
                core[column].to_numpy(dtype=float),
                metadata[column].to_numpy(dtype=float),
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
        else:
            left = core[column].astype("string").fillna("<NA>").to_numpy()
            right = metadata[column].astype("string").fillna("<NA>").to_numpy()
            equal = bool(np.array_equal(left, right))
        if not equal:
            mismatches.append(column)
    if mismatches:
        raise RuntimeError(
            f"MIMIC-IV ordered {label} failed cohort reconciliation: "
            + ", ".join(mismatches)
        )
    missing = [column for column in additions if column not in metadata]
    if missing:
        raise RuntimeError(f"MIMIC-IV {label} lacks {missing}")
    merged = core.copy()
    for column in additions:
        merged[column] = metadata[column].to_numpy()
    return merged


def reconcile_mimiciv_metadata(core: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    additions = [
        "fibrinogen_threshold", "calendar_era", "icu_type",
        "preindex_fibrinogen_count",
    ]
    return append_ordered_metadata(core, metadata, additions, "sensitivity metadata")


def reconcile_mimiciv_diagnosis(core: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    additions = [
        "trauma_flag", "sepsis_flag", "chronic_liver_disease_flag",
        "hematologic_malignancy_flag",
    ]
    return append_ordered_metadata(core, metadata, additions, "diagnosis metadata")


def reconcile_mimiciv_treatment(core: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    additions = ["plasma_flag", "cryoprecipitate_flag", "documented_preindex_plasma_cryo"]
    return append_ordered_metadata(core, metadata, additions, "treatment metadata")


def stream_sql(database: str) -> pd.DataFrame:
    if database == "mimiciv":
        treatment = read_sql(database, TREATMENT_METADATA_SQL[database])
        diagnosis = read_sql(database, DIAGNOSIS_METADATA_SQL[database])
        metadata = read_sql(database, SENSITIVITY_METADATA_SQL[database])
        frame = read_sql(database, SQL[database])
        frame = reconcile_mimiciv_metadata(frame, metadata)
        frame = reconcile_mimiciv_diagnosis(frame, diagnosis)
        frame = reconcile_mimiciv_treatment(frame, treatment)
        del metadata
        del diagnosis
        del treatment
    else:
        frame = read_sql(database, SQL[database])
    required = {
        "outcome", *MODEL.MAPPABLE_FEATURES, "fibrinogen_threshold",
        "icu_type", "preindex_fibrinogen_count", "trauma_flag", "sepsis_flag",
        "chronic_liver_disease_flag", "hematologic_malignancy_flag",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"{database} sensitivity extraction lacks {sorted(missing)}")
    if frame.empty or frame["outcome"].nunique() != 2:
        raise RuntimeError(f"{database} cohort empty or single-class")
    return frame


def load_locks() -> dict[str, dict[str, Any]]:
    locks: dict[str, dict[str, Any]] = {}
    for key, folder in (("full", "full"), ("mini", "compact")):
        locks[key] = load_study_bundle(LOCKED / folder / "locked_model.pkl", folder)
    if list(locks["full"]["features"]) != list(ADD.FULL_FEATURES):
        raise RuntimeError("full locked feature contract changed")
    if list(locks["mini"]["features"]) != list(ADD.MINI_FEATURES):
        raise RuntimeError("compact model predictor names or order changed")
    return locks


def reportable(mask: np.ndarray, y: np.ndarray) -> bool:
    subset = y[mask]
    return (
        len(subset) >= MIN_N
        and int(subset.sum()) >= MIN_EVENTS
        and int(len(subset) - subset.sum()) >= MIN_SURVIVORS
        and np.unique(subset).size == 2
    )


def definitions(frame: pd.DataFrame, database: str) -> list[tuple[str, str, np.ndarray, str]]:
    n = len(frame)
    rows: list[tuple[str, str, np.ndarray, str]] = [
        ("overall", "All eligible", np.ones(n, dtype=bool), "primary <200-mg/dL index"),
        ("severe_at_index", "Index fibrinogen <150 mg/dL", frame["index_fibrinogen"].to_numpy() < 150, "nested at primary time zero"),
        ("severe_at_index", "Index fibrinogen <100 mg/dL", frame["index_fibrinogen"].to_numpy() < 100, "nested at primary time zero"),
        ("disease", "Trauma", frame["trauma_flag"].fillna(0).to_numpy() == 1, "retrospective code in MIMIC; documented by t0 in eICU"),
        ("disease", "Sepsis", frame["sepsis_flag"].fillna(0).to_numpy() == 1, "retrospective code in MIMIC; documented by t0 in eICU"),
        ("disease", "Chronic liver disease", frame["chronic_liver_disease_flag"].fillna(0).to_numpy() == 1, "retrospective code in MIMIC; documented by t0 in eICU"),
        ("disease", "Hematologic malignancy", frame["hematologic_malignancy_flag"].fillna(0).to_numpy() == 1, "retrospective code in MIMIC; documented by t0 in eICU"),
        ("disease", "Thrombocytopenia <100 x10^9/L", frame["platelet"].to_numpy(dtype=float) < 100, "latest pre-index platelet"),
        ("measurement_timing", "Detected 0-6 h", frame["hours_to_hypofibrinogenemia"].to_numpy(dtype=float) <= 6, "time from ICU admission"),
        ("measurement_timing", "Detected >6-12 h", (frame["hours_to_hypofibrinogenemia"].to_numpy(dtype=float) > 6) & (frame["hours_to_hypofibrinogenemia"].to_numpy(dtype=float) <= 12), "time from ICU admission"),
        ("measurement_timing", "Detected >12-24 h", frame["hours_to_hypofibrinogenemia"].to_numpy(dtype=float) > 12, "time from ICU admission"),
        ("measurement_count", "One pre-index fibrinogen result", frame["preindex_fibrinogen_count"].to_numpy(dtype=float) == 1, "count no later than t0"),
        ("measurement_count", "At least two pre-index fibrinogen results", frame["preindex_fibrinogen_count"].to_numpy(dtype=float) >= 2, "count no later than t0"),
    ]
    for value in sorted(frame["icu_type"].dropna().astype(str).unique().tolist()):
        rows.append(("icu_type", value, frame["icu_type"].astype(str).to_numpy() == value, "source-native ICU type"))
    if database == "mimiciv" and "calendar_era" in frame:
        for value in sorted(frame["calendar_era"].dropna().astype(str).unique().tolist()):
            rows.append(("calendar_era", value, frame["calendar_era"].astype(str).to_numpy() == value, "deidentified anchor-year group"))
        if "documented_preindex_plasma_cryo" in frame:
            treatment = frame["documented_preindex_plasma_cryo"].fillna(0).to_numpy() == 1
            rows.extend([
                ("treatment_context", "No documented pre-index plasma/cryoprecipitate", ~treatment, "descriptive; non-causal"),
                ("treatment_context", "Documented pre-index plasma/cryoprecipitate", treatment, "descriptive; non-causal"),
            ])
    return rows


def evaluate(database: str, frame: pd.DataFrame, locks: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if database == "mimiciv":
        _, _, test = ADD.split_positions(frame["outcome"].astype(int).to_numpy())
        frame = frame.iloc[test].reset_index(drop=True)
        evaluation_role = "untouched internal test"
    elif database == "eicu":
        evaluation_role = "independent multicentre external evaluation"
    else:
        evaluation_role = "temporal/database transport benchmark; not independent"

    y = frame["outcome"].astype(int).to_numpy()
    groups = frame["site_cluster"].astype(int).to_numpy() if database == "eicu" else None
    definition_rows = definitions(frame, database)
    output: list[dict[str, Any]] = []
    probabilities = {name: ADD.selected_probability(lock, frame) for name, lock in locks.items()}

    for model_name, lock in locks.items():
        model_label = "Full ensemble" if model_name == "full" else "Mini-model"
        complete = frame[list(lock["features"])].notna().all(axis=1).to_numpy()
        current = definition_rows + [
            ("complete_case", f"All {len(lock['features'])} locked inputs observed", complete, "before frozen imputation")
        ]
        for index, (analysis, stratum, mask, note) in enumerate(current):
            mask = np.asarray(mask, dtype=bool)
            n = int(mask.sum())
            events = int(y[mask].sum()) if n else 0
            ok = reportable(mask, y)
            row: dict[str, Any] = {
                "database": database,
                "evaluation_role": evaluation_role,
                "analysis": analysis,
                "stratum": stratum,
                "model": model_label,
                "n": n,
                "events": events,
                "survivors": int(n - events),
                "event_rate": float(events / n) if n else math.nan,
                "reportable": ok,
                "bootstrap_unit": "hospital" if database == "eicu" else "patient",
                "bootstrap_replicates": 0,
                "definition_note": note,
            }
            for metric in ("auroc", "auprc", "brier", "log_loss", "calibration_intercept", "calibration_slope", "observed_expected_ratio", "sensitivity", "specificity", "ppv", "npv", "f1"):
                row[metric] = math.nan
            for metric in ("auroc", "auprc", "brier"):
                row[metric + "_low"] = math.nan
                row[metric + "_high"] = math.nan
            if ok:
                yy = y[mask]
                pp = probabilities[model_name][mask]
                point = MODEL.point_metrics(yy, pp, float(lock["threshold"]))
                row.update(point)
                gg = groups[mask] if groups is not None else None
                draws = ADD.bootstrap_indices(yy, gg, BOOTSTRAPS)
                interval = ADD.add_bootstrap_intervals(point, yy, pp, float(lock["threshold"]), pp, draws)
                for metric in ("auroc", "auprc", "brier"):
                    row[metric + "_low"] = interval[metric + "_low"]
                    row[metric + "_high"] = interval[metric + "_high"]
                row["bootstrap_replicates"] = len(draws)
            output.append(row)

    metrics = pd.DataFrame(output)
    overall = metrics[(metrics["analysis"] == "overall")].set_index("model")
    reproduction: dict[str, Any] = {}
    if database in EXPECTED:
        expected = EXPECTED[database]
        reproduction = {
            "n": int(len(frame)) == expected["n"],
            "events": int(y.sum()) == expected["events"],
            "full_auroc": abs(float(overall.loc["Full ensemble", "auroc"]) - expected["full"]) <= 1e-12,
            "mini_auroc": abs(float(overall.loc["Mini-model", "auroc"]) - expected["mini"]) <= 1e-12,
        }
        if not all(reproduction.values()):
            raise RuntimeError(f"{database} frozen reproduction failed: {reproduction}")
    summary = {
        "database": database,
        "evaluation_role": evaluation_role,
        "n": int(len(frame)),
        "events": int(y.sum()),
        "event_rate": float(y.mean()),
        "metric_rows": int(len(metrics)),
        "reportable_rows": int(metrics["reportable"].sum()),
        "reproduction": reproduction,
    }
    return metrics, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", choices=sorted(SQL), required=True)
    parser.add_argument("--output-dir", type=Path, default=STUDY / "sensitivities")
    args = parser.parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    locks = load_locks()
    frame = stream_sql(args.database)
    metrics, summary = evaluate(args.database, frame, locks)
    metrics_path = args.output_dir / f"sensitivity_metrics_{args.database}.csv"
    metrics.to_csv(metrics_path, index=False)
    manifest = {
        "status": "PASS",
        **summary,
        "elapsed_seconds": time.time() - started,
        "fibrinogen_threshold": 200,
        "sensitivity_threshold_definition": "nested at the primary index time",
        "bootstrap_replicates": BOOTSTRAPS,
        "reportability_gate": {"minimum_n": MIN_N, "minimum_events": MIN_EVENTS, "minimum_survivors": MIN_SURVIVORS},
        "external_data_used_for_selection": False,
        "recalibration_performed": False,
        "threshold_changed": False,
        "patient_level_artifact_written": False,
        "row_level_prediction_artifact_written": False,
        "site_identifier_written": False,
        "sql_sha256": sha256(SQL[args.database]),
        "sensitivity_metadata_sql_sha256": (
            sha256(SENSITIVITY_METADATA_SQL[args.database])
            if args.database in SENSITIVITY_METADATA_SQL else None
        ),
        "treatment_metadata_sql_sha256": (
            sha256(TREATMENT_METADATA_SQL[args.database])
            if args.database in TREATMENT_METADATA_SQL else None
        ),
        "diagnosis_metadata_sql_sha256": (
            sha256(DIAGNOSIS_METADATA_SQL[args.database])
            if args.database in DIAGNOSIS_METADATA_SQL else None
        ),
        "lock_sha256": {
            "full": sha256(LOCKED / "full" / "locked_model.pkl"),
            "mini": sha256(LOCKED / "compact" / "locked_model.pkl"),
        },
        "model_reference_sha256": REFERENCE_SHA,
        "metrics_sha256": sha256(metrics_path),
    }
    manifest_path = args.output_dir / f"sensitivity_manifest_{args.database}.json"
    manifest_path.write_text(json.dumps(safe(manifest), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "PASS", **summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
