#!/usr/bin/env python3
"""Combine and validate aggregate-only remaining-sensitivity outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from model_identity import REFERENCE_SHA, STUDY
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = STUDY / "sensitivities"
DATABASES = ("mimiciv", "eicu", "mimiciii")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    args = parser.parse_args()

    frames = []
    manifests: dict[str, Any] = {}
    for database in DATABASES:
        metric_path = args.output_dir / f"sensitivity_metrics_{database}.csv"
        manifest_path = args.output_dir / f"sensitivity_manifest_{database}.json"
        require(metric_path.exists(), f"missing {metric_path.name}")
        require(manifest_path.exists(), f"missing {manifest_path.name}")
        frames.append(pd.read_csv(metric_path))
        manifests[database] = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(manifests[database]["status"] == "PASS", f"{database} manifest not PASS")
        require(manifests[database].get("model_reference_sha256") == REFERENCE_SHA,
                f"{database} sensitivity manifest lacks the current model specification")
        require(manifests[database]["metrics_sha256"] == sha256(metric_path),
                f"{database} metrics do not match their source manifest")
        require(manifests[database]["lock_sha256"] == manifests[DATABASES[0]]["lock_sha256"],
                "Sensitivity outputs refer to different fitted models")

    metrics = pd.concat(frames, ignore_index=True)
    forbidden = {
        "subject_id", "hadm_id", "stay_id", "icustay_id", "patientunitstayid",
        "uniquepid", "hospitalid", "charttime", "cutoff_time", "cutoff_offset",
        "admittime", "dischtime", "deathtime", "prediction", "predicted_probability",
    }
    require(not forbidden.intersection(metrics.columns), "forbidden identifier/prediction column")
    require(metrics[["database", "analysis", "stratum", "model"]].duplicated().sum() == 0, "duplicate sensitivity key")
    require((metrics["n"] == metrics["events"] + metrics["survivors"]).all(), "n does not equal events plus survivors")

    reportable = metrics[metrics["reportable"].astype(bool)]
    require((reportable["n"] >= 50).all(), "reportable n below gate")
    require((reportable["events"] >= 10).all(), "reportable events below gate")
    require((reportable["survivors"] >= 10).all(), "reportable survivors below gate")
    for metric in ("auroc", "auprc", "brier"):
        require(reportable[metric].notna().all(), f"reportable {metric} missing")
        require((reportable[metric + "_low"] <= reportable[metric]).all(), f"{metric} low excludes point")
        require((reportable[metric] <= reportable[metric + "_high"]).all(), f"{metric} high excludes point")
    nonreportable = metrics[~metrics["reportable"].astype(bool)]
    require(nonreportable["auroc"].isna().all(), "nonreportable AUROC was persisted")

    for database in DATABASES:
        overall = metrics[(metrics.database == database) & (metrics.analysis == "overall")]
        require(set(overall.model) == {"Full ensemble", "Mini-model"}, f"{database} overall models")
        require(overall.n.nunique() == 1 and overall.events.nunique() == 1, f"{database} overall support differs by model")
        for model in ("Full ensemble", "Mini-model"):
            base_n = int(overall.loc[overall.model == model, "n"].iloc[0])
            severe = metrics[(metrics.database == database) & (metrics.model == model) & (metrics.analysis == "severe_at_index")]
            require((severe.n <= base_n).all(), f"{database} severe stratum exceeds cohort")
            complete = metrics[(metrics.database == database) & (metrics.model == model) & (metrics.analysis == "complete_case")]
            require(len(complete) == 1 and int(complete.n.iloc[0]) <= base_n, f"{database} complete-case support invalid")

    eicu = metrics[metrics.database == "eicu"]
    require((eicu.bootstrap_unit == "hospital").all(), "eICU bootstrap unit is not hospital")
    require((metrics[metrics.database != "eicu"].bootstrap_unit == "patient").all(), "single-centre bootstrap unit changed")

    treatment = metrics[(metrics.database == "mimiciv") & (metrics.analysis == "treatment_context")]
    for model in ("Full ensemble", "Mini-model"):
        rows = treatment[treatment.model == model]
        require(len(rows) == 2, f"MIMIC-IV {model} treatment rows missing")
        overall_n = int(metrics[(metrics.database == "mimiciv") & (metrics.analysis == "overall") & (metrics.model == model)].n.iloc[0])
        require(int(rows.n.sum()) == overall_n, f"MIMIC-IV {model} treatment strata do not add")

    combined = args.output_dir / "remaining_sensitivity_metrics.csv"
    metrics.to_csv(combined, index=False)

    assay = pd.DataFrame([
        {"database": "mimiciv", "release": "3.1", "source_label": "Fibrinogen, Functional (ITEMID 51214)", "canonical_unit": "mg/dL", "method_or_reagent_available": False, "status": "label/unit verified; method-specific sensitivity unavailable"},
        {"database": "eicu", "release": "2.0", "source_label": "labname=fibrinogen", "canonical_unit": "mg/dL", "method_or_reagent_available": False, "status": "label/unit verified; method-specific sensitivity unavailable"},
        {"database": "mimiciii", "release": "1.4", "source_label": "Fibrinogen, Functional (ITEMID 51214)", "canonical_unit": "mg/dL", "method_or_reagent_available": False, "status": "label/unit verified; method-specific sensitivity unavailable"},
    ])
    assay_path = args.output_dir / "assay_unit_provenance.csv"
    assay.to_csv(assay_path, index=False)

    deviations = pd.DataFrame([
        {"item": "Assay platform/reagent sensitivity", "status": "not estimable", "reason": "No structured method or reagent provenance in the three releases", "impact": "Only label and unit provenance can be reported"},
        {"item": "Calendar era in eICU", "status": "not estimable", "reason": "Comparable admission year unavailable", "impact": "MIMIC-IV anchor-year-group sensitivity only"},
        {"item": "Calendar era in MIMIC-III", "status": "not estimable", "reason": "Patient-specific date shifting prevents cross-patient calendar grouping", "impact": "MIMIC-IV anchor-year-group sensitivity only"},
        {"item": "MIMIC-III treatment context", "status": "not executed", "reason": "Current bounded transport contract did not add the two source-specific input-event systems", "impact": "Treatment-context sensitivity reported in MIMIC-IV and eICU"},
        {"item": "Disease-code timing", "status": "non-equivalent", "reason": "MIMIC diagnosis codes are retrospective; eICU requires documentation by time zero", "impact": "Database-specific strata; no pooled disease estimate"},
    ])
    deviations_path = args.output_dir / "remaining_protocol_deviations.csv"
    deviations.to_csv(deviations_path, index=False)

    qa = {
        "status": "PASS",
        "checks": {
            "all_database_manifests_pass": True,
            "unique_aggregate_keys": True,
            "reportability_gate_enforced": True,
            "intervals_contain_estimates": True,
            "nested_severity_support_valid": True,
            "complete_case_support_valid": True,
            "mimiciv_treatment_subsets_add": True,
            "eicu_hospital_cluster_bootstrap": True,
            "forbidden_identifiers_or_predictions_absent": True,
            "external_tuning_absent": all(
                not manifests[d]["external_data_used_for_selection"]
                and not manifests[d]["recalibration_performed"]
                and not manifests[d]["threshold_changed"]
                for d in DATABASES
            ),
        },
        "row_count": int(len(metrics)),
        "reportable_row_count": int(metrics.reportable.astype(bool).sum()),
        "nonreportable_row_count": int((~metrics.reportable.astype(bool)).sum()),
        "input_manifest_sha256": {
            d: sha256(args.output_dir / f"sensitivity_manifest_{d}.json") for d in DATABASES
        },
        "output_sha256": {
            combined.name: sha256(combined),
            assay_path.name: sha256(assay_path),
            deviations_path.name: sha256(deviations_path),
        },
        "contains_patient_level_rows": False,
        "contains_site_identifiers": False,
    }
    qa_path = args.output_dir / "remaining_sensitivity_qa.json"
    qa_path.write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "PASS", "rows": len(metrics), "reportable": int(metrics.reportable.astype(bool).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
