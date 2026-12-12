#!/usr/bin/env python3
"""Resume eICU additional analyses from the aggregate-only MIMIC-IV checkpoint."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_hypofibrinogenemia_additional_analyses as core  # noqa: E402


def main() -> int:
    started = time.time()
    output = core.OUTPUT
    checkpoint_path = output / "checkpoint_mimiciv_state.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "PASS":
        raise RuntimeError("MIMIC-IV aggregate checkpoint is not PASS")
    if checkpoint.get("contains_patient_level_rows") is not False:
        raise RuntimeError("Checkpoint privacy assertion failed")
    if checkpoint.get("contains_row_predictions") is not False:
        raise RuntimeError("Checkpoint prediction-artifact assertion failed")

    expected_hashes = {
        "mimiciv_integrated_model_sofa_sql": core.sha256(core.SQL["mimiciv_model"]),
        "full_lock": core.sha256(core.LOCK["full_ensemble"]),
        "mini_lock": core.sha256(core.LOCK["mini_model"]),
    }
    if checkpoint.get("hashes") != expected_hashes:
        raise RuntimeError("MIMIC-IV checkpoint inputs no longer match the locked files")

    metric_rows = pd.read_csv(
        output / "checkpoint_mimiciv_metrics.csv"
    ).to_dict("records")
    difference_rows = pd.read_csv(
        output / "checkpoint_mimiciv_paired_comparisons.csv"
    ).to_dict("records")
    curve_source = pd.read_csv(
        output / "checkpoint_mimiciv_curve_source_data.csv"
    ).to_dict("records")
    thresholds = {key: float(value) for key, value in checkpoint["thresholds"].items()}

    with core.LOCK["full_ensemble"].open("rb") as handle:
        full_lock = pickle.load(handle)
    with core.LOCK["mini_model"].open("rb") as handle:
        mini_lock = pickle.load(handle)
    locks = {"full_ensemble": full_lock, "mini_model": mini_lock}
    if list(full_lock["features"]) != core.FULL_FEATURES:
        raise RuntimeError("Full-model feature contract changed")
    if list(mini_lock["features"]) != core.MINI_FEATURES:
        raise RuntimeError("Mini-model feature contract changed")
    logistic_name = "Logistic Regression(C=10.0)"
    logistic_model = full_lock["winner_models"][logistic_name]

    eicu_historical = core.stream_sql(
        "eicu", core.SQL["eicu_model"], {"cohort_mode": "historical"}
    )
    eicu_aligned = core.stream_sql(
        "eicu", core.SQL["eicu_model"], {"cohort_mode": "aligned"}
    )
    required_external = {"site_cluster", "cohort_rule", *core.FULL_FEATURES}
    for label, frame in (("historical", eicu_historical), ("aligned", eicu_aligned)):
        missing = required_external.difference(frame.columns)
        if missing:
            raise RuntimeError(label + " eICU extraction lacks " + repr(sorted(missing)))

    treatment_all = core.stream_sql("eicu", core.SQL["eicu_treatment"])
    treatment_columns = {
        "cohort_rule", "site_cluster", "outcome", "preindex_plasma",
        "preindex_cryoprecipitate", "preindex_known_hemostatic_treatment",
    }
    missing = treatment_columns.difference(treatment_all.columns)
    if missing:
        raise RuntimeError("eICU treatment extraction lacks " + repr(sorted(missing)))
    for rule, frame in (("historical", eicu_historical), ("aligned", eicu_aligned)):
        treatment = treatment_all.loc[
            treatment_all["cohort_rule"] == rule
        ].reset_index(drop=True)
        frame.reset_index(drop=True, inplace=True)
        if len(treatment) != len(frame):
            raise RuntimeError(rule + " treatment/model row counts differ")
        if not np.array_equal(
            treatment["outcome"].astype(int).to_numpy(),
            frame["outcome"].astype(int).to_numpy(),
        ):
            raise RuntimeError(rule + " treatment/model outcome order differs")
        if not np.array_equal(
            treatment["site_cluster"].astype(int).to_numpy(),
            frame["site_cluster"].astype(int).to_numpy(),
        ):
            raise RuntimeError(rule + " treatment/model site order differs")
        for column in (
            "preindex_plasma", "preindex_cryoprecipitate",
            "preindex_known_hemostatic_treatment",
        ):
            frame[column] = treatment[column].astype(int).to_numpy()

    reproduction = {
        "n": int(len(eicu_historical)) == core.EXPECTED_EICU["n"],
        "events": int(eicu_historical["outcome"].sum()) == core.EXPECTED_EICU["events"],
    }
    historical_full = core.selected_probability(full_lock, eicu_historical)
    historical_mini = core.selected_probability(mini_lock, eicu_historical)
    reproduction["full_auroc"] = abs(
        roc_auc_score(eicu_historical["outcome"], historical_full)
        - core.EXPECTED_EICU["full_auroc"]
    ) <= 1e-12
    reproduction["mini_auroc"] = abs(
        roc_auc_score(eicu_historical["outcome"], historical_mini)
        - core.EXPECTED_EICU["mini_auroc"]
    ) <= 1e-12
    if not all(reproduction.values()):
        raise RuntimeError("Historical eICU reproduction failed: " + repr(reproduction))

    treatment_rows: list[dict] = []
    site_rows: list[dict] = []
    for cohort_label, frame in (
        ("eICU historical implemented rule", eicu_historical),
        ("eICU protocol-aligned first unit per hospital admission", eicu_aligned),
    ):
        metrics, differences, treatment, site_and_curves = core.evaluate_eicu(
            cohort_label, frame, locks, logistic_model, thresholds
        )
        metric_rows.extend(metrics)
        difference_rows.extend(differences)
        treatment_rows.extend(treatment)
        for row in site_and_curves:
            if "curve" in row:
                curve_source.append(row)
            else:
                site_rows.append(row)

    protocol_rows = [
        row for row in metric_rows if str(row["cohort"]).startswith("eICU ")
    ]
    pd.DataFrame(metric_rows).to_csv(output / "additional_analysis_metrics.csv", index=False)
    pd.DataFrame(difference_rows).to_csv(output / "paired_model_comparisons.csv", index=False)
    pd.DataFrame(treatment_rows).to_csv(output / "treatment_timing_sensitivity.csv", index=False)
    pd.DataFrame(site_rows).to_csv(output / "eicu_cluster_summary.csv", index=False)
    pd.DataFrame(protocol_rows).to_csv(output / "eicu_protocol_deviation_metrics.csv", index=False)
    pd.DataFrame(curve_source).to_csv(output / "additional_curve_source_data.csv", index=False)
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
    }]).to_csv(output / "treatment_mapping_status.csv", index=False)

    manifest = {
        "status": "PASS",
        "analysis": "hypofibrinogenemia bounded additional analyses (eICU resumed from aggregate MIMIC-IV checkpoint)",
        "seed": core.SEED,
        "bootstrap_replicates": core.BOOTSTRAPS,
        "eicu_bootstrap_unit": "hospital",
        "patient_level_artifact_written": False,
        "row_level_prediction_artifact_written": False,
        "site_identifier_artifact_written": False,
        "external_data_used_for_fitting_selection_calibration_or_threshold": False,
        "mimiciv_locked_model_reproduction": checkpoint["mimiciv_locked_model_reproduction"],
        "eicu_historical_reproduction": reproduction,
        "thresholds": thresholds,
        "sofa_mapping": checkpoint["sofa_mapping"],
        "penalized_logistic": {
            "name": logistic_name,
            "penalty": "L2",
            "C": 10.0,
            "selection": "prespecified family winner selected only in the MIMIC-IV fitting partition",
            "calibration": "existing frozen MIMIC-IV calibration-partition sigmoid mapping",
        },
        "hashes": {
            "resume_script": core.sha256(Path(__file__)),
            "analysis_library_script": core.sha256(ROOT / "scripts" / "run_hypofibrinogenemia_additional_analyses.py"),
            "mimiciv_integrated_model_sofa_sql": core.sha256(core.SQL["mimiciv_model"]),
            "eicu_model_sql": core.sha256(core.SQL["eicu_model"]),
            "eicu_treatment_sql": core.sha256(core.SQL["eicu_treatment"]),
            "full_lock": core.sha256(core.LOCK["full_ensemble"]),
            "mini_lock": core.sha256(core.LOCK["mini_model"]),
        },
        "elapsed_seconds_resume": time.time() - started,
    }
    (output / "additional_analysis_manifest.json").write_text(
        json.dumps(core.safe(manifest), indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS", "output": str(output),
        "elapsed_seconds": manifest["elapsed_seconds_resume"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
