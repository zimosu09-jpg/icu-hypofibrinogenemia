"""Refresh aggregate subgroup curves from already locked models.

This utility adds descriptive leukopenia subgroups without
re-running model development or allowing an external outcome to influence model
selection.  Source databases are queried read-only through the approved model
module; no identifiers, row-level predictions, or patient-level artifacts are
written.  The destination must be separate from the frozen Gate 4A directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from model_identity import DEVELOPMENT, STUDY, load_study_bundle

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = PROJECT_ROOT / "scripts" / "run_hypofibrinogenemia_acidemia_template.py"
DEFAULT_LOCK_ROOT = DEVELOPMENT
DEFAULT_OUTPUT = STUDY / "subgroups"


def load_model_module():
    spec = importlib.util.spec_from_file_location("hypofibrinogenemia_model", MODEL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {MODEL_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from transport_extension import configure
    configure(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-root", type=Path, default=DEFAULT_LOCK_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output_dir.resolve() == args.lock_root.resolve():
        raise RuntimeError("Refusing to overwrite the frozen Gate 4A result directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    locks = {
        size: load_study_bundle(args.lock_root / size / "locked_model.pkl", size)
        for size in ("full", "compact")
    }
    module = load_model_module()
    mimiciv = module.run_psql("mimiciv")
    _, _, test_positions = module.split_positions(
        mimiciv["outcome"].astype(int).to_numpy()
    )
    eicu = module.run_psql("eicu")
    cohorts = [
        ("MIMIC-IV internal test", mimiciv.iloc[test_positions].reset_index(drop=True)),
        ("eICU independent external", eicu.reset_index(drop=True)),
    ]

    manifest = {
        "analysis_status": "post-lock exploratory subgroup refresh",
        "model_selection_repeated": False,
        "model_refitting_repeated": False,
        "calibration_repeated": False,
        "threshold_selection_repeated": False,
        "external_outcomes_used_for_selection": False,
        "subgroup_change": (
            "Added leukopenia (WBC <4.0 x10^9/L) and no-leukopenia "
            "(WBC >=4.0 x10^9/L) descriptive strata after model development."
        ),
        "row_level_artifacts_written": False,
    }

    for model_size in ("full", "compact"):
        lock = locks[model_size]
        model_output = args.output_dir / model_size
        model_output.mkdir(parents=True, exist_ok=True)

        metric_rows = []
        curve_rows = []
        calibration_rows = []
        dca_rows = []
        for cohort_name, frame in cohorts:
            _, selected = module.evaluation_predictions(lock, frame)
            metrics, curves, calibration, dca = module.subgroup_rows(
                cohort_name, model_size, frame, selected
            )
            metric_rows.extend(metrics)
            curve_rows.extend(curves)
            calibration_rows.extend(calibration)
            dca_rows.extend(dca)

        pd.DataFrame(metric_rows).to_csv(model_output / "subgroup_metrics.csv", index=False)
        pd.DataFrame(curve_rows).to_csv(
            model_output / "subgroup_roc_pr_source_data.csv", index=False
        )
        pd.DataFrame(calibration_rows).to_csv(
            model_output / "subgroup_calibration_source_data.csv", index=False
        )
        pd.DataFrame(dca_rows).to_csv(
            model_output / "subgroup_dca_source_data.csv", index=False
        )
        manifest[model_size] = {
            "locked_model": lock["locked_model"],
            "locked_components": lock["locked_components"],
            "locked_threshold": float(lock["threshold"]),
            "subgroup_rows": len(metric_rows),
            "curve_rows": len(curve_rows),
        }

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
