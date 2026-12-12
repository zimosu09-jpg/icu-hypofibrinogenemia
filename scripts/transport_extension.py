"""Post-lock subgroup definitions and MIMIC-III query binding."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from run_hypofibrinogenemia_acidemia_template import aggregate_curve_rows


def configure(module):
    module.SQL["mimiciii"] = module.ROOT / "sql" / "mimiciii_hypofibrinogenemia_model_rows.sql"
    module.subgroup_rows = subgroup_rows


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
        # Post-lock exploratory leukopenia strata are descriptive
        # only: the threshold does not enter feature selection, model fitting,
        # calibration, threshold choice, or any external-cohort decision.
        "Leukopenia: WBC <4.0 x10^9/L": frame["wbc"] < 4.0,
        "No leukopenia: WBC >=4.0 x10^9/L": frame["wbc"] >= 4.0,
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
