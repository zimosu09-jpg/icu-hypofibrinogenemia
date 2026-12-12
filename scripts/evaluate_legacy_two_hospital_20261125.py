"""Apply the frozen compact ensemble locally, releasing aggregates only."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from audit_hospital_intake_20261125 import HEADER, SITES, OUT as INTAKE, numeric, present, registered_sites
from compact_contract import (
    BOUNDS as INPUT_BOUNDS, COMPONENTS, FEATURES, MODEL_SHA as HASH, ROOT,
    THRESHOLD, load_frozen, mean_probability,
)

OUT = ROOT / "outputs/two_hospitals"
SEED = 42
DRAWS = 2000
BOUNDS = tuple(INPUT_BOUNDS.values())


def freeze():
    return load_frozen(), {"locked_components": COMPONENTS}


def hosp_extract(site, cell_rows, parse, present, lock, assume_albumin_g_l=False, *, aggregate_summary=None):
    cfg = SITES[site["user_hospital_label"]]
    headers, *rows = cell_rows
    assert all(token.casefold() in str(headers[col - 1]).casefold()
               for token, col in zip(HEADER, cfg["columns"]))
    assert cfg["id_header"] in str(headers[cfg["id"] - 1])
    assert "结局" in str(headers[cfg["outcome"] - 1])
    staged, flow = [], Counter()
    for row in rows:
        raw_inputs = [row[j - 1] for j in cfg["columns"]]
        offset_raw = row[cfg["time"] - 1]
        if not any(present(x) for x in [offset_raw, *raw_inputs]):
            continue
        flow["candidate_rows"] += 1
        study_key = row[cfg["id"] - 1]
        key = hashlib.sha256(str(study_key).strip().encode("utf-8")).digest() if present(study_key) else b""
        values = [parse(x) for x in raw_inputs]
        values = [None if v is None else v * cfg["scales"].get(k, 1)
                  for k, v in zip(FEATURES, values)]
        offset = parse(offset_raw, allow_hour_suffix=True)
        age = parse(row[cfg["age"] - 1])
        staged.append((key, age, offset, values, row[cfg["outcome"] - 1]))
    if assume_albumin_g_l:
        assert site["user_hospital_label"] == "南华大学附属第一医院"
        albumin = [values[4] for _, _, _, values, _ in staged]
        assert albumin and all(v is not None and 5 <= v <= 80 and not 0.5 <= v <= 8 for v in albumin)
        for _, _, _, values, _ in staged:
            values[4] /= 10
    count_keys = Counter(row[0] for row in staged)
    valid_x, valid_y = [], []
    for key, age, offset, values, raw_outcome in staged:
        if not key or count_keys[key] != 1:
            flow["nonunique_or_missing_study_key"] += 1
        elif (age is None or age < 18 or offset is None or not 0 <= offset <= 24
              or values[1] is None or not 20 < values[1] < 200):
            flow["eligibility_or_index"] += 1
        elif (any(v is None or not lo <= v <= hi for v, (lo, hi) in zip(values, BOUNDS))
              or values[2] not in (0, 1)):
            flow["incomplete_or_invalid_model_inputs"] += 1
        else:
            outcome = parse(raw_outcome)
            if outcome not in (0, 1):
                flow["outcome_missing_or_unrecognized"] += 1
                continue
            valid_x.append(values)
            valid_y.append(int(outcome))
    n = len(valid_y)
    events = sum(valid_y)
    candidate = flow.pop("candidate_rows")
    assert n + sum(flow.values()) == candidate
    # Release no exact small exclusion reason or its subtraction from the flow.
    result = {"site": site["user_hospital_label"], "albumin_assumed_g_l": assume_albumin_g_l,
              "candidate_rows": candidate if candidate >= 50 else None,
              "evaluated_rows": n if n >= 50 and (candidate == n or candidate - n >= 10) else None,
              "large_exclusion_groups": sorted(k for k, v in flow.items() if v >= 10),
              "sufficient_record_count_for_reporting": n >= 50,
              "sufficient_event_support_for_reporting": (min(events, n - events) >= 10) if n >= 50 else None}
    if n < 50 or min(events, n - events) < 10:
        result.update(status="not_reportable", metrics=None)
        return result
    frame = pd.DataFrame(valid_x, columns=FEATURES)
    p = mean_probability(lock, frame)
    if len(p) != n or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise RuntimeError("Unexpected prediction output")
    y = np.asarray(valid_y)
    if aggregate_summary is not None:
        return aggregate_summary(result, y, p)
    point = metrics(y, p)
    rng = np.random.RandomState(SEED)
    sampled = []
    for _ in range(DRAWS):
        ix = rng.randint(0, n, n)
        if 0 < y[ix].sum() < n:
            sampled.append(metrics(y[ix], p[ix]))
    intervals = {k: [float(x) for x in np.quantile([b[k] for b in sampled], [0.025, 0.975])]
                 for k in point}
    result.update(status="aggregate_evaluation_complete", events=events, metrics=point, percentile_95ci=intervals,
                  bootstrap_draws_used=len(sampled))
    return result


def metrics(y, p):
    """Discrimination, overall accuracy and calibration of the fixed probabilities."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(p)
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    slope = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000).fit(lp[:, None], y).coef_[0, 0]
    intercept = brentq(lambda a: np.sum(expit(lp + a)) - n1, -30, 30)
    return {
        "auroc": float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(np.mean(np.square(y - p))),
        "calibration_in_the_large": float(intercept),
        "calibration_slope": float(slope),
        "observed_expected_ratio": float(n1 / p.sum()),
    }


def main():
    # Workbooks stay local. Save only aggregate summaries.
    from openpyxl import load_workbook
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled.")

    lock, meta = freeze()
    registered = registered_sites()
    baseline = json.loads((INTAKE / "hospital_intake_qc.json").read_text(encoding="utf-8"))
    if [r["site"] for r in baseline["sites"]] != list(SITES):
        raise RuntimeError("Run the intake checks on both registered workbooks first.")
    reports = []
    for site, prior in zip(registered, baseline["sites"]):
        assert site["user_hospital_label"] == prior["site"]
        path = Path(site["local_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != prior["file_sha256"]:
            raise RuntimeError("Workbook revision differs from the inspected copy")
        cfg = SITES[site["user_hospital_label"]]
        book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            rows = book.worksheets[cfg["sheet"]].iter_rows(max_col=cfg["outcome"], values_only=True)
            cols = {cfg["id"], cfg["time"], cfg["age"], cfg["outcome"], *cfg["columns"]}
            # Discard all unrelated columns. A local encounter key is hashed in
            # memory for duplicates at the site without research IDs.
            masked = [tuple(x if i in cols else None for i, x in enumerate(row, start=1)) for row in rows]
            reports.append(hosp_extract(site, masked, numeric, present, lock))
            if site["user_hospital_label"] == "南华大学附属第一医院":
                sensitivity = hosp_extract(site, masked, numeric, present, lock, assume_albumin_g_l=True)
        finally:
            book.close()
    result = {
        "analysis": "retrospective compact model, site-specific complete-case evaluation",
        "version": "compact-" + HASH[:12], "source_model_sha256": HASH,
        "features": list(FEATURES), "components": meta["locked_components"], "threshold": THRESHOLD,
        "scope": "workbook-defined values and outcomes; collection windows or outcome chronology cannot be independently re-abstracted from source systems",
        "development_refit": False, "local_recalibration": False, "patient_rows_persisted": False,
        "bootstrap_seed": SEED, "bootstrap_replicates": DRAWS,
        "sites": reports, "unit_assumption_sensitivity": sensitivity,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (OUT / "hospital_aggregate_results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
