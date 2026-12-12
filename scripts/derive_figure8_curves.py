"""Grouped ROC, precision-recall and calibration coordinates for Figure 3."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np
from openpyxl import load_workbook
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / "outputs" / "two_hospitals"
sys.path.insert(0, str(ROOT / "scripts"))
from audit_hospital_intake_20261125 import numeric, present
import evaluate_legacy_two_hospital_20261125 as frozen

AGGREGATES = frozen.OUT
INTAKE_QC = frozen.INTAKE / "hospital_intake_qc.json"
MIN_GROUP = 10
SITE_LABELS = {
    "xy": ("湘雅三医院", "Third Xiangya Hospital"),
    "nh": ("南华大学附属第一医院", "Nanhua (g/L assumption)"),
}


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def json_load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score_boundaries(ordered_scores, target_group_size):
    """Split at score changes, with at least ten records per released span."""
    n = len(ordered_scores)
    cuts = np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]) + 1
    ends = []
    start = 0
    for cut in cuts:
        if cut - start >= target_group_size and n - cut >= MIN_GROUP:
            ends.append(int(cut))
            start = cut
    return [*ends, n]


def discrimination_points(site, labels, probabilities):
    ix = np.argsort(-probabilities, kind="stable")
    y, p = labels[ix], probabilities[ix]
    ends = score_boundaries(p, max(MIN_GROUP, math.ceil(len(y) / 10)))
    tp = np.cumsum(y)[np.array(ends) - 1]
    fp = np.array(ends) - tp
    tpr = tp / int(y.sum())
    fpr = fp / (len(y) - int(y.sum()))
    precision = tp / np.array(ends)
    return [
        {"site": site, "curve": curve, "point_order": i, "x": float(x), "y": float(v)}
        for curve, xx, vv in (
            ("ROC", [0, *fpr], [0, *tpr]),
            ("PR", [0, *tpr], [1, *precision]),
        )
        for i, (x, v) in enumerate(zip(xx, vv))
    ]


def wilson(events, n):
    z = 1.959963984540054
    p = events / n
    denom = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, mid - half), min(1.0, mid + half)


def calibration_points(site, labels, probabilities):
    ix = np.argsort(probabilities, kind="stable")
    y, p = labels[ix], probabilities[ix]
    n = len(y)
    candidates = np.flatnonzero(p[:-1] != p[1:]) + 1
    candidates = candidates[(candidates >= 2 * MIN_GROUP) & (candidates <= n - 2 * MIN_GROUP)]
    groups = [slice(0, n)]
    if candidates.size:
        split = int(candidates[np.argmin(np.abs(candidates - n / 2))])
        candidate_groups = [slice(0, split), slice(split, n)]
        if all(min(int(y[g].sum()), y[g].size - int(y[g].sum())) >= MIN_GROUP for g in candidate_groups):
            groups = candidate_groups
    rows = []
    for i, g in enumerate(groups, 1):
        count = int(y[g].size)
        events = int(y[g].sum())
        assert min(events, count - events) >= MIN_GROUP
        lo, hi = wilson(events, count)
        rows.append({"site": site, "bin_order": i, "mean_predicted": float(p[g].mean()),
                     "observed": events / count, "lower": lo, "upper": hi, "n": count})
    return rows


def summarize(site, expected, flow, y, p):
    assert flow["candidate_rows"] == expected["candidate_rows"]
    assert len(y) == flow["evaluated_rows"] == expected["evaluated_rows"]
    assert int(y.sum()) == expected["events"]
    metrics = {
        "auroc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier": np.mean((y - p) ** 2),
        "observed_expected_ratio": y.sum() / p.sum(),
    }
    for name, value in metrics.items():
        if not math.isclose(value, expected["metrics"][name], rel_tol=0, abs_tol=1e-10):
            raise RuntimeError(f"{site}: frozen aggregate verification failed for {name}")
    return {
        "roc_pr": discrimination_points(site, y, p),
        "calibration": calibration_points(site, y, p),
        "verification": {name: float(value) for name, value in metrics.items()},
    }


def evaluate(site, record, intake, workbook, expected, lock):
    if not workbook.is_file():
        raise FileNotFoundError(f"{site}: registered workbook is unavailable")
    workbook_sha = sha(workbook)
    if workbook_sha != intake["file_sha256"]:
        raise RuntimeError(f"{site}: workbook differs from the frozen source")
    cfg = frozen.SITES[record["user_hospital_label"]]
    book = load_workbook(workbook, read_only=True, data_only=True, keep_links=False)
    try:
        retained = {cfg["id"], cfg["time"], cfg["age"], cfg["outcome"], *cfg["columns"]}
        rows = book.worksheets[cfg["sheet"]].iter_rows(max_col=cfg["outcome"], values_only=True)
        masked = [tuple(value if i in retained else None for i, value in enumerate(row, 1)) for row in rows]
        out = frozen.hosp_extract(
            record, masked, numeric, present, lock, assume_albumin_g_l=site == "nh",
            aggregate_summary=lambda flow, y, p: summarize(SITE_LABELS[site][1], expected, flow, y, p),
        )
    finally:
        book.close()
    if "roc_pr" not in out:
        raise RuntimeError(f"{site}: eligible validation sample differs from the frozen sample")
    out["source_sha256"] = workbook_sha
    return out


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled.")
    selected = ["xy", "nh"]
    registered = {s["user_hospital_label"]: s for s in frozen.registered_sites()}
    intake = {s["site"]: s for s in json_load(INTAKE_QC)["sites"]}
    baseline = json_load(AGGREGATES / "hospital_aggregate_results.json")
    expected = {"xy": baseline["sites"][0], "nh": baseline["unit_assumption_sensitivity"]}
    lock, _ = frozen.freeze()
    results = {}
    for key in selected:
        label, _ = SITE_LABELS[key]
        record = registered[label]
        source = Path(record["local_path"])
        results[key] = evaluate(key, record, intake[label], source, expected[key], lock)

    output = QA / "figure3"
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "Figure_3_discrimination_points.csv",
               [point for out in results.values() for point in out["roc_pr"]])
    write_rows(output / "Figure_3_calibration_points.csv",
               [point for out in results.values() for point in out["calibration"]])
    receipt = {
        "model_sha256": frozen.HASH,
        "frozen_result_sha256": sha(AGGREGATES / "hospital_aggregate_results.json"),
        "evaluator_sha256": sha(Path(frozen.__file__)),
        "python": sys.version.split()[0],
        "packages": {n: version(n) for n in ("numpy", "openpyxl", "pandas", "scipy", "scikit-learn")},
        "site_roles": "untouched complete cases; Nanhua sensitivity assumes source albumin in g/L",
        "curve_rule": "Empirical ROC/PR at grouped score-rank endpoints; at least 10 records per span; exact probability thresholds omitted",
        "calibration_rule": "Two groups at a median score cut if both contain at least 10 events and 10 non-events; otherwise a site-level point; Wilson 95% intervals",
        "sites": {site: {"input_sha256": out["source_sha256"], "verified_metrics": out["verification"],
                         "discrimination_points": len(out["roc_pr"]), "calibration_points": len(out["calibration"])}
                  for site, out in results.items()},
    }
    (output / "figure3_curve_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("Verified fixed-model aggregates for", ", ".join(SITE_LABELS[site][1] for site in selected))
    print("Local grouped coordinates:", output.name)


if __name__ == "__main__":
    run()
