"""Shared specification of the 13-input calculator and hospital evaluation."""
import hashlib
import io
import json
from pathlib import Path

from model_identity import validate_model_spec

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs/frozen/compact/locked_model.pkl"
MODEL_SHA = "37cc11d6f73422853fa796b77da7318a22b4e4e77874427c661a5381bc723b73"
RANGE_SHA = "d422d19274c0c80e10aaa33c6f5d2250eefc064696e492fec8529c4f464bcbc7"
MODEL_VERSION = f"compact-{MODEL_SHA[:12]}"
THRESHOLD = 0.2846990685560657
BOUNDS = {
    "bicarbonate": (2, 60),
    "index_fibrinogen": (20, 200),
    "invasive_ventilation": (0, 1),
    "chloride": (50, 150),
    "albumin": (0.5, 8),
    "sodium": (90, 200),
    "ptt": (5, 200),
    "spo2": (40, 100),
    "bilirubin": (0.1, 80),
    "bun": (1, 300),
    "lactate": (0.1, 30),
    "creatinine": (0.1, 30),
    "heart_rate": (20, 250),
}
COMPONENTS = [
    "GBM(learning_rate=0.03,max_depth=3,n_estimators=200,subsample=0.8)",
    "Random Forest(max_depth=10,max_features=log2,min_samples_leaf=10,n_estimators=300)",
    "Ridge(C=10.0)",
]
FEATURE_POLICY = (
    "All 13 measurements are required by this complete-case research form. "
    "Laboratory inputs other than index fibrinogen use the latest valid measurement in "
    "the 24 hours ending at the index time, bounded by hospital admission. "
    "Heart rate and SpO2 use the median of valid ICU observations in up to 6 hours ending at index. "
    "Invasive ventilation uses qualifying support at the index time."
)


FEATURES = tuple(BOUNDS)
# Parameters published by the calculator's metadata endpoint. The original range
# file digest is retained above as provenance. No private range file is needed.
# Columns are name, label, unit, q01, median, q99, lower bound and upper bound.
PUBLIC_RANGES = [('bicarbonate', 'Bicarbonate', 'mmol/L', 6.0, 22.0, 32.0, 2, 60),
 ('index_fibrinogen', 'Index fibrinogen', 'mg/dL', 50.0, 161.0, 199.0, 20, 200),
 ('invasive_ventilation', 'Invasive ventilation', '0/1', 0.0, 0.0, 1.0, 0, 1),
 ('chloride', 'Chloride', 'mmol/L', 85.0, 104.0, 119.0, 50, 150),
 ('albumin', 'Albumin', 'g/dL', 1.2, 3.3, 4.8, 0.5, 8),
 ('sodium', 'Sodium', 'mmol/L', 123.06, 139.0, 150.0, 90, 200),
 ('ptt', 'Activated partial thromboplastin time', 'seconds', 22.0, 33.1, 150.0, 5, 200),
 ('spo2', 'Oxygen saturation', '%', 78.32, 98.5, 100.0, 40, 100),
 ('bilirubin', 'Total bilirubin', 'mg/dL', 0.2, 1.3, 39.460000000000015, 0.1, 80),
 ('bun', 'Blood urea nitrogen', 'mg/dL', 6.0, 19.0, 116.14000000000031, 1, 300),
 ('lactate', 'Lactate', 'mmol/L', 0.7, 2.3, 15.446999999999935, 0.1, 30),
 ('creatinine', 'Creatinine', 'mg/dL', 0.4, 1.0, 6.727999999999974, 0.1, 30),
 ('heart_rate', 'Heart rate', 'beats/min', 49.64, 90.0, 144.0, 20, 250)]
PUBLIC_RANGE_SHA = "afd265f2e8f54d0328a66994bf3e628236045d79ff688e9fd21c334ebb214052"


def check_ranges():
    packed = json.dumps(PUBLIC_RANGES, ensure_ascii=True, separators=(",", ":")).encode()
    if hashlib.sha256(packed).hexdigest() != PUBLIC_RANGE_SHA:
        raise RuntimeError("The published reference parameters changed.")
    if [(r[0], r[-2:]) for r in PUBLIC_RANGES] != list(BOUNDS.items()):
        raise RuntimeError("Inconsistent input order or bounds.")


def load_frozen():
    """Only deserialize the original, locally authorized compact artifact."""
    import joblib

    check_ranges()
    if not MODEL.is_file():
        raise FileNotFoundError("The original restricted model is required. See CLINICAL.md.")
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA:
        raise RuntimeError("Model SHA-256 mismatch. No model was loaded.")
    lock = joblib.load(io.BytesIO(data))
    validate_model_spec("compact", lock)
    if (tuple(lock["features"]) != FEATURES or lock["threshold"] != THRESHOLD
            or list(lock["locked_components"]) != COMPONENTS
            or not all(k in lock["winner_models"] for k in COMPONENTS)):
        raise RuntimeError("The compact model violates the published specification.")
    return lock


def mean_probability(lock, frame):
    import numpy as np

    ordered = frame.loc[:, list(FEATURES)]
    return np.mean([lock["winner_models"][k].predict_proba(ordered)[:, 1]
                    for k in COMPONENTS], axis=0)
