"""Read the study specification and reject incompatible local analysis inputs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import pickle


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs" / "study_13_24"
DEVELOPMENT = STUDY / "development"
REFERENCE_FILE = ROOT / "config" / "reference.json"
REFERENCE = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
REFERENCE_SHA = hashlib.sha256(REFERENCE_FILE.read_bytes()).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(f"Study specification mismatch in {label}. Check config/reference.json.")


def validate_features(size, features):
    require(size in REFERENCE, "model size")
    require(isinstance(features, (list, tuple)) and list(features) == REFERENCE[size]["features"],
            f"{size} predictor names or order")


def validate_model_spec(size, data):
    """Check a development lock, a metadata dictionary or a fitted bundle."""
    require(isinstance(data, dict), "model specification")
    validate_features(size, data.get("features"))
    ref = REFERENCE[size]
    require(data.get("model_size", size) == size, f"{size} model size")
    require(data.get("locked_components") == ref["locked_components"], f"{size} component sequence")
    threshold_keys = [key for key in ("threshold", "locked_threshold") if key in data]
    require(threshold_keys, f"{size} missing threshold")
    for key in threshold_keys:
        value = data[key]
        require(isinstance(value, (int, float)) and math.isclose(
            value, ref["locked_threshold"], rel_tol=0.0, abs_tol=1e-12), f"{size} threshold")
    for key in ("locked_model", "locked_name"):
        if key in data:
            require(data[key] == " + ".join(ref["locked_components"]), f"{size} ensemble label")
    if "winner_models" in data:
        require(all(name in data["winner_models"] for name in ref["locked_components"]),
                f"{size} fitted components")
    if "metadata" in data:
        validate_model_spec(size, data["metadata"])


def validate_metadata(folder, size):
    for name in ("development_lock_metadata.json", "locked_model_metadata.json"):
        validate_model_spec(size, json.loads((folder / name).read_text(encoding="utf-8")))


def record_local_digest(path):
    """Record the hash of a freshly completed run inside its private directory."""
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(value + "\n", encoding="ascii")


def load_study_bundle(path, size):
    """For trusted local outputs only. A checksum does not authenticate a pickle."""
    validate_metadata(path.parent, size)
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != REFERENCE[size]["reference_sha256"]:
        receipt = path.with_suffix(".sha256")
        require(receipt.is_file() and receipt.read_text(encoding="ascii").strip() == actual,
                f"{size} local development file checksum")
    lock = pickle.loads(raw)
    validate_model_spec(size, lock)
    require("winner_models" in lock and "threshold" in lock, f"{size} fitted bundle")
    return lock

