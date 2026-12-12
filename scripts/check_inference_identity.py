"""Reconstruct the deployment representation in memory from the trusted source."""
import hashlib
import json
import pickle

from model_identity import validate_model_spec
from compact_contract import MODEL, MODEL_SHA, ROOT, FEATURES, COMPONENTS, THRESHOLD


def main():
    identity = json.loads((ROOT / "config/web_identity.json").read_text(encoding="utf-8"))
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA or identity["source_model_sha256"] != MODEL_SHA:
        raise RuntimeError("The original restricted model is required.")
    frozen = pickle.loads(data)
    validate_model_spec("compact", frozen)
    if (frozen["features"] != list(FEATURES) or frozen["threshold"] != THRESHOLD
            or frozen["locked_components"] != COMPONENTS):
        raise RuntimeError("Unexpected model specification.")
    selected = {name: frozen["winner_models"][name] for name in COMPONENTS}
    reduced = {
        "features": frozen["features"], "locked_components": frozen["locked_components"],
        "locked_model": frozen["locked_model"], "threshold": frozen["threshold"],
        "source_model_sha256": MODEL_SHA, "winner_models": selected,
    }
    digest = hashlib.sha256(pickle.dumps(reduced, protocol=5)).hexdigest()
    if digest != identity["model_sha256"]:
        raise RuntimeError("Serialization did not reproduce the deployment digest. Check the original environment.")
    print("PASS  Deployment representation matches the recorded calculator SHA-256.")


if __name__ == "__main__":
    main()
