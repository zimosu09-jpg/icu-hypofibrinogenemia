"""Loopback-only calculator. Use synthetic values to inspect the interface."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from compact_contract import (
    BOUNDS as INPUT_BOUNDS, COMPONENTS, FEATURES, FEATURE_POLICY, MODEL_SHA,
    MODEL_VERSION, PUBLIC_RANGES, PUBLIC_RANGE_SHA, RANGE_SHA, THRESHOLD,
    check_ranges, load_frozen, mean_probability,
)

WEB_ROOT = Path(__file__).resolve().parent / "static"
STATIC_FILES = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
POLICY_HASH = hashlib.sha256(json.dumps({
    "bounds": INPUT_BOUNDS, "required": sorted(FEATURES),
    "fibrinogen_exclusive": True, "policy": FEATURE_POLICY,
}, sort_keys=True).encode("utf-8")).hexdigest()
WINDOWS = {'bicarbonate': ('Latest valid value in [max(hospital admission, index minus 24 hours), index].',
                 'Latest valid measurement.'),
 'index_fibrinogen': ('ICU admission through 24 hours, inclusive.',
                      'First recorded value strictly above 20 and below 200 mg/dL.'),
 'invasive_ventilation': ('At the recorded index: start <= index < end.',
                          '1: qualifying active interval; 0: no qualifying mapped evidence.'),
 'spo2': ('Median of valid values in [max(ICU admission, index minus 6 hours), index].',
          'Median of valid observations.'),
 'heart_rate': ('Median of valid values in [max(ICU admission, index minus 6 hours), index].',
                'Median of valid heart rate observations.')}

def feature_metadata():
    check_ranges()
    rows = []
    for order, (key, label, unit, low, median, high, lower, upper) in enumerate(PUBLIC_RANGES, 1):
        window, aggregation = WINDOWS.get(key, WINDOWS["bicarbonate"])
        rows.append({
            "feature": key, "display_name": label, "unit": unit,
            "q01": low, "median": median, "q99": high, "input_order": order,
            "binary": key == "invasive_ventilation", "minimum": lower, "maximum": upper,
            "minimum_exclusive": key == "index_fibrinogen",
            "maximum_exclusive": key == "index_fibrinogen",
            "required": True, "window": window, "aggregation": aggregation,
            "missingness": "A documented value is required for this complete-case evaluation.",
        })
    return rows


class LockedCompactPredictor:
    def __init__(self):
        self.lock = load_frozen()
        self.model_sha256 = self.source_model_sha256 = MODEL_SHA
        self.range_sha256 = PUBLIC_RANGE_SHA
        self.model_version = MODEL_VERSION
        self.features, self.components, self.threshold = list(FEATURES), COMPONENTS, THRESHOLD
        self.ranges = pd.DataFrame(feature_metadata())
        self.baseline = self.ranges["median"].to_numpy(dtype=float).reshape(1, -1)
        self.explainer_lock = threading.Lock()
        reference = float(self.predict_array(self.baseline)[0])
        if not math.isfinite(reference) or not 0 <= reference <= 1:
            raise RuntimeError("The startup check failed.")

    def predict_array(self, values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(values, dtype=float), columns=self.features)
        return mean_probability(self.lock, frame)

    def explain_at_fixed_paths(self, array, **_unused):
        """Estimate local values from eight fixed orders and their reverses."""
        rng = np.random.default_rng(42)
        orders = [rng.permutation(len(self.features)) for _ in range(8)]
        paths = [direction for order in orders for direction in (order, order[::-1])]
        blocks = []
        for path in paths:
            row = self.baseline[0].copy()
            states = [row.copy()]
            for feature_index in path:
                row[feature_index] = array[0, feature_index]
                states.append(row.copy())
            blocks.append(states)
        probabilities = self.predict_array(np.concatenate(blocks)).reshape(len(paths), -1)
        differences = np.diff(probabilities, axis=1)
        effects = np.zeros(len(self.features))
        for path, difference in zip(paths, differences):
            effects[path] += difference
        return SimpleNamespace(values=effects / len(paths), base_values=probabilities[0, 0])

    def metadata(self):
        feature_rows = feature_metadata()
        return {
            "title": "Early Hypofibrinogenemia ICU Mortality Predictor",
            "intended_population": (
                "Adults with a first qualifying fibrinogen value >20 and <200 mg/dL within 24 hours "
                "of ICU admission."
            ),
            "outcome": "In-hospital mortality",
            "time_zero": (
                "Recorded time of the first qualifying fibrinogen measurement >20 and <200 mg/dL "
                "during ICU hours 0–24; use only predictor records timestamped at or before this cutoff."
            ),
            "model": self.lock["locked_model"],
            "model_sha256": self.model_sha256,
            "model_version": self.model_version,
            "source_model_sha256": self.source_model_sha256,
            "input_contract_sha256": self.range_sha256,
            "input_policy_sha256": POLICY_HASH,
            "feature_policy": FEATURE_POLICY,
            "components": self.components,
            "threshold": self.threshold,
            "features": feature_rows,
            "original_range_sha256": RANGE_SHA,
            "privacy": "All calculations run on this computer. The calculator does not save inputs.",
            "explanation": (
                "Approximate local Shapley contributions from 16 fixed paths, relative to the "
                "MIMIC-IV fitting-partition median reference."
            ),
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if set(payload) - set(self.features):
            raise ValueError("Only the 13 approved model inputs are accepted")
        values = []
        warnings = []
        lookup = self.ranges.set_index("feature")
        for feature in self.features:
            if feature not in payload:
                raise ValueError(f"Missing required feature: {feature}")
            if payload[feature] is None:
                raise ValueError(f"{feature} cannot be missing")
            try:
                if isinstance(payload[feature], bool):
                    raise ValueError(f"{feature} must be numeric, not boolean")
                value = float(payload[feature])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{feature} must be numeric") from exc
            if not math.isfinite(value):
                raise ValueError(f"{feature} must be finite")
            if feature == "invasive_ventilation" and value not in (0.0, 1.0):
                raise ValueError("invasive_ventilation must be 0 or 1")
            lower, upper = INPUT_BOUNDS[feature]
            outside = value < lower or (upper is not None and value > upper)
            if feature == "index_fibrinogen":
                outside = value <= lower or value >= upper
            if outside:
                interval = (f">{lower:g} and <{upper:g}" if feature == "index_fibrinogen"
                            else f"{lower:g}–{upper:g}" if upper is not None else f">={lower:g}")
                raise ValueError(f"{feature} is outside the development input contract ({interval}); check units and allowed measurement window")
            q01 = float(lookup.loc[feature, "q01"])
            q99 = float(lookup.loc[feature, "q99"])
            if value < q01 or value > q99:
                warnings.append(
                    f"{feature} is outside the fitting-partition 1st-99th percentile range."
                )
            values.append(value)

        array = np.asarray(values, dtype=float).reshape(1, -1)
        probability = float(self.predict_array(array)[0])
        with self.explainer_lock:
            explanation = self.explain_at_fixed_paths(array)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("Invalid probability")
        effects = np.asarray(explanation.values, dtype=float).reshape(-1)
        base_value = float(np.asarray(explanation.base_values, dtype=float).reshape(-1)[0])
        if not math.isclose(base_value + float(effects.sum()), probability, rel_tol=0, abs_tol=1e-8):
            raise RuntimeError("Contribution reconciliation failed")
        rows = []
        for feature, value, effect in zip(self.features, values, effects):
            meta = lookup.loc[feature]
            rows.append(
                {
                    "feature": feature,
                    "display_name": str(meta["display_name"]),
                    "value": value if math.isfinite(value) else None,
                    "imputed": not math.isfinite(value),
                    "unit": str(meta["unit"]),
                    "shap": float(effect),
                }
            )
        rows.sort(key=lambda row: abs(row["shap"]), reverse=True)
        return {
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "probability": probability,
            "percent": 100.0 * probability,
            "threshold": self.threshold,
            "classification": "Above locked threshold" if probability >= self.threshold else "Below locked threshold",
            "base_value": base_value,
            "shap_sum_check": base_value + float(np.sum(effects)),
            "local_shap": rows,
            "warnings": warnings,
            "missing_features": [],
            "input_policy_sha256": POLICY_HASH,
            "disclaimer": (
                "Research-use statistical estimate only; not a diagnostic device or clinical directive."
            ),
        }


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


class AppHandler(SimpleHTTPRequestHandler):
    predictor: LockedCompactPredictor

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress request logging so feature values can never leak through logs.
        return

    def send_json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json_bytes(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        super().end_headers()

    def parse_request(self):
        if not super().parse_request():
            return False
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_error(HTTPStatus.FORBIDDEN)
            return False
        return True

    def do_GET(self) -> None:
        request_path = urlsplit(self.path).path
        if request_path == "/api/health":
            self.send_json(
                {
                    "ok": True,
                    "model_loaded": True,
                    "startup_self_test": "PASS",
                    "model_version": self.predictor.model_version,
                    "feature_count": len(self.predictor.features),
                    "input_contract_sha256": self.predictor.range_sha256,
                    "input_policy_sha256": POLICY_HASH,
                }
            )
            return
        if request_path == "/api/meta":
            self.send_json(self.predictor.metadata())
            return
        if request_path not in STATIC_FILES:
            self.send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        self.path = "/" + STATIC_FILES[request_path]
        super().do_GET()

    def do_HEAD(self) -> None:
        request_path = urlsplit(self.path).path
        if request_path not in STATIC_FILES:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.path = "/" + STATIC_FILES[request_path]
        super().do_HEAD()

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/predict":
            self.send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Content-Type must be application/json")
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.send_json({"ok": False, "error": "Cross-origin submission is not allowed"}, HTTPStatus.FORBIDDEN)
                return
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Transfer-Encoding is not supported")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 8_192:
                raise ValueError("Invalid request size")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete JSON request")
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            result = self.predictor.predict(payload)
            self.send_json({"ok": True, **result})
        except (ValueError, UnicodeDecodeError) as exc:
            self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception:
            self.send_json(
                {"ok": False, "error": "Local prediction failed; inspect the server environment."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )


class BoundedHTTPServer(ThreadingHTTPServer):
    """Bound concurrent work; TLS and public request limits belong to the proxy."""
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, *args, **kwargs):
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def create_server(port):
    AppHandler.predictor = LockedCompactPredictor()
    return BoundedHTTPServer(("127.0.0.1", port), AppHandler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8797, type=int)
    args = parser.parse_args()
    server = create_server(args.port)
    print(f"Compact model ready at http://127.0.0.1:{server.server_port}/ ({MODEL_VERSION})", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
