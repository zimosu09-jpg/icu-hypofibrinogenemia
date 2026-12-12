"""Data-free checks for model identity and accidental cross-version substitution."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_identity import REFERENCE, validate_features, validate_model_spec


def example(size="compact"):
    spec = deepcopy(REFERENCE[size])
    return {"features": list(spec["features"]), "locked_components": list(spec["locked_components"]),
            "threshold": spec["locked_threshold"], "metadata": dict(spec, model_size=size)}


class IdentityTests(unittest.TestCase):
    def test_reference_specifications(self):
        for size in ("compact", "full"):
            validate_model_spec(size, example(size))
            validate_model_spec(size, REFERENCE[size])

    def test_equal_length_substitution(self):
        bundle = example()
        bundle["features"][-2:] = ["other_lab", "other_vital"]
        self.assertEqual(len(bundle["features"]), 13)
        with self.assertRaisesRegex(ValueError, "predictor"):
            validate_model_spec("compact", bundle)

    def test_reordered_predictors(self):
        with self.assertRaisesRegex(ValueError, "order"):
            validate_features("full", example("full")["features"][::-1])

    def test_components(self):
        bundle = example()
        bundle["locked_components"] = example("full")["locked_components"]
        with self.assertRaisesRegex(ValueError, "component"):
            validate_model_spec("compact", bundle)

    def test_threshold(self):
        for value in (0.0, float("nan"), None, example("full")["threshold"]):
            with self.subTest(value=value):
                bundle = example()
                bundle["threshold"] = value
                with self.assertRaisesRegex(ValueError, "threshold"):
                    validate_model_spec("compact", bundle)

    def test_nested_size(self):
        bundle = example("full")
        bundle["metadata"]["model_size"] = "compact"
        with self.assertRaisesRegex(ValueError, "model size"):
            validate_model_spec("full", bundle)

    def test_nested_threshold(self):
        bundle = example()
        bundle["metadata"]["locked_threshold"] += 0.01
        with self.assertRaisesRegex(ValueError, "threshold"):
            validate_model_spec("compact", bundle)

    def test_component_absent(self):
        bundle = example()
        bundle["winner_models"] = {}
        with self.assertRaisesRegex(ValueError, "fitted components"):
            validate_model_spec("compact", bundle)


if __name__ == "__main__":
    unittest.main()

