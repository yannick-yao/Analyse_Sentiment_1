import unittest
from unittest.mock import patch

from model import choose_model_kind, load_model_artifacts


class ManualModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "recommended_model": "lightweight",
            "multilingual_available": True,
            "multilingual_eligible": False,
            "required_ram": 3 * 1024**3,
            "available_ram": 2 * 1024**3,
            "lightweight_available": True,
            "lightweight_eligible": True,
        }

    def test_manual_xlm_selection_can_bypass_only_the_ram_estimate(self):
        with self.assertRaises(MemoryError):
            choose_model_kind(self.profile, "multilingual")

        self.assertEqual(
            choose_model_kind(
                self.profile,
                "multilingual",
                allow_insufficient_ram=True,
            ),
            "multilingual",
        )

    def test_auto_selection_keeps_the_existing_resource_guard(self):
        self.assertEqual(choose_model_kind(self.profile, "auto"), "lightweight")

    def test_manual_load_passes_the_explicit_override_to_model_loader(self):
        with (
            patch("model.detect_model_resources", return_value=self.profile),
            patch("model._load_multilingual_model", return_value="loaded") as loader,
        ):
            result = load_model_artifacts(
                "multilingual",
                allow_insufficient_ram=True,
            )

        self.assertEqual(result, "loaded")
        loader.assert_called_once()


if __name__ == "__main__":
    unittest.main()
