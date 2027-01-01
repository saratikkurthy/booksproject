import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import web
from telugu_book.precheck import _model_profile, estimate_time


class ModelSpeedGuidanceTests(unittest.TestCase):
    def test_preset_and_guidance_ui_present(self):
        html = web.INDEX_HTML
        for text in [
            'id="modelPreset"', 'id="moreModelPreset"',
            "Quality — best meanings, slowest",
            "Balanced — faster MoE translation",
            "Fast — much faster MoE/small models",
            "modelGuidanceText", "updateModelGuidance",
            "applyModelPreset", "gemma4:26b",
            "completed checkpoints are reused",
            "Settings & Access → Model manager",
        ]:
            self.assertIn(text, html)

    def test_gemma4_26b_is_moe_in_precheck(self):
        profile = _model_profile("gemma4:26b")
        self.assertEqual(profile["kind"], "moe")
        self.assertEqual(profile["active_params_b"], 3.8)
        fast = estimate_time(100, "gemma4:26b", workers=4)
        quality = estimate_time(100, "gemma4:31b", workers=4)
        self.assertLess(fast["minutes_likely"],
                        quality["minutes_likely"] / 2)


if __name__ == "__main__":
    unittest.main()
