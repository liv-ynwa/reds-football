import importlib.util
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class Pretrained(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from models import pretrained

        torch.set_num_threads(1)
        cls.api = pretrained

    def setUp(self):
        self.doc = json.loads((ROOT / "examples/prematch.json").read_text())

    def test_golden(self):
        expected = json.loads((ROOT / "examples/prediction.json").read_text())
        got = self.api.predict(self.doc)
        self.assertEqual(got["match_score"]["pick"], [1, 1])
        for x, y in zip(
            got["match_score"]["estimates"], expected["match_score"]["estimates"]
        ):
            self.assertAlmostEqual(x, y, delta=2e-5)
        self.assertEqual(len(got["players"]), 2)
        for row, ref in zip(got["players"], expected["players"]):
            for metric in self.api.PLAYER_TARGETS:
                if ref[metric] is None:
                    self.assertIsNone(row[metric])
                else:
                    self.assertAlmostEqual(row[metric], ref[metric], delta=2e-5)

    def test_numeric_members(self):
        n = 0

        def numeric(x):
            if isinstance(x, list):
                return all(numeric(v) for v in x)
            return type(x) in (int, float, bool) and math.isfinite(x)

        for target in (*self.api.PLAYER_TARGETS, "match_score"):
            spec = self.api.read_verified(f"weights/{target}.json")
            self.assertEqual(
                set(spec)
                - {
                    "target",
                    "family",
                    "members",
                    "window",
                    "gates",
                    "stats",
                    "calibration",
                    "center",
                    "scale",
                    "hidden",
                },
                set(),
            )
            for group in spec["stats"].values():
                self.assertEqual(
                    set(group),
                    {"means", "scales", "medians", "active_values", "active_missing"},
                )
                self.assertTrue(all(map(numeric, group.values())))
            for params in spec["members"]:
                n += 1
                self.assertTrue(all(map(numeric, params.values())))
        self.assertEqual(n, 11)

    def test_digest_tamper(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "integrity"):
                self.api.read_verified("weights/scores.json")

    def test_cutoff(self):
        self.doc["own"][0]["available_at"] = self.doc["as_of"]
        with self.assertRaises(ValueError):
            self.api.predict(self.doc)

    def test_no_observed_target(self):
        self.doc["players"][0]["labels"] = {"scores": 1}
        with self.assertRaises(ValueError):
            self.api.predict(self.doc)

    def test_new_input_affects_prediction(self):
        initial = self.api.predict(self.doc)
        self.doc["players"][0]["name"] = "Another name"
        renamed = self.api.predict(self.doc)
        self.assertEqual(
            initial["players"][0]["scores"], renamed["players"][0]["scores"]
        )
        self.doc["players"][0]["history"][-1]["stats"]["goals"] = 3
        changed = self.api.predict(self.doc)
        self.assertNotAlmostEqual(
            initial["players"][0]["scores"], changed["players"][0]["scores"]
        )

    def test_score_only_no_rosters(self):
        self.doc.pop("players")
        for key in ("own", "opponent"):
            for row in self.doc[key]:
                row.pop("roster")
        result = self.api.predict(self.doc)
        self.assertEqual(result["players"], [])
        self.assertTrue(all(x >= 0 for x in result["match_score"]["estimates"]))

    def test_invalid_slot(self):
        self.doc["players"][0]["slots"] = {"scores": -1}
        with self.assertRaises(ValueError):
            self.api.predict(self.doc)
