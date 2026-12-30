import json
import unittest
import math
from pathlib import Path
import subprocess
import sys
import importlib.util

from forecast import DATA, lookup

ROOT = Path(__file__).resolve().parents[1]


class Kit(unittest.TestCase):
    def test_snapshot(self):
        metrics = json.loads((ROOT / "data/metrics.json").read_text())
        self.assertEqual(
            set(DATA),
            {
                "fixture",
                "source_blob",
                "published_at",
                "score_archive",
                "players",
                "source",
            },
        )
        self.assertEqual(set(metrics), set(DATA["players"]) | {"match_score"})
        self.assertEqual(len(DATA["score_archive"]), 15)
        for f in [DATA["fixture"], *DATA["score_archive"]]:
            self.assertEqual(
                set(f), {"home", "opponent", "date", "competition", "score"}
            )
            for pair in f["score"]:
                self.assertTrue(
                    len(pair) == 2 and all(type(x) is int and x >= 0 for x in pair)
                )
        count = missing = 0
        for metric, g in DATA["players"].items():
            self.assertEqual(set(g), {"unit", "routes"})
            self.assertEqual(metrics[metric]["unit"], g["unit"])
            self.assertEqual(len(g["routes"]), metrics[metric]["options"])
            for i, r in enumerate(g["routes"], 1):
                self.assertEqual(set(r), {"option", "values"})
                self.assertEqual(i, r["option"])
                for row in r["values"]:
                    self.assertEqual(set(row), {"name", "prediction"})
                    v = row["prediction"]
                    if v is None:
                        missing += 1
                        continue
                    self.assertTrue(math.isfinite(v))
                    if g["unit"] == "%":
                        self.assertTrue(0 <= v <= 100)
                    if g["unit"] == "events":
                        self.assertGreaterEqual(v, 0)
                    count += 1
        self.assertEqual((count, missing), (768, 40))

    def test_away_and_filter(self):
        self.assertFalse(lookup(edition="legacy")["home"])
        self.assertEqual(lookup(edition="legacy")["values"], [2, 1])
        self.assertEqual(
            lookup("scores", player="ISAK", edition="legacy")["values"][0][
                "prediction"
            ],
            20.61,
        )
        self.assertEqual(lookup("scores", player="Unknown Example")["values"], [])
        with self.assertRaises(ValueError):
            lookup("assist", 4)

    def test_protocol(self):
        def call(name, **args):
            return ("tools/call", dict(name=name, arguments=args))

        requests = [
            ("initialize", {"protocolVersion": "2025-06-18"}),
            ("tools/list", {}),
            call("get_edition", edition="bundled"),
            call("get_prediction", metric="scores", player="Isak", edition="bundled"),
            call("list_score_forecasts", edition="bundled"),
            call("get_prediction", metric="x"),
        ]
        lines = [
            json.dumps(dict(jsonrpc="2.0", id=i, method=m, params=p))
            for i, (m, p) in enumerate(requests)
        ]
        lines.insert(
            1, json.dumps(dict(jsonrpc="2.0", method="notifications/initialized"))
        )
        raw = subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "server.py")],
            input="\n".join(lines) + "\n",
            text=True,
        )
        replies = [json.loads(r)["result"] for r in raw.splitlines()]
        self.assertEqual(len(replies), 6)
        self.assertEqual(replies[0]["protocolVersion"], "2025-06-18")
        self.assertEqual(len(replies[1]["tools"]), 6)
        self.assertIn("Aston Villa", replies[2]["content"][0]["text"])
        self.assertIn("22.89", replies[3]["content"][0]["text"])
        self.assertEqual(
            len(json.loads(replies[4]["content"][0]["text"])["forecasts"]), 16
        )
        self.assertTrue(replies[5]["isError"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch tests")
class Demo(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "examples/synthetic.json").read_text())

    def test_training(self):
        from models.demo import fit_predict

        result = fit_predict(self.doc, 1)
        self.assertEqual(set(result), set(DATA["players"]) | {"match_score"})
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["match_score"]), 2)

    def test_cutoff(self):
        from models.demo import fit_predict

        self.doc["forecast"]["player"][0]["available_at"] = self.doc["forecast"][
            "kickoff"
        ]
        with self.assertRaises(ValueError):
            fit_predict(self.doc, 1)

    def test_no_fake_zero(self):
        from models.demo import fit_predict

        for r in self.doc["training"]:
            r["labels"]["keeper_shot_value"] = None
        self.assertIsNone(fit_predict(self.doc, 1)["keeper_shot_value"])
