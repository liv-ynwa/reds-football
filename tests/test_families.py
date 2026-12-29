import unittest
import json
import importlib.util
from pathlib import Path
import run
import server

root = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((root / "examples" / name).read_text())


class Families(unittest.TestCase):
    def test_question(self):
        result = run.run("question")
        self.assertEqual(set(result), {"player", "collective", "minutes"})
        self.assertAlmostEqual(result["player"]["probability"], 0.42589153846)
        self.assertAlmostEqual(result["collective"]["probability"], 0.553262920099)
        self.assertAlmostEqual(
            result["minutes"]["probability_exceed_last_season"], 0.866489090175
        )

    def test_question_gate(self):
        data = example("question.json")
        data["player"]["family"] = "TEAM"
        with self.assertRaises(ValueError):
            run.infer("question", data)

    def test_offline_tool(self):
        r = server.call("run_inference", {"family": "question"})
        self.assertTrue(r["fictional_example"])
        self.assertEqual(r["output"]["minutes"]["verdict"], "yes")
        with self.assertRaises(ValueError):
            server.call(
                "run_inference", {"family": "question", "input": "example.json"}
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_all_team_outlook(self):
        result = run.run("team_outlook")
        ref = example("all_predictions.json")["team_outlook"]
        self.assertEqual(len(result), 6)
        for field in ["state_1", "state_3"]:
            self.assertEqual(result[field]["point"], ref[field]["point"])
            self.assertAlmostEqual(
                result[field]["mass_within_six"],
                ref[field]["mass_within_six"],
                delta=1e-5,
            )
        for f in ("red", "yellow_zero", "yellow_count"):
            self.assertAlmostEqual(result[f]["whole"], ref[f]["whole"], delta=1e-5)
            self.assertEqual(len(result[f]["segments"]), 6)
        self.assertEqual(len(result["style"]), 3)
        for horizon in result["style"]:
            self.assertAlmostEqual(sum(horizon.values()), 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_forecast_cutoff(self):
        team_outlook = example("team_outlook.json")
        team_outlook["histories"][1][-1]["available_at"] = team_outlook["as_of"]
        with self.assertRaises(ValueError):
            run.infer("team_outlook", team_outlook)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_reject_state_target(self):
        team_outlook = example("team_outlook.json")
        team_outlook["histories"][0][0]["stats"]["state"] = 45
        with self.assertRaises(ValueError):
            run.infer("team_outlook", team_outlook)
