"""Release regressions use only the bundled projections and synthetic requests."""
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import catalog, forecast, history, server, inputs, evaluate
from models.forest import config
from run import ROOT, FILES


def example(group):
    return json.loads((ROOT / "examples" / (FILES[group] + ".json")).read_bytes())


class PublicClient(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cache = patch.object(history, "CACHE", Path(folder.name))
        cache.start()
        self.addCleanup(cache.stop)

    def test_unified_archive(self):
        d = history.load("bundled")
        d.update(source_sha256="f" * 64, published_at="2026-12-28T07:55:00Z")
        for r in d["rows"]:
            if (
                r["kind"] == "preview"
                and r["metric"] == "scores"
                and r["player"] == "Alexander Isak"
            ):
                r["prediction"] = None
        history.save(d)
        for name, args in [
            ("get_edition", {}),
            ("get_prediction", {"metric": "scores"}),
            ("list_score_forecasts", {}),
            ("query_history", {"metric": "scores"}),
        ]:
            for edition in ("latest", "bundled", "f" * 64):
                a = server.call(name, dict(args, edition=edition))
                self.assertEqual(
                    a["source_sha256"], history.load(edition)["source_sha256"]
                )
            self.assertEqual(server.call(name, args)["published_at"], d["published_at"])
        self.assertIsNone(
            forecast.lookup("scores", player="Isak")["values"][0]["prediction"]
        )
        self.assertEqual(
            forecast.lookup("scores", player="Isak", edition="legacy")["values"][0][
                "prediction"
            ],
            20.61,
        )

    def test_score_choices(self):
        info = forecast.edition_info()
        self.assertEqual(info["options"]["match_score"], 1)
        self.assertFalse(info["routes"]["match_score"][1]["available"])
        self.assertTrue(
            any(len(f["score"]) == 2 for f in forecast.list_scores()["forecasts"])
        )
        with self.assertRaises(ValueError):
            forecast.lookup(option=2)

    def test_option_catalog(self):
        for key in history.METRICS:
            labels = catalog.routes(key)
            self.assertEqual(len(labels), history.METRICS[key].get("options", 2))
            self.assertEqual([r["option"] for r in labels if r["offline_weights"]], [1])
            self.assertEqual(
                set(r["option"] for r in history.load()["rows"] if r["metric"] == key),
                set(range(1, len(labels) + 1)),
            )
        self.assertNotEqual(
            catalog.route("assist", 2)["name"], catalog.route("scores", 2)["name"]
        )

    def test_style(self):
        self.assertEqual(
            [r["short"] for r in catalog.STYLE_LABELS], config("style")["classes"]
        )
        self.assertEqual(len({r["id"] for r in catalog.STYLE_LABELS}), 4)
        for row in history.query("style", limit=200)["rows"]:
            self.assertEqual(row["style_id"], catalog.STYLE_ID[row["prediction"]])

    def test_no_site_packages(self):
        for group in FILES:
            args = [sys.executable, "-BS", "inputs.py", group]
            self.assertTrue(json.loads(subprocess.check_output(args, cwd=ROOT)))
            result = json.loads(
                subprocess.check_output(
                    args + ["examples/" + FILES[group] + ".json"], cwd=ROOT
                )
            )
            self.assertTrue(result["warnings"])

    def test_sparse_inputs(self):
        a = inputs.inspect("team_outlook", example("team_outlook"))
        fields = a["supplied_fields"]
        self.assertEqual(fields["factors"], dict(provided=0, possible=3462))
        self.assertEqual(fields["state_1.external_context"]["possible"], 17)
        self.assertEqual(fields["state_3.external_context"]["possible"], 25)
        self.assertEqual(a["recommended_use"], "demonstration_only")
        self.assertEqual(fields["yellow_any.enabled_extra"]["possible"], 18)

    def error(self, name, **args):
        r = server.dispatch("tools/call", dict(name=name, arguments=args))
        self.assertTrue(r["isError"])
        return json.loads(r["content"][0]["text"])

    def test_error_fields(self):
        for family in FILES:
            doc = example(family)
            if family == "team_outlook":
                doc["histories"][0][0]["available_at"] = doc["as_of"]
                path = "histories[0][0].available_at"
            elif family == "redadv":
                doc["players"][0]["slots"] = {"scores": 141}
                path = "players[0].slots.scores"
            else:
                doc["minutes"]["last_season"].pop()
                path = "case[2].last_season"
            err = self.error("run_inference", family=family, input=doc)
            self.assertEqual(err["field"], path)
            self.assertIn("expected", err)
        self.assertEqual(
            self.error("get_prediction", option=True, metric="scores")["field"],
            "option",
        )

    def test_explicit_demo(self):
        prompt = "Will minutes exceed last season?"
        err = self.error("ask_question", prompt=prompt)
        self.assertEqual(err["field"], "inputs")
        self.assertNotIn("--demo", str(err))
        result = server.call("ask_question", {"demo": True, "prompt": prompt})
        self.assertTrue(result["fictional_example"])
        self.error("ask_question", demo=True, prompt=prompt, inputs={})

    def test_scores_and_classes(self):
        a = evaluate.local_metrics(
            json.loads((ROOT / "examples/holdout.json").read_bytes())
        )
        self.assertEqual(
            a["match_score"], dict(n=2, exact=1, direction=2, goals_mae=0.25)
        )
        self.assertEqual(a["style"], dict(n=2, correct=1))
        for invalid in (
            {"style": [["unknown", "low_cards"]]},
            {"match_score": [[[1, 2], [None, 1]]]},
        ):
            with self.assertRaises(ValueError):
                evaluate.local_metrics(invalid)
