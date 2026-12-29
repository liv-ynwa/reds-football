import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ask
import evaluate
import history
import inputs
import server
from run import run, ROOT, infer
from tools.verify import verify


class Release(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "examples/question.json").read_bytes())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        cache = patch.object(history, "CACHE", self.folder)
        cache.start()
        self.addCleanup(cache.stop)

    def test_time(self):
        p = self.data["player"]
        for year in (2050, 2025, 2025.0, True, None):
            p["prior"][0]["year"] = year
            with self.assertRaises(ValueError):
                infer("question", self.data)
        p["prior"][0]["year"] = 2024
        p["season"][0].update(played_at="2025-10-01T00:00:00Z", available_at=p["as_of"])
        with self.assertRaises(ValueError):
            infer("question", self.data)

    def test_short(self):
        for size in (0, 1, 37, 39):
            self.data["minutes"]["last_season"] = [45] * size
            with self.assertRaises(ValueError):
                infer("question", self.data)
        self.assertTrue(
            server.dispatch(
                "tools/call",
                dict(
                    name="run_inference",
                    arguments=dict(family="question", input=self.data),
                ),
            )["isError"]
        )

    def test_public_names(self):
        expected = ["team_outlook", "redadv", "question"]
        tool = next(t for t in server.TOOLS if t["name"] == "run_inference")
        self.assertEqual(tool["inputSchema"]["properties"]["family"]["enum"], expected)
        self.assertEqual(
            list(json.loads((ROOT / "examples/all_predictions.json").read_bytes())),
            expected,
        )
        self.assertIn(5, [row["number"] for row in ask.ask("Wirtz")["matches"]])
        self.assertEqual(ask.ask("#5"), ask.ask("Question 5"))

    def test_question_bank(self):
        self.assertEqual(len(ask.ask("list")["questions"]), 32)
        self.assertEqual(sum(len(q["judgments"]) for q in ask.BANK), 154)
        self.assertEqual(
            server.call("ask_question", dict(prompt="Question 5"))["matches"][0][
                "judgments"
            ][2]["verdict"],
            "More for Szoboszlai",
        )
        self.assertEqual(ask.ask("Question 24")["matches"][0]["judgments"], [])
        for prompt, label in [
            ("Will player tackles be above 1.1 times baseline?", "player"),
            ("Will minutes exceed last season?", "minutes"),
        ]:
            self.assertEqual(
                ask.ask(prompt, self.data)["output"], run("question")[label]
            )
        self.assertEqual(
            ask.ask("Will team goals be below 1 times baseline?", self.data)["model"],
            "collective",
        )
        with self.assertRaises(ValueError):
            ask.ask("unsupported", self.data)
        with self.assertRaises(ValueError):
            ask.ask("Will minutes exceed last season?")

    def test_coverage(self):
        self.assertTrue(inputs.inspect("question", self.data)["warnings"])

    def test_history(self):
        d = history.load()
        self.assertEqual(len(d["rows"]), 15194)
        keys = {
            "metric",
            "prediction",
            "date",
            "opponent",
            "player",
            "kind",
            "interval",
            "confidence",
            "option",
            "locked_at",
            "home",
            "horizon",
        }
        self.assertTrue(all(set(r) <= keys for r in d["rows"]))
        self.assertEqual(
            history.summary(d)["counts"],
            json.loads((ROOT / "data/evaluation.json").read_bytes())["coverage"],
        )
        rows = server.call(
            "query_history", dict(metric="scores", player="Isak", limit=10)
        )["rows"]
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["prediction"] for r in rows[:2]], [22.89, 20.61])
        self.assertEqual(
            history.query(
                "scores", player="Isak", opponent="Hull", date_from="2026-12-26"
            )["rows"],
            [rows[1]],
        )
        self.assertEqual(
            history.query("scores", player="Isak", offset=1, limit=1)["rows"], [rows[1]]
        )
        for args in [
            dict(edition="../../"),
            dict(limit=201),
            dict(offset=-1),
            dict(option=False),
            dict(date_from="xx"),
        ]:
            with self.assertRaises(ValueError):
                history.query("style", **args)

    def test_cache(self):
        d = history.load()
        self.assertEqual(history.save(d), "unchanged")
        newer = dict(d, source_sha256="a" * 64, published_at="2026-12-28T06:53:12Z")
        self.assertEqual(history.save(newer), "updated")
        self.assertEqual(history.load("a" * 64), newer)
        self.assertEqual(history.load("bundled"), d)
        with self.assertRaises(ValueError):
            history.save(d)
        with self.assertRaises(ValueError):
            history.project(b'{"sync":{"partial":true}}')
        self.assertEqual(history.load(), newer)
        next(self.folder.glob("*.json")).write_bytes(history.encode(d))
        with self.assertRaises(ValueError):
            history.load()

    def test_network_retry(self):
        with patch("history.time.sleep"), patch(
            "history.fetch", side_effect=[EOFError(), history.load()]
        ) as fetch:
            self.assertEqual(history.update()["status"], "unchanged")
            self.assertEqual(fetch.call_count, 2)
        with patch("history.fetch", side_effect=ValueError("incomplete")) as fetch:
            with self.assertRaises(ValueError):
                history.update()
            self.assertEqual(fetch.call_count, 1)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_checkout(self):
        (self.folder / "SHA256SUMS").write_text("")
        git = self.folder / ".git"
        git.mkdir()
        (git / "HEAD").write_text("ref: refs/heads/main")
        self.assertEqual(verify(self.folder), 0)
        extra = self.folder / "nested" / ".git"
        extra.mkdir(parents=True)
        (extra / "file").write_text("extra")
        with self.assertRaises(ValueError):
            verify(self.folder)

    def test_worktree_metadata(self):
        (self.folder / "SHA256SUMS").write_text("")
        git = self.folder / ".git"
        git.write_text("gitdir: ../repo/.git/worktrees/tmp")
        self.assertEqual(verify(self.folder), 0)
        git.write_text("invalid")
        with self.assertRaises(ValueError):
            verify(self.folder)

    def test_symlinks(self):
        (self.folder / "SHA256SUMS").write_text(
            hashlib.sha256(b"release").hexdigest() + "  file\n"
        )
        (self.folder / "file").write_bytes(b"release")
        env = self.folder / ".venv"
        env.mkdir()
        try:
            (env / "python").symlink_to(self.folder / "file")
        except OSError:
            self.skipTest("System does not permit symlinks")
        self.assertEqual(verify(self.folder), 1)
        (self.folder / ".git").symlink_to(env)
        with self.assertRaises(ValueError):
            verify(self.folder)
        (self.folder / ".git").unlink()
        (self.folder / "extra").symlink_to(env)
        with self.assertRaises(ValueError):
            verify(self.folder)

    def test_eval(self):
        metrics = evaluate.local_metrics(dict(red=[[0.5, 1]], tackles=[[2, 3]]))
        self.assertEqual(metrics["red"]["brier"], 0.25)
        self.assertEqual(metrics["tackles"]["mae"], 1)
        with self.assertRaises(ValueError):
            evaluate.local_metrics(dict(red=[[50, 1]]))
