import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from lab.arena import CandidateMatchError, summarize
from lab.common import CandidateError, LabError
from lab.sandbox import check_sources, source_id, source_path
from lab.state import Store
from lab.training import check_general, comparison, parse_call, practice, round_once


def result(arena, outcome="timeout", progress=0):
    return {"arena": arena, "purpose": "comparison", "seconds": 32, "speed": 1,
            "strict": True, "outcome": outcome, "progress": progress}


class EvaluationTests(unittest.TestCase):
    def test_standard_promotion_requires_independent_validation(self):
        for regression in (False, True):
            with self.subTest(regression=regression), tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)):
                store = Store()
                files = {"player.py": "pass", "build.sh": "true"}
                candidate = source_id(files)
                games = []

                def referee(source, arena, seconds, purpose, model):
                    new = source_id(source) == candidate
                    progress = 2 if (new and arena in ("A", "B")) else 1
                    if regression and new and arena == "V":
                        progress = 0
                    games.append((arena, purpose, seconds))
                    return dict(result(arena, progress=progress), id=str(len(games)), seconds=seconds, purpose=purpose)

                model = Mock(model="unit-test", calls=0, input_tokens=0, output_tokens=0)
                with patch("lab.training.develop", return_value=(files, {})), patch("lab.training.play", referee), redirect_stdout(io.StringIO()):
                    status = round_once(store, model, "standard", 1)
                self.assertEqual(status, "rejected" if regression else "promoted")
                self.assertEqual(store.champion("standard"), store.seed if regression else candidate)
                self.assertEqual(store.champion("quick"), store.seed)
                self.assertEqual(games.count(("A", "comparison", 480)), 4)
                self.assertEqual(games.count(("B", "comparison", 480)), 4)
                self.assertEqual(games.count(("V", "validation", 480)), 4)
                self.assertNotIn("H", [arena for arena, _, _ in games])
                store.db.close()

    def test_map_regression_outweighs_auxiliary_score(self):
        old = [result("A", "win"), result("B")]
        new = [result("A", progress=100), result("B", "win", 100)]
        self.assertEqual(comparison(old, new)[0], -1)

    def test_tie_and_invalid_conditions(self):
        self.assertEqual(comparison([result("A")], [result("A")])[0], 0)
        for new in (result("B"), result("A", "invalid"), dict(result("A"), seconds=120)):
            with self.assertRaises(LabError):
                comparison([result("A")], [new])

    def test_initial_stock_and_preplaced_factories_do_not_count(self):
        state = dict(drills=13, smelters=3, factories=2, units=1, heavy=0, silicon=1000,
                     lead=600, copper=1000, enemy_hp=1100, wave=1)
        self.assertEqual(summarize([state, state], "timeout")["progress"], 0)
        report = summarize([state, dict(state, enemy_hp=550, units=3, heavy=1)], "timeout")
        self.assertEqual(report["progress"], 58)
        self.assertEqual(report["outcome"], "timeout")


class DeveloperTests(unittest.TestCase):
    def test_failed_practice_returns_own_observations_and_stderr(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.training.DATA", Path(temp)):
            match = Path(temp) / "matches" / "example"
            match.mkdir(parents=True)
            (match / "player.log").write_text("own diagnostic")
            (match / "observations.jsonl").write_text('{"op":"self"}\n')
            dev, ids = Mock(), []
            dev.snapshot.return_value = {"player.py": "pass", "build.sh": "true"}
            with patch("lab.training.play", side_effect=CandidateMatchError("example", "exited early")):
                store = Mock()
                store.version.return_value = "practice-version"
                response = practice(dev, None, "A", 10, ids, store)
            self.assertEqual(ids, ["example"])
            self.assertEqual(response["version"], "practice-version")
            self.assertEqual(response["report"], {"error": "exited early"})
            received = {args[0][-1]: args[1] for args, _ in dev.exec.call_args_list}
            self.assertEqual(received[response["player.log"]], "own diagnostic")
            self.assertEqual(received[response["observations.jsonl"]], '{"op":"self"}\n')

    def test_text_tool_transports(self):
        expected = {"tool": "read", "path": "player.py"}
        self.assertEqual(parse_call("I will inspect it.\n" + json.dumps(expected)), expected)
        self.assertEqual(parse_call('<｜DSML｜ invoke name="read"><｜DSML｜ parameter name="path" string="true">player.py</｜DSML｜ parameter></｜DSML｜ invoke>'), expected)
        code = parse_call("WRITE tools/check.py\n```python\nprint('ok')\n```")
        self.assertEqual(code["content"], "print('ok')\n")

    def test_version_and_source_boundaries(self):
        files = {"player.py": "pass", "build.sh": "true"}
        self.assertEqual(source_id(files), source_id(dict(reversed(list(files.items())))))
        for path in ("/etc/passwd", "../judge", "lib/../score", "./foo"):
            with self.assertRaises(ValueError):
                source_path(path)
        with self.assertRaises(ValueError):
            check_sources({"player.py": "pass"})
        with self.assertRaises(CandidateError):
            check_general({"player.py": "if current_map == 'Fungal Pass': pass"})

    def test_atomic_promotion_rollback_and_recovery(self):
        with tempfile.TemporaryDirectory() as td, patch("lab.state.DATA", Path(td)):
            store = Store()
            self.addCleanup(store.db.close)
            parent = store.champion("quick")
            candidate = store.version({"player.py": "print('candidate')", "build.sh": "true"})
            number, _ = store.begin("quick")
            store.stage(number, candidate, {})
            store.recover()
            self.assertEqual(store.history("quick")[0]["status"], "interrupted")
            self.assertEqual(store.champion("quick"), parent)
            with self.assertRaises(LabError):
                store.rollback("quick", candidate)
            number, _ = store.begin("quick")
            store.stage(number, candidate, {})
            store.finish(number, "promoted", {})
            self.assertEqual(store.champion("quick"), candidate)
            self.assertEqual(store.champion("standard"), parent)
            self.assertEqual(store.rollback("quick", None), parent)
            self.assertEqual(store.files(candidate)["player.py"], "print('candidate')")
