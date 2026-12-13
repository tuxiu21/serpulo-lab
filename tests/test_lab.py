import contextlib
import json
import io
import os
import tempfile
import threading
import time
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from lab.arena import Arena, CandidateMatchError, ObservationBuffer, PlayerBroker, bounded_record, play, prune_matches, summarize
from lab.common import CandidateError, LabError, MAPS
from lab.model import Model
from lab.sandbox import IMPORT_CHECK, check_sources, source_id, source_path
from lab.state import Store
from lab.training import (
    EDIT_SCRIPT, SYSTEM, WRITE_SCRIPT, _detect_repeat_cycle, _experiment_delta, _has_meaningful_change,
    _incumbent_baseline, _performed_action, _shell_template, check_general, compact_history, compare, comparison,
    develop, lookup_game_spec, parse_call, practice, previous_feedback, restore_champion_files, round_once,
    workspace_call,
)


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
        state = dict(drills=13, smelters=3, factories=2, reconstructors=0, power_gen=0,
                     units=1, heavy=0, silicon=1000, graphite=0, titanium=0,
                     lead=600, copper=1000, enemy_hp=1100, enemy_base_hp=4000, wave=1)
        self.assertEqual(summarize([state, state], "timeout")["progress"], 0)
        shells = summarize([state, dict(state, drills=14, smelters=4, factories=3)], "timeout")
        econ = summarize([state, dict(state, drills=14, smelters=4, factories=3, power_gen=60, silicon=1050)], "timeout")
        one_unit = summarize([state, dict(state, units=2)], "timeout")
        squad = summarize([state, dict(state, units=8)], "timeout")
        outer_dmg = summarize([state, dict(state, units=8, enemy_base_hp=2000)], "timeout")
        core_dmg = summarize([state, dict(state, units=3, heavy=1, enemy_hp=550)], "timeout")
        self.assertLess(shells["progress"], econ["progress"])
        self.assertLess(shells["progress"], one_unit["progress"])
        self.assertLess(one_unit["progress"], squad["progress"])
        self.assertLess(squad["progress"], outer_dmg["progress"])
        self.assertLess(outer_dmg["progress"], core_dmg["progress"])
        self.assertEqual(core_dmg["enemy_core_damage"], 0.5)
        self.assertEqual(core_dmg["outcome"], "timeout")

    def test_parallel_compare_preserves_order_and_aborts_on_candidate_error(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            cand = store.version({"player.py": "pass", "build.sh": "true"})
            seen = []
            lock = threading.Lock()

            def fake_play(files, alias, seconds, purpose, model, abort=None):
                is_cand = source_id(files) == cand
                time.sleep(0.01)
                with lock:
                    idx = len(seen)
                    seen.append((alias, is_cand))
                return dict(result(alias, progress=5 if is_cand else 1), id=f"m{idx}", seconds=seconds, purpose=purpose)

            with patch("lab.training.play", fake_play), redirect_stdout(io.StringIO()):
                verdict, info = compare(store, None, 1, (store.seed, cand), ("A", "B"), 60, 2, "comparison", jobs=3)
            self.assertEqual(verdict, 1)
            self.assertEqual(info["incumbent"]["games"], 4)
            self.assertEqual(info["candidate"]["games"], 4)
            self.assertEqual(len(info["matches"][0]), 4)
            self.assertEqual(len(info["matches"][1]), 4)

            aborted = threading.Event()
            started = []
            def crashing_play(files, alias, seconds, purpose, model, abort=None):
                with lock:
                    started.append(alias)
                if source_id(files) == cand:
                    time.sleep(0.03)
                    raise CandidateMatchError("bad-1", "boom")
                if abort is not None and abort.wait(0.5):
                    aborted.set()
                    raise LabError("evaluation aborted")
                return dict(result(alias, progress=1), id="ok", seconds=seconds, purpose=purpose)

            with patch("lab.training.play", crashing_play), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateMatchError):
                    compare(store, None, 1, (store.seed, cand), ("A", "B"), 60, 2, "comparison", jobs=3)
            self.assertTrue(aborted.is_set())
            self.assertLess(len(started), 8)

    def test_prune_matches_keeps_metadata_and_recent_logs(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.arena.DATA", Path(temp)):
            root = Path(temp) / "matches"
            for name in ("20260101T000001-aaaaaaaa", "20260101T000002-bbbbbbbb", "20260101T000003-cccccccc"):
                d = root / name
                d.mkdir(parents=True)
                for fn in ("result.json", "meta.json", "samples.json", "events.jsonl", "trace.jsonl", "server.log"):
                    (d / fn).write_text("{}\n")
            removed = prune_matches(keep=2)
            self.assertEqual(removed, 3)
            old = root / "20260101T000001-aaaaaaaa"
            self.assertTrue((old / "result.json").is_file())
            self.assertTrue((old / "samples.json").is_file())
            self.assertFalse((old / "events.jsonl").exists())
            self.assertTrue((root / "20260101T000003-cccccccc" / "events.jsonl").is_file())


class DeveloperTests(unittest.TestCase):
    def test_failed_practice_returns_own_observations_and_stderr(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.training.DATA", Path(temp)):
            match = Path(temp) / "matches" / "example"
            match.mkdir(parents=True)
            (match / "player.log").write_text("own diagnostic")
            (match / "observations.jsonl").write_text('{"op":"self"}\n')
            (match / "trace.jsonl").write_text('{"t":1.2,"request":{"op":"build","x":1,"y":1},"reply":{"error":"invalid placement"}}\n')
            dev, ids = Mock(), []
            dev.snapshot.return_value = {"player.py": "pass", "build.sh": "true"}
            with patch("lab.training.play", side_effect=CandidateMatchError("example", "exited early")):
                store = Mock()
                store.version.return_value = "practice-version"
                response = practice(dev, None, "A", 10, ids, store)
            self.assertEqual(ids, ["example"])
            self.assertEqual(response["version"], "practice-version")
            self.assertEqual(response["report"], {"error": "exited early"})
            self.assertEqual(response["stderr_tail"], "own diagnostic")
            self.assertNotIn("stderr_truncated", response)
            self.assertEqual(response["failed_actions"][0]["error"], "invalid placement")
            received = {args[0][-1]: args[1] for args, _ in dev.exec.call_args_list}
            self.assertEqual(received[response["player.log"]], "own diagnostic")
            self.assertEqual(received[response["observations.jsonl"]], '{"op":"self"}\n')

    def test_practice_preserves_single_line_player_log_over_cap(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.training.DATA", Path(temp)):
            match = Path(temp) / "matches" / "longlog"
            match.mkdir(parents=True)
            body = "A" * 270000 + "TAIL_END\n"
            (match / "player.log").write_text(body)
            dev, ids = Mock(), []
            dev.snapshot.return_value = {"player.py": "pass", "build.sh": "true"}
            report = {"id": "longlog", "outcome": "timeout", "progress": 0.0}
            with patch("lab.training.play", return_value=report):
                store = Mock()
                store.version.return_value = "v1"
                response = practice(dev, None, "A", 10, ids, store)
            self.assertIn("TAIL_END", response.get("stderr_tail", ""))
            self.assertIn("/tmp/last-player.log", response.get("stderr_truncated", ""))
            self.assertIn("player.log", response.get("truncated_logs", {}))
            received = {args[0][-1]: args[1] for args, _ in dev.exec.call_args_list}
            self.assertEqual(len(received[response["player.log"]]), 256000)
            self.assertTrue(received[response["player.log"]].endswith("TAIL_END\n"))

    def test_develop_history_files_warnings_duplicate_practice_and_failed_fallback(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            prior_files = {"build.sh": "true\n", "player.py": "pass\n", "economy.py": "x = 1\n"}
            prior_ver = store.version(prior_files)
            r1, parent = store.begin("standard")
            store.stage(r1, prior_ver, {})
            store.finish(r1, "rejected", {"reason": "no improvement"})

            r2, _ = store.begin("standard")
            seed_build = store.files(parent)["build.sh"]
            good_files = {"build.sh": seed_build, "player.py": "# good\n"}
            bad_files = {"build.sh": seed_build, "player.py": "# broken\n"}
            state = {"files": dict(store.files(parent))}
            seen_messages = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    self._files = dict(files)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            calls = iter([
                {"tool_calls": [{"id": "c1", "function": {"name": "write", "arguments": json.dumps({"path": "player.py", "content": good_files["player.py"]})}}]},
                {"tool_calls": [{"id": "c2", "function": {"name": "practice", "arguments": json.dumps({"arena": "A", "seconds": 10})}}]},
                {"tool_calls": [{"id": "c3", "function": {"name": "practice", "arguments": json.dumps({"arena": "A", "seconds": 10})}}]},
                {"tool_calls": [{"id": "c4", "function": {"name": "write", "arguments": json.dumps({"path": "player.py", "content": bad_files["player.py"]})}}]},
                {"tool_calls": [{"id": "c5", "function": {"name": "practice", "arguments": json.dumps({"arena": "A", "seconds": 10})}}]},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen_messages.append([dict(m) for m in messages])
                    return next(calls)

            def fake_workspace_call(dev, call):
                if call["tool"] == "write":
                    state["files"][call["path"]] = call["content"]
                    return "saved " + call["path"]
                return "ok"

            def fake_practice(dev, model, arena, duration, practices, st):
                snap = dev.snapshot()
                ver = st.version(snap)
                practices.append("m-" + ver[:6])
                if snap["player.py"] == bad_files["player.py"]:
                    return {"report": {"error": "crashed"}, "version": ver}
                return {"report": {"outcome": "timeout", "progress": 1.0}, "version": ver}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_workspace_call), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, draft = develop(store, FakeModel(), r2, "standard", parent, "ctx", max_steps=5)

            init_payload = json.loads(seen_messages[0][1]["content"])
            self.assertEqual(init_payload["recent_experiments"][0]["files"], ["build.sh", "economy.py", "player.py"])
            dup_feedback = json.loads(seen_messages[3][-1]["content"])
            self.assertIn("identical source already practiced", dup_feedback["result"].get("note", ""))
            self.assertIn("warning", dup_feedback)
            self.assertEqual(files, good_files)
            self.assertIn("last passing practice", draft["submission"])

    def test_noop_write_edit_and_repeated_call_guard(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            w1 = subprocess.run([sys.executable, "-c", WRITE_SCRIPT, "player.py"], cwd=temp, input="print(1)\n", capture_output=True, text=True)
            self.assertEqual(w1.returncode, 0)
            self.assertEqual(w1.stdout.strip(), "saved player.py")
            w2 = subprocess.run([sys.executable, "-c", WRITE_SCRIPT, "player.py"], cwd=temp, input="print(1)\n", capture_output=True, text=True)
            self.assertEqual(w2.returncode, 0)
            self.assertTrue(w2.stdout.strip().startswith("unchanged player.py"))

            noop_edit = subprocess.run(
                [sys.executable, "-c", EDIT_SCRIPT], cwd=temp,
                input=json.dumps({"path": "player.py", "old": "print(1)", "new": "print(1)"}),
                capture_output=True, text=True,
            )
            self.assertNotEqual(noop_edit.returncode, 0)
            self.assertIn("identical", noop_edit.stderr)

        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            parent_files = dict(store.files(parent))
            state = {"files": dict(parent_files)}
            seen_messages = []
            ws_calls = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    self._files = dict(files)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            same_write = {"tool_calls": [{"id": "w", "function": {"name": "write", "arguments": json.dumps({"path": "player.py", "content": parent_files["player.py"]})}}]}
            changed_write = {"tool_calls": [{"id": "w4", "function": {"name": "write", "arguments": json.dumps({"path": "player.py", "content": "# updated\n"})}}]}
            submit_call = {"tool_calls": [{"id": "s1", "function": {"name": "submit", "arguments": json.dumps({"hypothesis": "h", "change": "c", "expected": "e"})}}]}
            submit_call2 = {"tool_calls": [{"id": "s2", "function": {"name": "submit", "arguments": json.dumps({"hypothesis": "h", "change": "c", "expected": "e"})}}]}
            calls = iter([
                same_write,
                {**same_write, "tool_calls": [{**same_write["tool_calls"][0], "id": "w2"}]},
                {**same_write, "tool_calls": [{**same_write["tool_calls"][0], "id": "w3"}]},
                changed_write,
                submit_call,
                submit_call2,
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen_messages.append([dict(m) for m in messages])
                    return next(calls)

            def fake_workspace_call(dev, call):
                ws_calls.append(call["tool"])
                path = call["path"]
                if state["files"].get(path) == call["content"]:
                    return f"unchanged {path} (file already has identical content)"
                state["files"][path] = call["content"]
                return "saved " + path

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_workspace_call), \
                 redirect_stdout(io.StringIO()):
                files, draft = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=10)

            self.assertEqual(files["player.py"], "# updated\n")
            self.assertEqual(draft["hypothesis"], "h")
            # 3rd identical write was blocked before workspace_call ran, so only 3 workspace_calls occurred (w1, w2, w4).
            self.assertEqual(len(ws_calls), 3)
            fb1 = json.loads(seen_messages[1][-1]["content"])
            self.assertIn("write made no change", fb1.get("warning", ""))
            fb2 = json.loads(seen_messages[2][-1]["content"])
            self.assertIn("Repeated identical write call (2x in a row)", fb2.get("warning", ""))
            fb3 = json.loads(seen_messages[3][-1]["content"])
            self.assertIn("blocked repeated identical write call (3x in a row)", fb3["result"]["error"])

    def test_failing_repeat_calls_periodic_loops_and_duplicate_failed_practice_guard(self):
        # Pure cycle detector checks (periods 1, 2, 3 and None parse-error isolation).
        self.assertIsNone(_detect_repeat_cycle([], "A"))
        self.assertEqual(_detect_repeat_cycle(["A"], "A"), ("warn", 1, 2))
        self.assertEqual(_detect_repeat_cycle(["A", "A"], "A"), ("block", 1, 3))
        self.assertEqual(_detect_repeat_cycle(["A", "B", "A"], "B"), ("warn", 2, 2))
        self.assertEqual(_detect_repeat_cycle(["A", "B", "A", "B"], "A"), ("block", 2, 3))
        self.assertEqual(_detect_repeat_cycle(["A", "B", "A", "B", "A"], "B"), ("block", 2, 3))
        self.assertEqual(_detect_repeat_cycle(["A", "B", "C", "A", "B"], "C"), ("warn", 3, 2))
        self.assertEqual(_detect_repeat_cycle(["A", "B", "C", "A", "B", "C"], "A"), ("block", 3, 3))
        self.assertIsNone(_detect_repeat_cycle(["A", None, "A", None], "A"))

        # End-to-end develop(): repeated failing shell calls are NOT reset by CandidateError,
        # duplicate failed practice on unchanged source is blocked without running practice(),
        # alternating 2-step shell+practice loops are blocked, and repeated failed practices warn.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen_messages = []
            ws_calls = []
            practice_calls = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    self._files = dict(files)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            bad_shell = {"command": "python3 -c 'raise ValueError(1)'"}
            probe_shell = {"command": "echo probe"}
            calls = iter([
                # 1-3: repeated identical failing shell calls (3rd must be blocked before workspace_call)
                tc("c1", "shell", bad_shell),
                tc("c2", "shell", bad_shell),
                tc("c3", "shell", bad_shell),
                # 4-8: alternating 2-step loop (probe_shell -> practice A) where practice fails;
                # step 6 (2nd practice on same failed version) must be blocked by duplicate-failed-practice guard,
                # and step 7 (probe_shell, 5th element of [S, P, S, P, S]) must be blocked by 2-step cycle guard!
                tc("c4", "shell", probe_shell),
                tc("c5", "practice", {"arena": "A", "seconds": 10}),
                tc("c6", "shell", probe_shell),
                tc("c7", "practice", {"arena": "A", "seconds": 10}),
                tc("c8", "shell", probe_shell),
                # 9-12: 2 more distinct failing practices (total 3 consecutive failing practices) -> stop-probing warning
                tc("c9", "write", {"path": "player.py", "content": "# probe 2\n"}),
                tc("c10", "practice", {"arena": "A", "seconds": 10}),
                tc("c11", "write", {"path": "player.py", "content": "# probe 3\n"}),
                tc("c12", "practice", {"arena": "A", "seconds": 10}),
                # 13-15: fix policy and submit (first submit hits unverified soft guard; 2nd confirms)
                tc("c13", "write", {"path": "player.py", "content": "# working policy\n"}),
                tc("c14", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                tc("c15", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen_messages.append([dict(m) for m in messages])
                    return next(calls)

            def fake_workspace_call(dev, call):
                ws_calls.append(call)
                if call["tool"] == "shell" and "raise ValueError" in call["command"]:
                    raise CandidateError("exit 1: ValueError")
                if call["tool"] == "write":
                    state["files"][call["path"]] = call["content"]
                    return "saved " + call["path"]
                return "ok\n"

            def fake_practice(dev, model, arena, duration, practices, st):
                snap = dev.snapshot()
                ver = st.version(snap)
                practice_calls.append((ver, arena))
                practices.append("m-" + ver[:6])
                return {"report": {"error": "player protocol failed: exit=0"}, "version": ver}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_workspace_call), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, draft = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=16)

            self.assertEqual(files["player.py"], "# working policy\n")
            self.assertEqual(draft["hypothesis"], "h")
            # bad_shell only ran once (c1); c2 (2x) and c3 (3x) were both blocked before workspace_call.
            bad_runs = [c for c in ws_calls if c == {"tool": "shell", **bad_shell}]
            self.assertEqual(len(bad_runs), 1)
            # probe_shell only ran twice (c4, c6); c8 was blocked by period-2 cycle guard.
            probe_runs = [c for c in ws_calls if c == {"tool": "shell", **probe_shell}]
            self.assertEqual(len(probe_runs), 2)
            # c7 (duplicate failed practice on unchanged source) did NOT invoke fake_practice!
            self.assertEqual(len(practice_calls), 3)

            fb2 = json.loads(seen_messages[2][-1]["content"])
            self.assertIn("blocked repeated identical shell call (2x in a row)", fb2["result"]["error"])
            self.assertNotIn("Repeated identical shell call", fb2.get("warning", ""))
            fb3 = json.loads(seen_messages[3][-1]["content"])
            self.assertIn("blocked repeated identical shell call (3x in a row)", fb3["result"]["error"])
            fb7 = json.loads(seen_messages[7][-1]["content"])
            self.assertIn("blocked duplicate practice", fb7["result"]["error"])
            self.assertIn("Repeated identical 2-step tool-call loop", fb7.get("warning", ""))
            fb8 = json.loads(seen_messages[8][-1]["content"])
            self.assertIn("blocked repeated 2-step tool-call loop", fb8["result"]["error"])
            fb12 = json.loads(seen_messages[12][-1]["content"])
            self.assertIn("Multiple practice runs failed with player errors", fb12.get("warning", ""))

    def test_import_check_catches_missing_module_without_executing_player(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "economy.py").write_text("raise RuntimeError('must not execute')\n")
            (p / "player.py").write_text("raise RuntimeError('must not execute')\nimport economy\nimport missing_mod_xyz\n")
            bad = subprocess.run([sys.executable, "-c", IMPORT_CHECK], cwd=temp, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("missing_mod_xyz", bad.stderr)
            self.assertNotIn("must not execute", bad.stderr)

            (p / "player.py").write_text("import economy\ntry:\n    import optional_missing\nexcept ImportError:\n    pass\n")
            ok = subprocess.run([sys.executable, "-c", IMPORT_CHECK], cwd=temp, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)

            (p / "player.py").write_text("import sys\nsys.path.insert(0, 'extra')\nimport dynamic_mod\n")
            dyn = subprocess.run([sys.executable, "-c", IMPORT_CHECK], cwd=temp, capture_output=True, text=True)
            self.assertEqual(dyn.returncode, 0, dyn.stderr)

    def test_compact_history_and_model_proxy(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "init"}]
        for i in range(14):
            msgs.append({"role": "assistant", "content": f"step {i}"})
            msgs.append({"role": "tool", "content": "x" * 6000})
        compact_history(msgs, keep_recent=4, budget=20000)
        self.assertIn("compacted", msgs[3]["content"])
        self.assertEqual(len(msgs[-1]["content"]), 6000)

        # Tool-call arguments also count toward the compaction budget and older large write/edit/shell calls are compacted to valid JSON.
        tc_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "init"}]
        for i in range(6):
            tc_msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {
                    "name": "write",
                    "arguments": json.dumps({"path": f"m{i}.py", "content": "a" * 4000}),
                }}
            ]})
            tc_msgs.append({"role": "tool", "content": "b" * 1500})
        compact_history(tc_msgs, keep_recent=4, budget=20000)
        self.assertIn("compacted", tc_msgs[3]["content"])
        old_args = json.loads(tc_msgs[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(old_args["path"], "m0.py")
        self.assertIn("older write (4000 chars) compacted", old_args["content"])
        recent_args = json.loads(tc_msgs[-2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(len(recent_args["content"]), 4000)

        with tempfile.TemporaryDirectory() as temp, patch("lab.model.ROOT", Path(temp)):
            (Path(temp) / "lab.local.json").write_text(json.dumps({
                "api_key": "k", "endpoint": "https://example.invalid/v1", "model": "m",
                "proxy": "http://127.0.0.1:7890",
            }))
            with patch.dict(os.environ, {}, clear=True):
                m = Model()
            self.assertEqual(m.proxy, "http://127.0.0.1:7890")
            self.assertIsNotNone(m.opener)

            replies = iter([
                {"choices": [{"message": {"role": "assistant", "content": ""}}], "usage": {"prompt_tokens": 10, "completion_tokens": 0}},
                {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
            ])
            with patch("lab.model.post", side_effect=lambda *a, **kw: next(replies)), patch("lab.model.time.sleep"):
                msg = m.completion([{"role": "user", "content": "hi"}])
            self.assertEqual(msg["content"], "ok")
            self.assertEqual(m.calls, 2)

            empty = {"choices": [{"message": {"role": "assistant", "content": ""}}], "usage": {"prompt_tokens": 5, "completion_tokens": 0}}
            with patch("lab.model.post", return_value=empty), patch("lab.model.time.sleep"):
                msg = m.completion([{"role": "user", "content": "hi"}])
            self.assertEqual(msg["content"], "")
            self.assertEqual(m.calls, 5)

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

    def test_workspace_rejects_compaction_placeholders_and_probe_only_diffs(self):
        dev = Mock()
        for placeholder in (
            "[older write (1336 chars) compacted; use read if needed]",
            "prefix [older edit new (900 chars) compacted]",
        ):
            with self.assertRaises(ValueError):
                workspace_call(dev, {"tool": "write", "path": "tools/combat.py", "content": placeholder})
            with self.assertRaises(ValueError):
                workspace_call(dev, {"tool": "edit", "path": "tools/combat.py", "old": "x", "new": placeholder})
            with self.assertRaises(ValueError):
                workspace_call(dev, {"tool": "edit", "path": "tools/combat.py", "old": placeholder, "new": "x"})
        dev.exec.assert_not_called()

        parent = {"build.sh": "true\n", "player.py": "print(1)\n"}
        self.assertFalse(_has_meaningful_change(dict(parent), parent))
        self.assertFalse(_has_meaningful_change({**parent, "probe/probe.py": "print('dump')\n"}, parent))
        self.assertTrue(_has_meaningful_change({**parent, "tools/combat.py": "x = 1\n"}, parent))
        self.assertTrue(_has_meaningful_change(
            {"build.sh": "true\n", "player.py": "import probe\n", "probe/probe.py": "x = 1\n"},
            {"build.sh": "true\n", "player.py": "import probe\n"},
        ))

        truncated = json.loads(bounded_record({"op": "area", "x": 1, "y": 2, "radius": 12}, {"tiles": "x" * 10000}, 12.34))
        self.assertTrue(truncated["truncated"])
        self.assertEqual(truncated["op"], "area")
        self.assertEqual(truncated["request"], {"op": "area", "x": 1, "y": 2, "radius": 12})

        full_obs = json.loads(bounded_record({"op": "area", "x": 1, "y": 2, "radius": 12}, {"tiles": "x" * 60000}, 12.34, limit=96_000))
        self.assertNotIn("truncated", full_obs)
        self.assertEqual(len(full_obs["reply"]["tiles"]), 60000)

    def test_previous_feedback_compacts_history_and_deduplicates_pairs(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            v1 = store.version({"build.sh": "true\n", "player.py": "pass\n"})
            matches_dir = Path(temp) / "matches"
            def write_match(mid, arena, purpose, prog, gains, errs=None, ver=None):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rec = {
                    "arena": arena, "purpose": purpose, "outcome": "timeout", "progress": prog,
                    "enemy_core_damage": 0.0, "enemy_base_damage": 0.0, "wave": 1, "duration": 480.0,
                    "gains": gains, "requests": {"self": 800, "area": 40}, "action_errors": errs or [],
                }
                if ver:
                    rec["version"] = ver
                (d / "result.json").write_text(json.dumps(rec))

            gains = {"drills": 8, "smelters": 1, "factories": 0, "units": 0, "silicon": 0, "copper": 100}
            for idx in (1, 2):
                write_match(f"oldA{idx}", "A", "comparison", 4.0, gains, [["err", 2]])
                write_match(f"newA{idx}", "A", "comparison", 4.0, gains, [["e1", 1], ["e2", 1], ["e3", 1]])
            write_match("oldB1", "B", "comparison", 3.0, gains)
            write_match("newB1", "B", "comparison", 3.5, {**gains, "units": 2})
            for idx in (1, 2, 3):
                write_match(f"p{idx}", "A", "practice", 1.0, gains, ver=v1)

            detail = {
                "hypothesis": "H" * 600, "change": "C" * 600, "expected": "E" * 600,
                "training": {
                    "incumbent": {"games": 3, "mean_progress": 3.667},
                    "candidate": {"games": 3, "mean_progress": 3.833},
                    "matches": (["oldA1", "oldA2", "oldB1"], ["newA1", "newA2", "newB1"]),
                },
                "practices": ["p1", "p2", "p3"],
            }
            allowed = set()
            fb = previous_feedback(detail, allowed, store)
            self.assertEqual(len(fb["hypothesis"]), 320)
            self.assertEqual(len(fb["training"]["pairs"]), 2)  # duplicate A pair collapsed; B kept
            pair_a = fb["training"]["pairs"][0]
            self.assertNotIn("requests", pair_a["candidate"])
            self.assertNotIn("action_errors", pair_a["incumbent"])
            self.assertEqual(len(pair_a["candidate"]["action_errors"]), 2)
            self.assertEqual(pair_a["candidate"]["gains"], {"drills": 8, "smelters": 1, "copper": 100})
            self.assertEqual(len(fb["recent_practice"]), 2)
            self.assertIn(v1, allowed)

    def test_stuck_repeat_loop_aborts_early_and_rejects_zero_action_probes(self):
        # Case 1: stuck loop with only a zero-action probe -> aborts at 6 consecutive blocks and raises CandidateError.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            model_calls = 0

            class FakeWorker:
                def __init__(self, files, **kw):
                    self._files = dict(files)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            script = [
                tc("c1", "write", {"path": "player.py", "content": "# read-only probe\n"}),
                tc("c2", "practice", {"arena": "A", "seconds": 15}),
            ] + [tc(f"r{k}", "shell", {"command": "echo stuck"}) for k in range(15)]

            class FakeModel:
                def completion(self, messages, tools=None):
                    nonlocal model_calls
                    reply = script[model_calls]
                    model_calls += 1
                    return reply

            def fake_ws(dev, call):
                if call["tool"] == "write":
                    state["files"][call["path"]] = call["content"]
                    return "saved " + call["path"]
                return "stuck\n"

            def fake_zero_action_practice(dev, model, arena, duration, practices, st):
                snap = dev.snapshot()
                ver = st.version(snap)
                practices.append("m-probe")
                return {"report": {"outcome": "timeout", "progress": 1.0, "requests": {"catalog": 1, "self": 1}}, "version": ver}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_zero_action_practice), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx:
                    develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=17)
            self.assertIn("stuck in repeated blocked tool-call loop", str(ctx.exception))
            # 2 initial + 1 unblocked shell + 6 blocked repeats = 9 calls (aborted 8 steps early!)
            self.assertEqual(model_calls, 9)

        # Case 2: stuck loop AFTER a passing playable policy -> aborts early and falls back to last_good_files.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r2, parent = store.begin("standard")
            seed_build = store.files(parent)["build.sh"]
            good_files = {"build.sh": seed_build, "player.py": "# real policy\n"}
            state = {"files": dict(store.files(parent))}
            model_calls = 0

            class FakeWorker2:
                def __init__(self, files, **kw):
                    self._files = dict(files)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            script = [
                tc("c1", "write", {"path": "player.py", "content": good_files["player.py"]}),
                tc("c2", "practice", {"arena": "A", "seconds": 60}),
                tc("c3", "write", {"path": "player.py", "content": "# broken tmp\n"}),
            ] + [tc(f"r{k}", "shell", {"command": "echo stuck"}) for k in range(15)]

            class FakeModel2:
                def completion(self, messages, tools=None):
                    nonlocal model_calls
                    reply = script[model_calls]
                    model_calls += 1
                    return reply

            def fake_ws2(dev, call):
                if call["tool"] == "write":
                    state["files"][call["path"]] = call["content"]
                    return "saved " + call["path"]
                return "stuck\n"

            def fake_playable_practice(dev, model, arena, duration, practices, st):
                snap = dev.snapshot()
                ver = st.version(snap)
                practices.append("m-good")
                return {"report": {"outcome": "timeout", "progress": 3.0, "requests": {"self": 10, "build": 5}}, "version": ver}

            with patch("lab.training.Worker", FakeWorker2), patch("lab.training.workspace_call", fake_ws2), \
                 patch("lab.training.practice", fake_playable_practice), redirect_stdout(io.StringIO()):
                files, draft = develop(store, FakeModel2(), r2, "standard", parent, "ctx", max_steps=18)
            self.assertEqual(files, good_files)
            self.assertIn("aborted stuck repeat loop", draft["submission"])
            self.assertEqual(model_calls, 10)

    def test_parametric_shell_loop_guard_large_observations_and_interrupted_history_filter(self):
        self.assertEqual(_shell_template({"tool": "shell", "command": "print(s[0:400])"}), "print(s[<N>:<N>])")
        self.assertEqual(_shell_template({"tool": "shell", "command": "print(s[0:20])"}), "print(s[<N>:<N>])")
        self.assertIsNone(_shell_template({"tool": "read", "path": "player.py"}))

        # Large (>48 KB) observations.jsonl line is copied intact by practice().
        with tempfile.TemporaryDirectory() as temp, patch("lab.training.DATA", Path(temp)):
            match = Path(temp) / "matches" / "bigobs"
            match.mkdir(parents=True)
            obs_line = bounded_record({"op": "area", "x": 10, "y": 20, "radius": 12}, {"tiles": "z" * 60000}, 5.0, limit=96_000) + "\n"
            (match / "observations.jsonl").write_text(obs_line)
            dev, ids = Mock(), []
            dev.snapshot.return_value = {"player.py": "pass", "build.sh": "true"}
            report = {"id": "bigobs", "outcome": "timeout", "progress": 0.0}
            with patch("lab.training.play", return_value=report):
                store = Mock()
                store.version.return_value = "v-obs"
                response = practice(dev, None, "A", 10, ids, store)
            received = {args[0][-1]: args[1] for args, _ in dev.exec.call_args_list}
            parsed_obs = json.loads(received[response["observations.jsonl"]])
            self.assertEqual(len(parsed_obs["reply"]["tiles"]), 60000)

        # Interrupted rounds without candidates are filtered out of recent_experiments, and parametric shell loops warn at 4x, block at 5x, abort after 6 blocks.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r_good, parent = store.begin("standard")
            cand = store.version({"build.sh": "true\n", "player.py": "# cand\n"})
            store.stage(r_good, cand, {})
            store.finish(r_good, "rejected", {"reason": "tied"})
            for _ in range(3):
                r_int, _ = store.begin("standard")
                store.finish(r_int, "interrupted", {"reason": "model connection failed (URLError)"})
            r_cur, _ = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen_messages = []
            ws_calls = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            script = [
                {"tool_calls": [{"id": f"p{k}", "function": {
                    "name": "shell",
                    "arguments": json.dumps({"command": f"python3 -c 'print(s[0:{1000 - k * 50}])'"}),
                }}]}
                for k in range(15)
            ]
            idx = 0

            class FakeModel:
                def completion(self, messages, tools=None):
                    nonlocal idx
                    seen_messages.append([dict(m) for m in messages])
                    reply = script[idx]
                    idx += 1
                    return reply

            def fake_ws(dev, call):
                ws_calls.append(call)
                return "slice\n"

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx:
                    develop(store, FakeModel(), r_cur, "standard", parent, "ctx", max_steps=15)

            self.assertIn("stuck in repeated blocked tool-call loop", str(ctx.exception))
            init_payload = json.loads(seen_messages[0][1]["content"])
            self.assertEqual([e["candidate"] for e in init_payload["recent_experiments"]], [cand])
            # 4 allowed parametric shell calls + 6 blocked calls = 10 calls total (only 4 reached workspace_call).
            self.assertEqual(len(ws_calls), 4)
            self.assertEqual(idx, 10)
            fb4 = json.loads(seen_messages[4][-1]["content"])
            self.assertIn("4 consecutive nearly-identical shell commands", fb4.get("warning", ""))
            fb5 = json.loads(seen_messages[5][-1]["content"])
            self.assertIn("blocked repetitive shell loop", fb5["result"]["error"])

    def test_model_completion_retries_transient_urlerror_beyond_five_attempts(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.model.ROOT", Path(temp)):
            (Path(temp) / "lab.local.json").write_text(json.dumps({
                "api_key": "k", "endpoint": "https://example.invalid/v1", "model": "m",
            }))
            with patch.dict(os.environ, {}, clear=True):
                m = Model()

            attempts = {"n": 0}
            def flaky_post(*args, **kwargs):
                attempts["n"] += 1
                if attempts["n"] <= 6:
                    raise urllib.error.URLError(ConnectionRefusedError("refused"))
                return {"choices": [{"message": {"role": "assistant", "content": "recovered"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

            with patch("lab.model.post", side_effect=flaky_post), patch("lab.model.time.sleep") as sleep_mock:
                msg = m.completion([{"role": "user", "content": "hi"}])
            self.assertEqual(msg["content"], "recovered")
            self.assertEqual(attempts["n"], 7)
            self.assertEqual(sleep_mock.call_count, 6)

            with patch("lab.model.post", side_effect=urllib.error.URLError(ConnectionRefusedError("down"))), \
                 patch("lab.model.time.sleep") as sleep_mock2:
                with self.assertRaises(LabError) as ctx:
                    m.completion([{"role": "user", "content": "hi"}])
            self.assertEqual(str(ctx.exception), "model connection failed (URLError: ConnectionRefusedError)")
            self.assertEqual(sleep_mock2.call_count, 9)

    def test_incumbent_baseline_compact_history_and_candidate_less_rejection_filter(self):
        self.assertIn("progress =", SYSTEM)
        self.assertIn("missing_milestones", SYSTEM)
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, purpose, prog, gains, ver=None, core_dmg=0.0, base_dmg=0.0):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rec = {
                    "arena": arena, "purpose": purpose, "outcome": "timeout", "progress": prog,
                    "enemy_core_damage": core_dmg, "enemy_base_damage": base_dmg, "wave": 1, "duration": 480.0,
                    "gains": gains, "requests": {"self": 100}, "action_errors": [],
                }
                if ver:
                    rec["version"] = ver
                (d / "result.json").write_text(json.dumps(rec))

            # Round 1: promoted new champion (tests promoted-candidate fallback for _incumbent_baseline).
            r1, seed = store.begin("standard")
            champ = store.version({"build.sh": "true\n", "player.py": "# champ\n"})
            store.stage(r1, champ, {})
            inc_a = {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 30, "silicon": 120, "graphite": 0, "units": 0, "heavy": 0, "copper": 400}
            inc_b = {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 90, "silicon": 0, "graphite": 0, "units": 0, "heavy": 0}
            write_match("r1-oldA", "A", "comparison", 1.0, {"drills": 1})
            write_match("r1-newA", "A", "comparison", 4.0, inc_a)
            write_match("r1-oldB", "B", "comparison", 1.0, {"drills": 1})
            write_match("r1-newB", "B", "comparison", 3.0, inc_b)
            write_match("r1-valV", "V", "validation", 9.0, {"units": 5})
            store.finish(r1, "promoted", {
                "hypothesis": "promoted baseline",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 1.0},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.5},
                    "matches": (["r1-oldA", "r1-oldB"], ["r1-newA", "r1-newB", "r1-valV"]),
                },
            })

            # Immediately after promotion, baseline falls back to the promoted candidate side and excludes arena V.
            promoted_baseline = _incumbent_baseline(store.history("standard", 20), champ, exclude_round=999)
            self.assertEqual(promoted_baseline["from_round"], r1)
            self.assertEqual(promoted_baseline["mean_progress"], 3.5)
            self.assertEqual(sorted(promoted_baseline["arenas"].keys()), ["A", "B"])
            self.assertIn("silicon", promoted_baseline["arenas"]["A"]["achieved_milestones"])
            self.assertIn("silicon", promoted_baseline["arenas"]["B"]["missing_milestones"])
            self.assertIn("units", promoted_baseline["arenas"]["A"]["missing_milestones"])

            # Round 2: rejected candidate with practice version + comparison on current champion.
            r2, _ = store.begin("standard")
            cand2 = store.version({"build.sh": "true\n", "player.py": "# cand2\n"})
            prac2 = store.version({"build.sh": "true\n", "player.py": "# prac2\n"})
            write_match("r2-oldA", "A", "comparison", 4.0, inc_a)
            write_match("r2-newA", "A", "comparison", 4.0, inc_a)
            write_match("r2-oldB", "B", "comparison", 3.0, inc_b)
            write_match("r2-newB", "B", "comparison", 2.5, {"drills": 4, "factories": 1, "power_gen": 30})
            write_match("r2-p1", "A", "practice", 3.0, inc_a, ver=prac2)
            store.stage(r2, cand2, {})
            store.finish(r2, "rejected", {
                "hypothesis": "tried tweak",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.5},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.25},
                    "matches": (["r2-oldA", "r2-oldB"], ["r2-newA", "r2-newB"]),
                },
                "practices": ["r2-p1"],
            })

            # Round 3: candidate-less rejected abort (must be filtered out of recent_experiments).
            r3, _ = store.begin("standard")
            store.finish(r3, "rejected", {"reason": "development aborted: stuck loop"})

            r4, parent = store.begin("standard")
            self.assertEqual(parent, champ)
            state = {"files": dict(store.files(parent))}
            seen_messages = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            calls = iter([
                # Verify practice version from evaluated round r2 is still readable via read_version.
                {"tool_calls": [{"id": "rv1", "function": {"name": "read_version", "arguments": json.dumps({"version": prac2, "path": "player.py"})}}]},
                {"tool_calls": [{"id": "w1", "function": {"name": "write", "arguments": json.dumps({"path": "player.py", "content": "# r4\n"})}}]},
                {"tool_calls": [{"id": "s1", "function": {"name": "submit", "arguments": json.dumps({"hypothesis": "h", "change": "c", "expected": "e"})}}]},
                {"tool_calls": [{"id": "s2", "function": {"name": "submit", "arguments": json.dumps({"hypothesis": "h", "change": "c", "expected": "e"})}}]},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen_messages.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 redirect_stdout(io.StringIO()):
                files, _ = develop(store, FakeModel(), r4, "standard", parent, "ctx", max_steps=6)

            self.assertEqual(files["player.py"], "# r4\n")
            init_payload = json.loads(seen_messages[0][1]["content"])
            self.assertEqual(init_payload["eval_arenas"], ["A", "B"])
            self.assertEqual(init_payload["eval_seconds"], 480)
            self.assertEqual(init_payload["incumbent_baseline"]["from_round"], r2)
            # r3 (candidate-less abort) filtered; r2 and r1 present with round ids.
            self.assertEqual([e["round"] for e in init_payload["recent_experiments"]], [r2, r1])
            r2_entry = init_payload["recent_experiments"][0]
            self.assertNotIn("recent_practice", r2_entry)
            self.assertIn("incumbent_progress", r2_entry["training"]["pairs"][0])
            self.assertNotIn("incumbent", r2_entry["training"]["pairs"][0])
            # read_version for prac2 succeeded.
            rv_fb = json.loads(seen_messages[1][-1]["content"])
            self.assertEqual(rv_fb["result"], "# prac2\n")

    def test_game_spec_tool_and_practice_baseline_delta_warnings(self):
        # 1. Static vanilla catalog purity and query modes.
        cat = lookup_game_spec("catalog")
        self.assertIn("ground-factory", cat["blocks"])
        self.assertIn("silicon", cat["items"])
        self.assertIn("dagger", cat["units"])
        self.assertIn("units", cat["categories"])
        # Ensure zero map names leak into the static vanilla database.
        raw_cat = json.dumps(cat).lower()
        for asset, title in MAPS.values():
            self.assertNotIn(asset.lower(), raw_cat)
            self.assertNotIn(title.lower(), raw_cat)

        units_cat = lookup_game_spec("category:units")
        self.assertIn("ground-factory", units_cat["blocks"])
        self.assertLess(len(json.dumps(units_cat)), 20000)

        multi = lookup_game_spec("ground-factory, silicon-smelter, power-node, core-foundation, bogus-block")
        self.assertEqual(sorted(multi["blocks"].keys()), ["core-foundation", "ground-factory", "power-node", "silicon-smelter"])
        self.assertEqual(multi["unknown"], ["bogus-block"])
        self.assertEqual(multi["blocks"]["ground-factory"]["consumePower"], 72)
        self.assertEqual(multi["blocks"]["silicon-smelter"]["consumeItems"], {"coal": 1, "sand": 2})

        with self.assertRaises(ValueError):
            lookup_game_spec("category:nosuchcat")
        with self.assertRaises(ValueError):
            lookup_game_spec("definitely-not-a-block")

        # 2. End-to-end develop(): game_spec tool, exit=0 probe hint, baseline_delta, regression & zero-new-milestone warnings.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, prog, gains):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "outcome": "timeout", "progress": prog,
                    "enemy_core_damage": 0.0, "enemy_base_damage": 0.0, "wave": 1, "duration": 480.0,
                    "gains": gains, "requests": {"self": 100}, "action_errors": [],
                }))

            r1, parent = store.begin("standard")
            cand1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            inc_a = {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 120, "graphite": 0, "units": 0, "heavy": 0}
            inc_b = {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 80, "silicon": 0, "graphite": 0, "units": 0, "heavy": 0}
            write_match("m-oldA", "A", 4.0, inc_a)
            write_match("m-newA", "A", 4.0, inc_a)
            write_match("m-oldB", "B", 3.0, inc_b)
            write_match("m-newB", "B", 3.0, inc_b)
            store.stage(r1, cand1, {})
            store.finish(r1, "rejected", {
                "hypothesis": "prev",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.5},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.5},
                    "matches": (["m-oldA", "m-oldB"], ["m-newA", "m-newB"]),
                },
            })

            r2, _ = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen_messages = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                tc("c1", "game_spec", {"query": "ground-factory,power-node"}),
                tc("c2", "write", {"path": "player.py", "content": "# probe\n"}),
                tc("c3", "practice", {"arena": "A", "seconds": 10}),
                tc("c4", "write", {"path": "player.py", "content": "# mod1\n"}),
                tc("c5", "practice", {"arena": "A", "seconds": 150}),
                tc("c6", "write", {"path": "player.py", "content": "# mod2\n"}),
                tc("c7", "practice", {"arena": "B", "seconds": 200}),
                tc("c8", "write", {"path": "player.py", "content": "# mod3\n"}),
                tc("c9", "practice", {"arena": "B", "seconds": 200}),
                tc("c10", "practice", {"arena": "A", "seconds": 200}),
                tc("c11", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])

            practice_replies = iter([
                {"report": {"error": "player protocol failed: process closed stdout, exit=0"}},
                {"report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 6, "smelters": 1, "power_gen": 29, "silicon": 1}, "requests": {"self": 10, "build": 5}}},
                {"report": {"outcome": "timeout", "progress": 2.5, "gains": {"drills": 4, "smelters": 0, "factories": 1, "power_gen": 90}, "requests": {"self": 10, "build": 5}}},
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 90, "silicon": 50}, "requests": {"self": 10, "build": 5}}},
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 120}, "requests": {"self": 10, "build": 5}}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen_messages.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_practice(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(practice_replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, _ = develop(store, FakeModel(), r2, "standard", parent, "ctx", max_steps=20)

            self.assertEqual(files["player.py"], "# mod3\n")
            fb_spec = json.loads(seen_messages[1][-1]["content"])
            self.assertIn("ground-factory", fb_spec["result"]["blocks"])
            fb_exit0 = json.loads(seen_messages[3][-1]["content"])
            self.assertIn("use game_spec", fb_exit0.get("warning", ""))
            # c5 (1st modified 150s practice on A): baseline_delta present, no zero-gain warning yet (only 1st).
            fb_p1 = json.loads(seen_messages[5][-1]["content"])
            self.assertEqual(fb_p1["result"]["baseline_delta"]["new_milestones"], [])
            self.assertEqual(fb_p1["result"]["baseline_delta"]["incumbent_not_seen"], ["factories"])
            self.assertNotIn("warning", fb_p1)
            # c7 (2nd modified practice, 200s on B with smelters=0): BOTH regression warning and 2x zero-new-milestone warning!
            fb_p2 = json.loads(seen_messages[7][-1]["content"])
            self.assertEqual(fb_p2["result"]["baseline_delta"]["incumbent_not_seen"], ["smelters"])
            self.assertIn("did not achieve incumbent milestone(s) ['smelters']", fb_p2.get("warning", ""))
            self.assertIn("2 modified practices unlocked 0 new milestones", fb_p2.get("warning", ""))
            # c9 (unlocked silicon on B): clean, no regression or zero-new-milestone warning!
            fb_p3 = json.loads(seen_messages[9][-1]["content"])
            self.assertEqual(fb_p3["result"]["baseline_delta"]["new_milestones"], ["silicon"])
            self.assertEqual(fb_p3["result"]["baseline_delta"]["incumbent_not_seen"], [])
            self.assertNotIn("warning", fb_p3)


class ObservationBufferTests(unittest.TestCase):
    def test_per_op_retention_prevents_self_spam_evicting_building_and_area(self):
        buf = ObservationBuffer()
        # t=0: initial self, initial area, and two distinct building() inspections in the same tick.
        self.assertTrue(buf.record({"op": "self"}, {"t": 0}, now=0.0, elapsed=0.0))
        self.assertTrue(buf.record({"op": "area", "x": 10, "y": 10, "radius": 12}, {"tiles": [0]}, now=0.1, elapsed=0.1))
        self.assertTrue(buf.record({"op": "building", "x": 66, "y": 25}, {"block": "silicon-smelter"}, now=0.2, elapsed=0.2))
        self.assertTrue(buf.record({"op": "building", "x": 71, "y": 23}, {"block": "ground-factory"}, now=0.23, elapsed=0.23))
        # Same building within 0.5s is throttled.
        self.assertFalse(buf.record({"op": "building", "x": 71, "y": 23}, {"block": "ground-factory"}, now=0.3, elapsed=0.3))
        # Heavy self polling (every 0.5s for 120s) + periodic area scans (every 8s).
        for step in range(1, 241):
            t = step * 0.5
            buf.record({"op": "self"}, {"step": step}, now=t, elapsed=t)
            if step % 16 == 0:
                buf.record({"op": "area", "x": 10, "y": 10, "radius": 12}, {"scan": step}, now=t, elapsed=t)

        entries = [json.loads(line) for line in buf.lines()]
        # Chronological order preserved.
        times = [e["t"] for e in entries]
        self.assertEqual(times, sorted(times))
        # Both t=0.2 / t=0.23 building inspections survived 120s of self polling!
        blds = [e for e in entries if e["request"]["op"] == "building"]
        self.assertEqual([(e["request"]["x"], e["request"]["y"]) for e in blds], [(66, 25), (71, 23)])
        # Area keeps initial (t=0.1) + last 3 scans = 4 total.
        areas = [e for e in entries if e["request"]["op"] == "area"]
        self.assertEqual(len(areas), 4)
        self.assertEqual(areas[0]["t"], 0.1)
        self.assertEqual(areas[-1]["t"], 120.0)
        # Self keeps initial (t=0.0) + periodic 20s mid-match checkpoints (20,40,60,80) + last 16 (2.0s cadence) = 21 total.
        selfs = [e for e in entries if e["request"]["op"] == "self"]
        self.assertEqual(len(selfs), 21)
        self.assertEqual(selfs[0]["t"], 0.0)
        for cp in (20.0, 40.0, 60.0, 80.0):
            self.assertIn(cp, [e["t"] for e in selfs])
        self.assertEqual(selfs[-1]["t"], 120.0)
        self.assertAlmostEqual(selfs[-1]["t"] - selfs[-2]["t"], 2.0)

    def test_periodic_mid_match_checkpoints_for_units_buildings_and_monitored_building(self):
        buf = ObservationBuffer()
        # Initial observations near t=0.
        buf.record({"op": "units", "limit": 64}, {"total": 1}, now=1.0, elapsed=1.0)
        buf.record({"op": "buildings", "team": "enemy"}, {"total": 0}, now=2.0, elapsed=2.0)
        buf.record({"op": "building", "x": 71, "y": 23}, {"block": "ground-factory", "t": 10}, now=10.0, elapsed=10.0)
        buf.record({"op": "building", "x": 66, "y": 25}, {"block": "silicon-smelter", "t": 10}, now=10.2, elapsed=10.2)

        # Simulate a 480s match with frequent polls of units, buildings, and two monitored buildings,
        # plus 100 one-off conveyor scans at t=100.5 that must NOT pollute checkpoints.
        for t in range(15, 481, 3):
            ft = float(t)
            buf.record({"op": "units", "limit": 64}, {"t": t}, now=ft, elapsed=ft)
            if t % 9 == 0:
                buf.record({"op": "buildings", "team": "enemy"}, {"t": t}, now=ft, elapsed=ft)
            buf.record({"op": "building", "x": 71, "y": 23}, {"block": "ground-factory", "t": t}, now=ft, elapsed=ft)
            buf.record({"op": "building", "x": 66, "y": 25}, {"block": "silicon-smelter", "t": t}, now=ft + 0.1, elapsed=ft + 0.1)
            if t == 102:
                for k in range(100):
                    buf.record({"op": "building", "x": 200 + k, "y": 50}, {"block": "conveyor"}, now=102.5, elapsed=102.5)

        entries = [json.loads(line) for line in buf.lines()]
        times = [e["t"] for e in entries]
        self.assertEqual(times, sorted(times))

        units = [e for e in entries if e["request"]["op"] == "units"]
        unit_ts = [e["t"] for e in units]
        self.assertEqual(unit_ts[0], 1.0)
        # Mid-match 30s checkpoints survived instead of jumping straight from t=1 to t=435.
        for cp in (30.0, 120.0, 240.0, 360.0):
            self.assertIn(cp, unit_ts)

        blds_list = [e for e in entries if e["request"]["op"] == "buildings"]
        blds_ts = [e["t"] for e in blds_list]
        self.assertEqual(blds_ts[0], 2.0)
        self.assertTrue(any(45.0 <= t <= 60.0 for t in blds_ts))
        self.assertTrue(any(180.0 <= t <= 240.0 for t in blds_ts))

        b_fac = [e["t"] for e in entries if e["request"]["op"] == "building" and e["request"]["x"] == 71]
        b_sml = [e["t"] for e in entries if e["request"]["op"] == "building" and e["request"]["x"] == 66]
        b_scans = [e for e in entries if e["request"]["op"] == "building" and e["request"]["x"] >= 200]
        # Both monitored buildings retained mid-match 60s checkpoints across the 480s run.
        for ts in (b_fac, b_sml):
            self.assertTrue(any(55.0 <= t <= 70.0 for t in ts), ts)
            self.assertTrue(any(175.0 <= t <= 200.0 for t in ts), ts)
            self.assertTrue(any(295.0 <= t <= 320.0 for t in ts), ts)
        # One-off conveyor scans (seen_count == 1) were evicted from recent and never entered checkpoints.
        self.assertEqual(len(b_scans), 0)


class ArenaStartupTests(unittest.TestCase):
    def test_join_player_uses_startup_budget_for_bridge_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            arena = Arena("A", Path(temp))
            arena.client_stack = contextlib.ExitStack()
            self.addCleanup(arena.client_stack.close)
            timeouts = []
            replies = iter([
                'PLAYER {"connected":false,"disconnected":false}',
                'PLAYER {"connected":true,"disconnected":false}',
                'PLAYER {"dead":false}',
                'PLAYER {"ok":true}',
            ])

            class FakeChannel:
                def __init__(self, command, log=None):
                    self.sent = []
                def send(self, value, timeout=5):
                    self.sent.append((value, timeout))
                def until(self, predicate, timeout):
                    timeouts.append(timeout)
                    return next(replies)
                def close(self):
                    pass

            with patch("lab.arena.Channel", FakeChannel), patch("lab.arena.time.sleep"):
                arena.join_player()
                self.assertEqual(arena.call({"op": "status"}), {"ok": True})
            self.assertEqual(len(timeouts), 4)
            self.assertTrue(all(t > 30 for t in timeouts[:3]), f"expected startup timeouts >30s, got {timeouts[:3]}")
            self.assertEqual(timeouts[3], 12)

    def test_play_serializes_arena_startup_and_aborts_before_entering(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.arena.DATA", Path(temp)):
            entered = threading.Event()
            release = threading.Event()
            active = 0
            max_active = 0
            lock = threading.Lock()
            abort = threading.Event()

            class FakeArena:
                def __init__(self, alias, directory):
                    self.name = "fake-arena"
                def __enter__(self):
                    nonlocal active, max_active
                    with lock:
                        active += 1
                        max_active = max(max_active, active)
                    entered.set()
                    release.wait(timeout=2)
                    with lock:
                        active -= 1
                    raise LabError("stop after startup")
                def __exit__(self, *exc):
                    pass

            @contextlib.contextmanager
            def fake_worker(files):
                yield Mock()

            files = {"player.py": "pass", "build.sh": "true"}
            errors = []

            def run_play():
                try:
                    play(files, "A", 5, "comparison", abort=abort)
                except LabError as exc:
                    errors.append(str(exc))

            with patch("lab.arena.built_player", fake_worker), patch("lab.arena.Arena", FakeArena):
                t1 = threading.Thread(target=run_play)
                t2 = threading.Thread(target=run_play)
                t1.start()
                self.assertTrue(entered.wait(timeout=2))
                t2.start()
                time.sleep(0.05)
                abort.set()
                release.set()
                t1.join(timeout=2)
                t2.join(timeout=2)

            self.assertEqual(max_active, 1)
            self.assertEqual(sorted(errors), ["evaluation aborted", "stop after startup"])


class RegressionGuardAndRestoreTests(unittest.TestCase):
    def test_player_broker_accepted_actions_and_performed_action_helper(self):
        fake_arena = Mock()
        fake_events = Mock()
        fake_arena.call.side_effect = [
            {"team": "sharded"},                                  # self (READ)
            {"error": "tile cannot be mined by this unit"},       # mine (errored ACTION)
            {"accepted": True},                                   # build (accepted ACTION)
            {"commanded": 3},                                     # command (accepted ACTION)
        ]
        broker = PlayerBroker(fake_arena, fake_events)
        broker.request({"op": "self"})
        broker.request({"op": "mine", "x": 1, "y": 1})
        self.assertEqual(broker.accepted_actions, 0)
        broker.request({"op": "build", "x": 2, "y": 2, "block": "conveyor", "rot": 0})
        broker.request({"op": "command", "x": 5, "y": 5, "ids": [1, 2, 3]})
        self.assertEqual(broker.accepted_actions, 2)

        # _performed_action rejects 0 accepted_actions and all-errored action traces (R78 case).
        self.assertFalse(_performed_action({"accepted_actions": 0, "requests": {"self": 500, "mine": 1}}))
        self.assertTrue(_performed_action({"accepted_actions": 1, "requests": {"self": 500, "build": 1}}))
        self.assertFalse(_performed_action({
            "requests": {"decision": 1, "self": 501, "area": 39, "mine": 1},
            "action_errors": [["tile cannot be mined by this unit", 1]],
        }))
        self.assertFalse(_performed_action({"requests": {"self": 50, "area": 10}}))
        self.assertTrue(_performed_action({"requests": {"self": 50, "build": 4}, "action_errors": [["invalid placement", 1]]}))

        # restore_champion_files validates paths and dispatches single-file and full-workspace restores.
        dev = Mock()
        parent_files = {"build.sh": "true\n", "player.py": "# champ\n", "tools/scan.py": "# scan\n"}
        dev.exec.return_value = "saved player.py\n"
        self.assertEqual(
            restore_champion_files(dev, parent_files, path="player.py"),
            "restored player.py to incumbent champion",
        )
        dev.exec.return_value = "restored workspace (3 files) to incumbent champion\n"
        self.assertIn("restored workspace (3 files)", restore_champion_files(dev, parent_files))
        with self.assertRaises(ValueError):
            restore_champion_files(dev, parent_files, path="tools/nonexistent.py")

    def test_restore_champion_stagnation_note_regression_warnings_and_submit_guards(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, prog, gains):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "outcome": "timeout", "progress": prog,
                    "enemy_core_damage": 0.0, "enemy_base_damage": 0.0, "wave": 1, "duration": 480.0,
                    "gains": gains, "requests": {"self": 100, "build": 50}, "action_errors": [],
                }))

            inc_a = {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 120, "graphite": 0, "units": 0, "heavy": 0}
            inc_b = {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 80, "silicon": 0, "graphite": 0, "units": 0, "heavy": 0}
            parent = None
            for idx in range(3):
                rid, parent = store.begin("standard")
                cand = store.version({"build.sh": "true\n", "player.py": f"# prev-{idx}\n"})
                write_match(f"r{idx}-oA", "A", 4.0, inc_a)
                write_match(f"r{idx}-nA", "A", 1.0 if idx == 2 else 3.0, {"drills": 8, "smelters": 1} if idx == 2 else {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 50})
                write_match(f"r{idx}-oB", "B", 3.0, inc_b)
                write_match(f"r{idx}-nB", "B", 3.0, inc_b)
                store.stage(rid, cand, {})
                store.finish(rid, "rejected", {
                    "hypothesis": f"repeated hyp {idx}",
                    "training": {
                        "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.5},
                        "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 2.0 if idx == 2 else 3.0},
                        "matches": ([f"r{idx}-oA", f"r{idx}-oB"], [f"r{idx}-nA", f"r{idx}-nB"]),
                    },
                })

            r_cur, cur_parent = store.begin("standard")
            self.assertEqual(cur_parent, parent)
            parent_files = store.files(parent)
            state = {"files": dict(parent_files)}
            seen_messages = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def fake_restore(dev, pfiles, path=None):
                if path:
                    target = source_path(path)
                    if target not in pfiles:
                        raise ValueError(f"{target} is not in the incumbent champion")
                    state["files"][target] = pfiles[target]
                    return f"restored {target} to incumbent champion"
                state["files"] = dict(pfiles)
                return f"restored workspace ({len(pfiles)} files) to incumbent champion"

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                # 1. Practice unmodified incumbent (A, 120s) -> is_incumbent=True, practice_seconds=120, eval_seconds=480.
                tc("c1", "practice", {"arena": "A", "seconds": 120}),
                # 2-3. Write broken 0-accepted-action code and practice -> zero_action_versions; submit blocked.
                tc("c2", "write", {"path": "player.py", "content": "# zero-action\n"}),
                tc("c3", "practice", {"arena": "A", "seconds": 150}),
                tc("c4", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                # 5-7. Write severely regressing code (150s, loses power_gen/factories/silicon) -> immediate regression warning + soft submit block!
                tc("c5", "write", {"path": "player.py", "content": "# regressed\n"}),
                tc("c6", "practice", {"arena": "A", "seconds": 150}),
                tc("c7", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                # 8. Restore champion via restore_champion tool (resetting extra files too).
                tc("c8", "restore_champion", {}),
                # 9-12. Write good working code, practice both B and A, then submit cleanly.
                tc("c9", "write", {"path": "player.py", "content": "# improved\n"}),
                tc("c10", "practice", {"arena": "B", "seconds": 150}),
                tc("c11", "practice", {"arena": "A", "seconds": 150}),
                tc("c12", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])

            practice_replies = iter([
                # Incumbent practice A 120s
                {"report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 1}, "requests": {"self": 100, "build": 90}, "accepted_actions": 88}},
                # Zero-accepted-action broken rewrite A 150s (like R78!)
                {"report": {"outcome": "timeout", "progress": 1.0, "gains": {"drills": 0, "smelters": 0, "power_gen": 0, "factories": 0, "silicon": 100}, "requests": {"self": 350, "mine": 1}, "accepted_actions": 0, "action_errors": [["tile cannot be mined", 1]]}},
                # Severely regressing rewrite A 150s (like R76!)
                {"report": {"outcome": "timeout", "progress": 1.0, "gains": {"drills": 8, "smelters": 1, "power_gen": 0, "factories": 0, "silicon": 0}, "requests": {"self": 280, "build": 90}, "accepted_actions": 75}},
                # Improved policy on B 150s unlocking silicon, then verified on A 150s
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 80, "silicon": 40}, "requests": {"self": 280, "build": 95}, "accepted_actions": 94}},
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 120}, "requests": {"self": 280, "build": 95}, "accepted_actions": 94}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen_messages.append([dict(m) for m in messages])
                    return next(calls)

            def fake_practice(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(practice_replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.restore_champion_files", fake_restore), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, _ = develop(store, FakeModel(), r_cur, "standard", parent, "ctx", max_steps=20)

            self.assertEqual(files["player.py"], "# improved\n")
            init_payload = json.loads(seen_messages[0][1]["content"])
            # 3 consecutive stagnant rejected rounds -> stagnation_note + milestone_delta present.
            self.assertIn("stagnation_note", init_payload)
            self.assertIn("Last 3 evaluated rounds", init_payload["stagnation_note"])
            self.assertEqual(init_payload["recent_experiments"][0]["milestone_delta"]["vs_incumbent"], -1.5)
            self.assertEqual(
                init_payload["recent_experiments"][0]["milestone_delta"]["lost_milestones"],
                {"A": ["power_gen", "factories", "silicon"]},
            )
            # Step 1 (incumbent practice): is_incumbent=True and seconds metadata present.
            fb1 = json.loads(seen_messages[1][-1]["content"])
            self.assertTrue(fb1["result"]["baseline_delta"]["is_incumbent"])
            self.assertEqual(fb1["result"]["baseline_delta"]["practice_seconds"], 120)
            self.assertEqual(fb1["result"]["baseline_delta"]["eval_seconds"], 480)
            # Step 3 (0 accepted actions): baseline_delta still included + loud zero-action warning.
            fb3 = json.loads(seen_messages[3][-1]["content"])
            self.assertIn("baseline_delta", fb3["result"])
            self.assertIn("0 accepted game actions", fb3.get("warning", ""))
            # Step 4 (submit on zero_action_versions): refused!
            fb4 = json.loads(seen_messages[4][-1]["content"])
            self.assertIn("refused to submit", fb4["result"]["error"])
            self.assertIn("0 accepted game actions", fb4["result"]["error"])
            # Step 6 (150s severe regression losing 3 milestones): warning fires immediately + restore_champion advice (2nd streak).
            fb6 = json.loads(seen_messages[6][-1]["content"])
            self.assertIn("did not achieve incumbent milestone(s)", fb6.get("warning", ""))
            self.assertIn("restore_champion", fb6.get("warning", ""))
            # Step 7 (first submit on severely regressing practiced version with steps left): refused prematurely!
            fb7 = json.loads(seen_messages[7][-1]["content"])
            self.assertIn("refused premature submit", fb7["result"]["error"])
            # Step 8 (restore_champion): workspace restored cleanly.
            fb8 = json.loads(seen_messages[8][-1]["content"])
            self.assertIn("restored workspace", fb8["result"])
            # Developer trace logged warnings alongside results.
            dev_trace = [json.loads(l) for l in (Path(temp) / "rounds" / str(r_cur) / "developer.jsonl").read_text().splitlines()]
            step6_res = [e for e in dev_trace if e.get("step") == 6 and "result" in e][0]
            self.assertIn("warning", step6_res)

    def test_best_good_files_preserved_against_later_regression_on_fallback(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"
            d = matches_dir / "m-base"
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps({
                "arena": "A", "purpose": "comparison", "outcome": "timeout", "progress": 4.0,
                "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 120},
                "requests": {"self": 100, "build": 50}, "action_errors": [],
            }))
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 1, "wins": 0, "losses": 0, "mean_progress": 4.0},
                    "candidate": {"games": 1, "wins": 0, "losses": 0, "mean_progress": 4.0},
                    "matches": (["m-base"], ["m-base"]),
                },
            })
            r2, _ = store.begin("standard")
            state = {"files": dict(store.files(parent))}

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                tc("c1", "write", {"path": "player.py", "content": "# good-4.5\n"}),
                tc("c2", "practice", {"arena": "A", "seconds": 150}),
                tc("c3", "write", {"path": "player.py", "content": "# broken-1.0\n"}),
                tc("c4", "practice", {"arena": "A", "seconds": 150}),
                tc("c5", "write", {"path": "player.py", "content": "# crash\n"}),
                tc("c6", "practice", {"arena": "A", "seconds": 60}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 4.5, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 120, "graphite": 20}, "requests": {"self": 100, "build": 90}, "accepted_actions": 88}},
                {"report": {"outcome": "timeout", "progress": 1.0, "gains": {"drills": 8, "smelters": 1}, "requests": {"self": 100, "build": 40}, "accepted_actions": 30}},
                {"report": {"error": "player crashed"}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    return next(calls)

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_practice(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, draft = develop(store, FakeModel(), r2, "standard", parent, "ctx", max_steps=6)

            # Fallback kept the 4.5 snapshot instead of being overwritten by the later 1.0 regression!
            self.assertEqual(files["player.py"], "# good-4.5\n")
            self.assertIn("fell back to last passing practice snapshot", draft["submission"])

    def test_time_matched_baseline_delta_and_regression_guards(self):
        self.assertIn("peak alive units", SYSTEM)
        self.assertIn("peak alive heavy", SYSTEM)
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            # Arena A incumbent: 3.0 at 150s (no factory/units yet), 4.0 at 170s, 7.811 at 200s, 9.432 at 480s.
            samples_a = [
                {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 120.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 8, "smelters": 1, "factories": 0, "reconstructors": 0, "power_gen": 29, "units": 0, "heavy": 0, "silicon": 1, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 170.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 8, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 29, "units": 0, "heavy": 0, "silicon": 5, "graphite": 0, "titanium": 0, "lead": 0, "copper": 10, "wave": 1},
                {"t": 200.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 8, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 29, "units": 2, "heavy": 0, "silicon": 10, "graphite": 0, "titanium": 0, "lead": 0, "copper": 40, "wave": 1},
                {"t": 480.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 8, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 29, "units": 7, "heavy": 0, "silicon": 127, "graphite": 0, "titanium": 0, "lead": 0, "copper": 480, "wave": 1},
            ]
            # Arena B incumbent: 8.096 (units=5) at 180s, 8.57 (units=8) at 480s.
            samples_b = [
                {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 1000, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 180.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 4, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 5, "heavy": 0, "silicon": 800, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 480.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 4, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 8, "heavy": 0, "silicon": 700, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 3},
            ]
            rep_a = write_match("m-inc-A", "A", samples_a)
            rep_b = write_match("m-inc-B", "B", samples_b)
            r1, parent = store.begin("standard")
            cand1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            mean_inc = round((rep_a["progress"] + rep_b["progress"]) / 2, 3)
            store.stage(r1, cand1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": mean_inc},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": mean_inc},
                    "matches": (["m-inc-A", "m-inc-B"], ["m-inc-A", "m-inc-B"]),
                },
            })

            r2, _ = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                # 1. game_spec must NOT duplicate its 'note' into warning.
                tc("c1", "game_spec", {"query": "ground-factory"}),
                # 2-3. Candidate at 150s on A matching incumbent 3.0 (no factories/units yet): NO false regression warning!
                tc("c2", "write", {"path": "player.py", "content": "# v1\n"}),
                tc("c3", "practice", {"arena": "A", "seconds": 150}),
                # 4-5. Candidate at 180s on B unlocking enemy_base_damage but dropping units 5->2 (7.444 vs 8.096): time-matched drop warning!
                tc("c4", "write", {"path": "player.py", "content": "# v2-trickle\n"}),
                tc("c5", "practice", {"arena": "B", "seconds": 180}),
                # 6. Submitting v2-trickle (below time-matched incumbent across practiced arenas) -> refused premature submit!
                tc("c6", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                # 7-10. Candidate beating time-matched incumbent on BOTH A and B without new binary milestone (higher units) -> no zero-gain nag, clean submit!
                tc("c7", "write", {"path": "player.py", "content": "# v3-faster\n"}),
                tc("c8", "practice", {"arena": "A", "seconds": 200}),
                tc("c9", "practice", {"arena": "B", "seconds": 180}),
                tc("c10", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                # c3: A 150s matching incumbent 3.0
                {"report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 1}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                # c5: B 180s unlocking enemy_base_damage, peak units=2 -> 7.444 vs incumbent 8.096 at 180s
                {"report": {"outcome": "timeout", "progress": 7.444, "enemy_base_damage": 0.0064, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                # c8: A 200s faster units=4 -> 8.882 vs incumbent 8.283 at 200s
                {"report": {"outcome": "timeout", "progress": 8.882, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 20, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                # c9: B 180s faster units=7 -> 8.432 vs incumbent 8.096 at 180s
                {"report": {"outcome": "timeout", "progress": 8.432, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_practice(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, _ = develop(store, FakeModel(), r2, "standard", parent, "ctx", max_steps=20)

            self.assertEqual(files["player.py"], "# v3-faster\n")
            fb_spec = json.loads(seen[1][-1]["content"])
            self.assertNotIn("warning", fb_spec)
            fb_a150 = json.loads(seen[3][-1]["content"])
            self.assertEqual(fb_a150["result"]["baseline_delta"]["incumbent_at_practice_seconds"], 3.0)
            self.assertEqual(fb_a150["result"]["baseline_delta"]["incumbent_not_seen_at_practice_seconds"], [])
            self.assertNotIn("warning", fb_a150)
            fb_b180 = json.loads(seen[5][-1]["content"])
            self.assertIn("despite unlocking ['enemy_base_damage']", fb_b180.get("warning", ""))
            self.assertIn("peak alive units", fb_b180.get("warning", ""))
            fb_sub = json.loads(seen[6][-1]["content"])
            self.assertIn("refused premature submit", fb_sub["result"]["error"])
            self.assertIn("below time-matched incumbent", fb_sub["result"]["error"])
            fb_a200 = json.loads(seen[8][-1]["content"])
            fb_b180_fast = json.loads(seen[9][-1]["content"])
            self.assertNotIn("warning", fb_a200)
            self.assertNotIn("warning", fb_b180_fast)

    def test_restore_champion_clears_fallback_and_unchanged_tree_never_falls_back(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            parent_files = dict(store.files(parent))
            state = {"files": dict(parent_files)}

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                tc("c1", "write", {"path": "player.py", "content": "# discarded-branch\n"}),
                tc("c2", "practice", {"arena": "A", "seconds": 150}),
                tc("c3", "restore_champion", {}),
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    return next(calls)

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_restore(dev, pfiles, path=None):
                state["files"] = dict(pfiles)
                return f"restored workspace ({len(pfiles)} files) to incumbent champion"

            def fake_practice(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, "report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 8}, "requests": {"self": 50, "build": 10}, "accepted_actions": 10}}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.restore_champion_files", fake_restore), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx:
                    develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=3)
            self.assertIn("source unchanged", str(ctx.exception))

    def test_unverified_and_single_arena_submit_guards_and_pacing_nudge(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                # 1. Edit without practicing, try submit -> refused unverified submit.
                tc("c1", "write", {"path": "player.py", "content": "# mod-ab\n"}),
                tc("c2", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                # 3. Practice A only (steps_left becomes 10 -> triggers cross-arena pacing nudge!).
                tc("c3", "practice", {"arena": "A", "seconds": 150}),
                # 4. Try submit with only A practiced -> refused single-arena submit!
                tc("c4", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                # 5-6. Practice B, then submit succeeds cleanly.
                tc("c5", "practice", {"arena": "B", "seconds": 150}),
                tc("c6", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_practice(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, "report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 4}, "requests": {"self": 50, "build": 10}, "accepted_actions": 10}}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, _ = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=13)

            self.assertEqual(files["player.py"], "# mod-ab\n")
            fb_unverified = json.loads(seen[2][-1]["content"])
            self.assertIn("refused unverified submit", fb_unverified["result"]["error"])
            fb_prac_a = json.loads(seen[3][-1]["content"])
            self.assertIn("only been practiced on ['A']", fb_prac_a.get("warning", ""))
            fb_single = json.loads(seen[4][-1]["content"])
            self.assertIn("refused single-arena submit", fb_single["result"]["error"])
            self.assertIn("['B']", fb_single["result"]["error"])

    def test_shell_no_edit_and_shell_error_streak_guards(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            # 16 distinct non-editing shell commands -> warn at 8 & 12, then block at 17..22 -> early abort at 6 blocks!
            shell_cmds = [tc(f"s{k}", "shell", {"command": f"echo query_{chr(97 + k % 26)}_{'x' * (k % 5)}"}) for k in range(25)]
            calls = iter(shell_cmds)

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                return "ok\n"

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx:
                    develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=30)
            self.assertIn("development aborted", str(ctx.exception))
            self.assertEqual(len(seen), 22)
            fb8 = json.loads(seen[8][-1]["content"])
            self.assertIn("8 consecutive shell calls without modifying code", fb8.get("warning", ""))
            fb12 = json.loads(seen[12][-1]["content"])
            self.assertIn("12 consecutive shell calls without modifying code", fb12.get("warning", ""))
            fb17 = json.loads(seen[17][-1]["content"])
            self.assertIn("blocked prolonged shell-only loop", fb17["result"]["error"])

            # Case 2: 6 consecutive failing distinct shell commands -> warn at 4 & 5, block at 7;
            # also verify editing via shell at step 8 resets shell_no_edit_streak.
            r2, _ = store.begin("standard")
            state2 = {"files": dict(store.files(parent))}
            seen2 = []
            calls2 = iter(
                [tc(f"e{k}", "shell", {"command": f"bad_cmd_{chr(97 + k)}"}) for k in range(7)]
                + [tc("r1", "read", {"path": "player.py"})]
                + [tc(f"m{k}", "shell", {"command": f"inspect_{chr(97 + k)}"}) for k in range(7)]
                + [tc("m7", "shell", {"command": "MODIFY_VIA_SHELL"})]
                + [tc("m8", "shell", {"command": "inspect_after_modify"})]
            )

            class FakeWorker2(FakeWorker):
                def snapshot(self):
                    return dict(state2["files"])

            class FakeModel2:
                def completion(self, messages, tools=None):
                    seen2.append([dict(m) for m in messages])
                    return next(calls2)

            def fake_ws2(dev, call):
                if call["tool"] == "read":
                    return "# code\n"
                if call["command"].startswith("bad_cmd_"):
                    raise CandidateError("exit 1: boom")
                if call["command"] == "MODIFY_VIA_SHELL":
                    state2["files"]["player.py"] = "# edited via shell\n"
                    return "modified\n"
                return "ok\n"

            with patch("lab.training.Worker", FakeWorker2), patch("lab.training.workspace_call", fake_ws2), \
                 redirect_stdout(io.StringIO()):
                files2, _ = develop(store, FakeModel2(), r2, "standard", parent, "ctx", max_steps=17)

            self.assertEqual(files2["player.py"], "# edited via shell\n")
            fb_e4 = json.loads(seen2[4][-1]["content"])
            self.assertIn("4 consecutive shell commands failed", fb_e4.get("warning", ""))
            fb_e7 = json.loads(seen2[7][-1]["content"])
            self.assertIn("blocked repeated failing shell commands", fb_e7["result"]["error"])
            # m7 modified /work via shell so m7 did NOT emit the 8-shell no-edit warning!
            fb_m7 = json.loads(seen2[16][-1]["content"])
            self.assertNotIn("consecutive shell calls without modifying code", fb_m7.get("warning", ""))

    def test_cli_sigusr1_graceful_stop_after_round(self):
        import lab.cli as cli_mod
        rounds_run = []

        def fake_round_once(store, model, profile, steps, jobs=1):
            rounds_run.append(profile)
            cli_mod._STOP_AFTER_ROUND = True
            return "rejected"

        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), \
             patch("lab.cli.DATA", Path(temp)), patch("lab.cli.Model", return_value=Mock()), \
             patch("lab.cli.cleanup"), patch("lab.cli.round_once", side_effect=fake_round_once), \
             patch("sys.argv", ["labctl", "train", "--profile", "standard", "--forever", "--steps", "10"]), \
             redirect_stdout(io.StringIO()) as buf:
            cli_mod._STOP_AFTER_ROUND = False
            cli_mod.main()
            cli_mod._STOP_AFTER_ROUND = False

        self.assertEqual(rounds_run, ["standard"])
        self.assertIn("Stopping cleanly after completed round", buf.getvalue())

    def test_game_spec_vanilla_units_and_inline_workspace_budget(self):
        from lab.training import initial_workspace_summary
        all_units = lookup_game_spec("units")
        self.assertIn("dagger", all_units["units"])
        self.assertIn("flare", all_units["units"])
        self.assertIn("mono", all_units["units"])
        self.assertLess(len(json.dumps(all_units)), 20000)
        self.assertIn("suicideDamage", all_units["units"]["crawler"])
        self.assertNotIn("approxDps", all_units["units"]["crawler"])
        raw_units = json.dumps(all_units).lower()
        for asset, title in MAPS.values():
            self.assertNotIn(asset.lower(), raw_units)
            self.assertNotIn(title.lower(), raw_units)

        mixed = lookup_game_spec("ground-factory, dagger, flare, bogus-thing")
        self.assertEqual(list(mixed["blocks"].keys()), ["ground-factory"])
        self.assertEqual(sorted(mixed["units"].keys()), ["dagger", "flare"])
        self.assertEqual(mixed["unknown"], ["bogus-thing"])

        unit_only = lookup_game_spec("dagger,mono")
        self.assertNotIn("blocks", unit_only)
        self.assertEqual(sorted(unit_only["units"].keys()), ["dagger", "mono"])

        # initial_workspace_summary fits ~33 kB multi-module champions without dropping tools/scan.py or tools/state.py.
        files = {
            "build.sh": "true\n",
            "player.py": "a" * 7000,
            "tools/combat.py": "b" * 6000,
            "tools/economy.py": "c" * 5000,
            "tools/power.py": "d" * 4000,
            "tools/production.py": "e" * 4000,
            "tools/scan.py": "f" * 6000,
            "tools/state.py": "g" * 3000,
        }
        _, inline = initial_workspace_summary(files)
        self.assertEqual(set(inline.keys()), set(files.keys()))

    def test_multi_round_incumbent_baseline_smooths_single_fluke(self):
        from lab.training import _incumbent_comparison, _incumbent_at_duration, _load_match_samples
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            good_b = [
                {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 240.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 4, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 6, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 2},
                {"t": 480.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 4, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 8, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 3},
            ]
            fluke_b = [
                {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 240.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 3, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 2},
                {"t": 480.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 3, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 3},
            ]
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# c1\n"})
            rep_g1 = write_match("m-r1-b1", "B", good_b)
            rep_g2 = write_match("m-r1-b2", "B", good_b)
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": rep_g1["progress"]},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.0},
                    "matches": (["m-r1-b1", "m-r1-b2"], ["m-r1-b1", "m-r1-b2"]),
                },
            })

            r2, _ = store.begin("standard")
            c2 = store.version({"build.sh": "true\n", "player.py": "# c2\n"})
            rep_g3 = write_match("m-r2-b1", "B", good_b)
            rep_f = write_match("m-r2-b2", "B", fluke_b)
            store.stage(r2, c2, {})
            store.finish(r2, "rejected", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((rep_g3["progress"] + rep_f["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": 3.0},
                    "matches": (["m-r2-b1", "m-r2-b2"], ["m-r2-b1", "m-r2-b2"]),
                },
            })

            rows = store.history("standard", 20)
            base = _incumbent_baseline(rows, parent, exclude_round=999)
            self.assertEqual(base["from_round"], r2)
            self.assertEqual(base["rounds_sampled"], 2)
            self.assertEqual(base["arenas"]["B"]["games"], 4)
            # 3x 8.57 + 1x 3.0 -> 7.177 (not distorted down to 5.785 by the single latest round!).
            expected_mean = round((3 * rep_g1["progress"] + rep_f["progress"]) / 4, 3)
            self.assertEqual(base["mean_progress"], expected_mean)
            self.assertEqual(base["arenas"]["B"]["mean_progress"], expected_mean)
            comp = _incumbent_comparison(rows, parent, exclude_round=999)
            loaded = [_load_match_samples(mid) for mid, _ in comp[2]["B"]]
            at_240 = _incumbent_at_duration(loaded, 240)
            self.assertIn("units", at_240["achieved_milestones"])
            self.assertGreater(at_240["mean_progress"], 6.8)

    def test_read_only_loop_guard_catches_shell_read_game_spec_alternation(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            state = {"files": dict(store.files(parent))}
            seen = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            # Alternate shell/read/game_spec (never exceeds shell_no_edit_streak=8) -> warns at 12 & 16, blocks at 21..26 -> aborts!
            pattern = []
            for k in range(28):
                if k % 5 == 0:
                    pattern.append(tc(f"r{k}", "read", {"path": "player.py", "start_line": 1, "end_line": 10 + k}))
                elif k % 5 == 3:
                    pattern.append(tc(f"g{k}", "game_spec", {"query": "conveyor" if k % 2 == 0 else "dagger"}))
                else:
                    pattern.append(tc(f"s{k}", "shell", {"command": f"echo probe_{chr(97 + k % 26)}_{'z' * (k % 4)}"}))
            calls = iter(pattern)

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                return "ok\n"

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx:
                    develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=30)
            self.assertIn("development aborted", str(ctx.exception))
            self.assertEqual(len(seen), 26)
            fb12 = json.loads(seen[12][-1]["content"])
            self.assertIn("12 consecutive read-only calls", fb12.get("warning", ""))
            fb16 = json.loads(seen[16][-1]["content"])
            self.assertIn("16 consecutive read-only calls", fb16.get("warning", ""))
            fb21 = json.loads(seen[21][-1]["content"])
            self.assertIn("blocked prolonged read-only loop", fb21["result"]["error"])

    def test_final_step_unverified_and_regressed_submit_and_step_limit_guards(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            samples_b = [
                {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1},
                {"t": 240.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 4, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 6, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 2},
                {"t": 480.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 4, "smelters": 1, "factories": 1, "reconstructors": 0, "power_gen": 89, "units": 8, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 3},
            ]
            rep_b = write_match("m-inc-B", "B", samples_b)
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 1, "wins": 0, "losses": 0, "mean_progress": rep_b["progress"]},
                    "candidate": {"games": 1, "wins": 0, "losses": 0, "mean_progress": rep_b["progress"]},
                    "matches": (["m-inc-B"], ["m-inc-B"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            # Case 1 (R105): 2 consecutive regressed practices (inc beat_by_inc_drop + missing units),
            # then unverified edit + final-step submit -> refused & rejected cleanly (saves 25 min eval)!
            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls1 = iter([
                tc("c1", "practice", {"arena": "B", "seconds": 240}),  # incumbent 8.432
                tc("c2", "write", {"path": "player.py", "content": "# reg1\n"}),
                tc("c3", "practice", {"arena": "B", "seconds": 240}),  # 8.15 (< inc 8.432 - 0.15)
                tc("c4", "write", {"path": "player.py", "content": "# reg2\n"}),
                tc("c5", "practice", {"arena": "B", "seconds": 240}),  # 3.0 (missing units)
                tc("c6", "write", {"path": "player.py", "content": "# hail-mary-unverified\n"}),
                tc("c7", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # final step (steps_left_now=0)
            ])
            replies1 = iter([
                {"report": {"outcome": "timeout", "progress": 8.432, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.15, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 5}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel1:
                def completion(self, messages, tools=None):
                    return next(calls1)

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac1(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies1)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac1), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx1:
                    develop(store, FakeModel1(), r2, "standard", parent, "ctx", max_steps=7)
            self.assertIn("unverified after repeated practice regressions", str(ctx1.exception))

            # Case 2: Good practiced snapshot followed by unverified last-step edit at step limit -> falls back to verified good snapshot!
            r3, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls2 = iter([
                tc("c1", "write", {"path": "player.py", "content": "# good-verified\n"}),
                tc("c2", "practice", {"arena": "B", "seconds": 240}),
                tc("c3", "write", {"path": "player.py", "content": "# unverified-last-step\n"}),
            ])
            replies2 = iter([
                {"report": {"outcome": "timeout", "progress": 8.57, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 8}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel2:
                def completion(self, messages, tools=None):
                    return next(calls2)

            def fake_prac2(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies2)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac2), redirect_stdout(io.StringIO()):
                files_fb, draft_fb = develop(store, FakeModel2(), r3, "standard", parent, "ctx", max_steps=3)
            self.assertEqual(files_fb["player.py"], "# good-verified\n")
            self.assertIn("fell back to last passing practice snapshot", draft_fb["submission"])

            # Case 3: steps_left_now == 1 unverified submit is refused once, allowing practice on final step -> evaluates practiced tree!
            r4, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen4 = []
            calls3 = iter([
                tc("c1", "write", {"path": "player.py", "content": "# practiced-on-last-step\n"}),
                tc("c2", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # steps_left_now=1 -> refused!
                tc("c3", "practice", {"arena": "B", "seconds": 240}),  # step 3/3 verifies it cleanly!
            ])
            replies3 = iter([
                {"report": {"outcome": "timeout", "progress": 8.57, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 8}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel3:
                def completion(self, messages, tools=None):
                    seen4.append([dict(m) for m in messages])
                    return next(calls3)

            def fake_prac3(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies3)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac3), redirect_stdout(io.StringIO()):
                files4, draft4 = develop(store, FakeModel3(), r4, "standard", parent, "ctx", max_steps=3)
            self.assertEqual(files4["player.py"], "# practiced-on-last-step\n")
            fb_refused = json.loads(seen4[2][-1]["content"])
            self.assertIn("refused unverified submit", fb_refused["result"]["error"])

    def test_inline_budget_64kb_strict_majority_and_clear_progress_gain(self):
        from lab.training import initial_workspace_summary, _incumbent_at_duration
        # 52 kB modular champion (exceeding old 40 kB cap) fits completely without dropping tail modules.
        files = {
            "build.sh": "true\n",
            "player.py": "a" * 11000,
            "tools/__init__.py": "",
            "tools/combat.py": "b" * 9000,
            "tools/economy.py": "c" * 5000,
            "tools/feed.py": "d" * 6500,
            "tools/power.py": "e" * 4000,
            "tools/production.py": "f" * 5000,
            "tools/scan.py": "g" * 6500,
            "tools/state.py": "h" * 5000,
        }
        _, inline = initial_workspace_summary(files)
        self.assertEqual(set(inline.keys()), set(files.keys()))

        # Strict majority in _incumbent_at_duration: 1/2 fluke graphite is NOT treated as expected.
        base_s = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
        no_gr = [base_s, {**base_s, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 2}]
        with_gr = [base_s, {**base_s, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 2, "graphite": 2}]
        at_240 = _incumbent_at_duration([no_gr, with_gr], 240)
        self.assertNotIn("graphite", at_240["achieved_milestones"])
        self.assertIn("units", at_240["achieved_milestones"])

        # Even when incumbent has graphite 2/2 (7.785), a candidate scoring 8.57 (+0.785 >= +0.5, u=8) is NOT regressed.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            rep_g1 = write_match("m-b1", "B", with_gr)
            rep_g2 = write_match("m-b2", "B", with_gr)
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": rep_g1["progress"]},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": rep_g2["progress"]},
                    "matches": (["m-b1", "m-b2"], ["m-b1", "m-b2"]),
                },
            })

            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                tc("c1", "write", {"path": "player.py", "content": "# u8-no-graphite\n"}),
                tc("c2", "practice", {"arena": "B", "seconds": 240}),
                tc("c3", "write", {"path": "player.py", "content": "# unverified-tail\n"}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 8.57, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 8}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out_files, draft = develop(store, FakeModel(), r2, "standard", parent, "ctx", max_steps=3)

            fb_b = json.loads(seen[2][-1]["content"])
            self.assertNotIn("did not achieve incumbent milestone", fb_b.get("warning", ""))
            self.assertEqual(out_files["player.py"], "# u8-no-graphite\n")
            self.assertIn("fell back to last passing practice snapshot", draft["submission"])

    def test_hard_regression_submit_guard_cross_arena_fallback_and_partial_stagnation_note(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a_s = [base0, {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3}, {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3}]
            inc_b_s = [base0, {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 2}, {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 2}]
            cand_a_collapse = [base0, {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 180, "units": 0}]
            cand_b_gr = [base0, {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 25}]

            # 3 rejected rounds where partial graphite was unlocked on B yet mean_progress lost due to A collapse -> stagnation_note must still fire!
            parent = None
            for idx in range(3):
                rid, parent = store.begin("standard")
                cand = store.version({"build.sh": "true\n", "player.py": f"# prev-partial-{idx}\n"})
                ra_o = write_match(f"r{idx}-oA", "A", inc_a_s)
                rb_o = write_match(f"r{idx}-oB", "B", inc_b_s)
                ra_n = write_match(f"r{idx}-nA", "A", cand_a_collapse)
                rb_n = write_match(f"r{idx}-nB", "B", cand_b_gr)
                store.stage(rid, cand, {})
                store.finish(rid, "rejected", {
                    "hypothesis": f"partial gain round {idx}",
                    "training": {
                        "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra_o["progress"] + rb_o["progress"]) / 2, 3)},
                        "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra_n["progress"] + rb_n["progress"]) / 2, 3)},
                        "matches": ([f"r{idx}-oA", f"r{idx}-oB"], [f"r{idx}-nA", f"r{idx}-nB"]),
                    },
                })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            # Scenario 1 (R115 + R118 S44 + R116 S47->S48):
            # - V_both passes both A (8.621) and B (8.932).
            # - V_r115 collapses A twice (4.0) while gaining B (8.932) -> BOTH first and retry submit HARD REFUSED!
            # - V_r118 collapses B (3.5, unlocked graphite, missing units) -> HARD REFUSED & excluded from fallback!
            # - Final step: unverified edit after 1 regressed practice + submit -> refused, falls back cleanly to V_both!
            r_cur, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("c1", "write", {"path": "player.py", "content": "# v-both-clean\n"}),
                tc("c2", "practice", {"arena": "B", "seconds": 240}),  # B=8.932 (gr)
                tc("c3", "practice", {"arena": "A", "seconds": 240}),  # A=8.621
                tc("c4", "write", {"path": "player.py", "content": "# v-r115-bad-a\n"}),
                tc("c5", "practice", {"arena": "A", "seconds": 240}),  # A=4.0
                tc("c6", "practice", {"arena": "A", "seconds": 240}),  # A=4.0 (2nd run!)
                tc("c7", "practice", {"arena": "B", "seconds": 240}),  # B=8.932 (must NOT overwrite V_both!)
                tc("c8", "submit", {"hypothesis": "h1", "change": "c1", "expected": "e1"}),  # hard refused
                tc("c9", "submit", {"hypothesis": "h2", "change": "c2", "expected": "e2"}),  # retry STILL hard refused!
                tc("c10", "write", {"path": "player.py", "content": "# v-r118-collapse-gr\n"}),
                tc("c11", "practice", {"arena": "A", "seconds": 240}),  # A=8.621
                tc("c12", "practice", {"arena": "B", "seconds": 240}),  # B=3.5 (graphite unlocked, units lost! streak=1)
                tc("c13", "submit", {"hypothesis": "h3", "change": "c3", "expected": "e3"}),  # hard refused!
                tc("c14", "shell", {"command": "EDIT_VIA_SHELL"}),      # unverified after 1 regressed practice!
                tc("c15", "submit", {"hypothesis": "h4", "change": "c4", "expected": "e4"}),  # final step -> refused!
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 8.932, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 25}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.621, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.932, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 25}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.621, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 3.5, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 0, "graphite": 21}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                if call["tool"] == "shell":
                    cur_state["files"]["player.py"] = "# shell-unverified-final\n"
                    return "OK\n"
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out_files, draft = develop(store, FakeModel(), r_cur, "standard", parent, "ctx", max_steps=15)

            # Verify stagnation_note fired despite partial graphite unlocks & arena_delta present!
            init_payload = json.loads(seen[0][1]["content"])
            self.assertIn("stagnation_note", init_payload)
            self.assertIn("intermittent collapses", init_payload["stagnation_note"])
            md0 = init_payload["recent_experiments"][0]["milestone_delta"]
            self.assertIn("arena_delta", md0)
            self.assertLess(md0["arena_delta"]["A"], -4.0)
            self.assertGreater(md0["arena_delta"]["B"], 1.0)
            # Verify R115 hard submit refusal on both c8 and retry c9!
            fb8 = json.loads(seen[8][-1]["content"])
            fb9 = json.loads(seen[9][-1]["content"])
            self.assertIn("cannot override", fb8["result"]["error"])
            self.assertIn("cannot override", fb9["result"]["error"])
            # Verify R118 S44 collapse-with-graphite hard refused!
            fb13 = json.loads(seen[13][-1]["content"])
            self.assertIn("cannot override", fb13["result"]["error"])
            # Verify R116 final-step unverified submit refused & fell back to cross-arena clean V_both!
            self.assertEqual(out_files["player.py"], "# v-both-clean\n")
            self.assertIn("fell back to last passing practice snapshot", draft["submission"])

            # Scenario 2: Flaky first run on A (4.0) recovered by passing second run on A (8.621) + passing B -> submits cleanly!
            r_rec, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls_rec = iter([
                tc("r1", "write", {"path": "player.py", "content": "# v-recovered\n"}),
                tc("r2", "practice", {"arena": "A", "seconds": 240}),  # flaky 4.0
                tc("r3", "practice", {"arena": "A", "seconds": 240}),  # recovered 8.621!
                tc("r4", "practice", {"arena": "B", "seconds": 240}),  # B=8.932
                tc("r5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies_rec = iter([
                {"report": {"outcome": "timeout", "progress": 4.0, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.621, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.932, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 25}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModelRec:
                def completion(self, messages, tools=None):
                    return next(calls_rec)

            def fake_prac_rec(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies_rec)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac_rec), redirect_stdout(io.StringIO()):
                rec_files, _ = develop(store, FakeModelRec(), r_rec, "standard", parent, "ctx", max_steps=10)
            self.assertEqual(rec_files["player.py"], "# v-recovered\n")

    def test_server_kick_classified_as_candidate_error_not_infrastructure_interrupt(self):
        # 1. Arena.sample parses vanilla server kick lines into kick_reason.
        arena = Arena("A", Path("/tmp"))
        sample_payload = json.dumps({
            "team": 1, "players": 0, "admins": 0, "strict": True, "attack": True,
            "wave": 1, "own_hp": 3500, "enemy_hp": 4600, "enemy_base_hp": 134175,
        })
        lines = iter([
            "[12-09-2026 21:10:15] [I] Kicking connection 127.0.0.1 / Y73/waVWD6wAAAAAACl0zw==; Reason: You are interacting with too many blocks.",
            "[12-09-2026 21:10:15] [I] LabPlayer has disconnected. [Y73/waVWD6wAAAAAACl0zw==] (disappeared)",
            f"[12-09-2026 21:10:17] [I] {arena.marker}DATA {sample_payload}",
        ])
        fake_server = Mock()
        fake_server.line.side_effect = lambda timeout: next(lines, None)
        arena.server = fake_server
        snap = arena.sample()
        self.assertEqual(snap["players"], 0)
        self.assertEqual(arena.kick_reason, "You are interacting with too many blocks.")

        # 2. play() converts server-kicked disconnect into CandidateMatchError (outcome=invalid),
        #    while a disconnect without a kick reason stays LabError (outcome=interrupted).
        for kicked in (True, False):
            with self.subTest(kicked=kicked), tempfile.TemporaryDirectory() as temp, patch("lab.arena.DATA", Path(temp)):
                base_snap = {
                    "team": 1, "players": 1, "admins": 0, "strict": True, "attack": True,
                    "wave": 1, "own_hp": 3500, "enemy_hp": 4600, "enemy_base_hp": 134175,
                }
                snaps = iter([base_snap, {**base_snap, "players": 0}])

                class FakeArena:
                    def __init__(self, alias, directory):
                        self.name = "fake-arena"
                        self.winner = None
                        self.kick_reason = None
                    def __enter__(self):
                        return self
                    def __exit__(self, *exc):
                        pass
                    def sample(self):
                        s = next(snaps)
                        if s["players"] == 0 and kicked:
                            self.kick_reason = "You are interacting with too many blocks."
                        return s
                    def drain_kick(self, timeout=0.05):
                        return self.kick_reason

                class FakePolicy:
                    def __init__(self, worker, broker, stderr):
                        pass
                    def close(self):
                        pass
                    def step(self, wait, deadline):
                        return None

                @contextlib.contextmanager
                def fake_built(files):
                    yield Mock()

                files = {"build.sh": "true\n", "player.py": "pass\n"}
                with patch("lab.arena.Arena", FakeArena), patch("lab.arena.Policy", FakePolicy), \
                     patch("lab.arena.built_player", fake_built):
                    if kicked:
                        with self.assertRaises(CandidateMatchError) as ctx:
                            play(files, "A", 1, "practice")
                        self.assertIn("ordinary player kicked by server: You are interacting with too many blocks.", str(ctx.exception))
                        rep = json.loads((Path(temp) / "matches" / ctx.exception.match_id / "result.json").read_text())
                        self.assertEqual(rep["outcome"], "invalid")
                    else:
                        with self.assertRaises(LabError) as ctx:
                            play(files, "A", 1, "practice")
                        self.assertNotIsInstance(ctx.exception, CandidateError)
                        self.assertIn("ordinary player disconnected before a server verdict", str(ctx.exception))

        # 3. develop() survives a server-kick practice error and emits a throttling warning instead of aborting.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                tc("k1", "write", {"path": "player.py", "content": "# spam-config\n"}),
                tc("k2", "practice", {"arena": "A", "seconds": 240}),
                tc("k3", "write", {"path": "player.py", "content": "# fixed-config\n"}),
                tc("k4", "practice", {"arena": "A", "seconds": 240}),
                tc("k5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                tc("k6", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                {"report": {"error": "ordinary player kicked by server: You are interacting with too many blocks."}},
                {"report": {"outcome": "timeout", "progress": 8.0, "gains": {"units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out_files, _ = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=6)
            self.assertEqual(out_files["player.py"], "# fixed-config\n")
            fb_kick = json.loads(seen[2][-1]["content"])
            self.assertIn("kicked by server", fb_kick["result"]["report"]["error"])
            self.assertIn("throttle repeated", fb_kick.get("warning", ""))

    def test_paired_confirmation_blocks_noisy_promotions_and_confirms_real_gains(self):
        # Scenario A (R119 pattern): Batch 1 candidate wins +0.16 via inc B collapse (3.5) despite A drop ->
        # confirmation runs, Batch 2 incumbent wins -> rejected without validation!
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            files = {"player.py": "# noisy-r119\n", "build.sh": "true\n"}
            cand = source_id(files)
            scores = {
                ("A", False): iter([8.621, 8.621, 8.621, 8.621]),
                ("A", True): iter([4.0, 7.811, 7.811, 7.811]),
                ("B", False): iter([8.57, 3.5, 8.57, 9.07]),
                ("B", True): iter([9.07, 9.07, 9.07, 9.07]),
            }
            games = []

            def referee(source, arena, seconds, purpose, model):
                if purpose == "initial-practice":
                    return dict(result(arena, progress=1.0), id="init", seconds=seconds, purpose=purpose)
                is_cand = source_id(source) == cand
                prog = next(scores[(arena, is_cand)])
                games.append((arena, purpose, is_cand, prog))
                return dict(result(arena, progress=prog), id=f"g{len(games)}", seconds=seconds, purpose=purpose)

            model = Mock(model="unit-test", calls=0, input_tokens=0, output_tokens=0)
            with patch("lab.training.develop", return_value=(files, {})), patch("lab.training.play", referee), \
                 redirect_stdout(io.StringIO()):
                status = round_once(store, model, "standard", 1)
            self.assertEqual(status, "rejected")
            self.assertEqual(store.champion("standard"), store.seed)
            self.assertEqual(sum(1 for _, p, _, _ in games if p == "comparison"), 16)
            self.assertEqual(sum(1 for _, p, _, _ in games if p == "validation"), 0)
            latest = store.history("standard", 1)[0]
            self.assertFalse(latest["detail"]["training"]["confirmed"])
            self.assertIn("paired confirmation", latest["detail"]["reason"])

        # Scenario B (R121/R126 pattern): +0.125 wobble in Batch 1, exact tie in Batch 2 -> rejected!
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            files = {"player.py": "# wobble\n", "build.sh": "true\n"}
            cand = source_id(files)
            scores = {
                ("A", False): iter([7.811, 7.811, 7.811, 7.811]),
                ("A", True): iter([7.811, 7.811, 7.811, 7.811]),
                ("B", False): iter([8.57, 9.07, 9.07, 9.07]),
                ("B", True): iter([9.07, 9.07, 9.07, 9.07]),
            }
            games = []

            def referee_wobble(source, arena, seconds, purpose, model):
                if purpose == "initial-practice":
                    return dict(result(arena, progress=1.0), id="init", seconds=seconds, purpose=purpose)
                is_cand = source_id(source) == cand
                prog = next(scores[(arena, is_cand)])
                games.append((arena, purpose))
                return dict(result(arena, progress=prog), id=f"w{len(games)}", seconds=seconds, purpose=purpose)

            model = Mock(model="unit-test", calls=0, input_tokens=0, output_tokens=0)
            with patch("lab.training.develop", return_value=(files, {})), patch("lab.training.play", referee_wobble), \
                 redirect_stdout(io.StringIO()):
                status = round_once(store, model, "standard", 1)
            self.assertEqual(status, "rejected")
            self.assertEqual(sum(1 for _, p in games if p == "comparison"), 16)
            self.assertEqual(sum(1 for _, p in games if p == "validation"), 0)

        # Scenario C (R118 pattern): Incumbent has 1 fluke collapse in Batch 1, but candidate truly beats it in Batch 2 too -> promoted!
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            files = {"player.py": "# real-r118\n", "build.sh": "true\n"}
            cand = source_id(files)
            scores = {
                ("A", False): iter([8.621, 8.621, 8.621, 8.621]),
                ("A", True): iter([8.621, 8.621, 8.621, 8.621]),
                ("B", False): iter([3.0, 7.285, 7.285, 7.285]),
                ("B", True): iter([8.57, 9.07, 8.57, 9.07]),
                ("V", False): iter([0.5, 0.5]),
                ("V", True): iter([0.5, 0.5]),
            }
            games = []

            def referee_real(source, arena, seconds, purpose, model):
                if purpose == "initial-practice":
                    return dict(result(arena, progress=1.0), id="init", seconds=seconds, purpose=purpose)
                is_cand = source_id(source) == cand
                prog = next(scores[(arena, is_cand)])
                games.append((arena, purpose))
                return dict(result(arena, progress=prog), id=f"r{len(games)}", seconds=seconds, purpose=purpose)

            model = Mock(model="unit-test", calls=0, input_tokens=0, output_tokens=0)
            with patch("lab.training.develop", return_value=(files, {})), patch("lab.training.play", referee_real), \
                 redirect_stdout(io.StringIO()):
                status = round_once(store, model, "standard", 1)
            self.assertEqual(status, "promoted")
            self.assertEqual(store.champion("standard"), cand)
            self.assertEqual(sum(1 for _, p in games if p == "comparison"), 16)
            self.assertEqual(sum(1 for _, p in games if p == "validation"), 4)
            latest = store.history("standard", 1)[0]
            self.assertTrue(latest["detail"]["training"]["confirmed"])

        # Scenario D (Severe per-arena tradeoff without breakthrough): Candidate drops A by -0.81 even in Batch 2 while gaining +1.2 on B (net +0.195 < 2.0) -> rejected!
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            files = {"player.py": "# tradeoff-bad\n", "build.sh": "true\n"}
            cand = source_id(files)
            scores = {
                ("A", False): iter([8.621, 8.621, 8.621, 8.621]),
                ("A", True): iter([7.811, 7.811, 7.811, 7.811]),
                ("B", False): iter([7.8, 7.8, 7.8, 7.8]),
                ("B", True): iter([9.0, 9.0, 9.0, 9.0]),
            }
            games = []

            def referee_tradeoff(source, arena, seconds, purpose, model):
                if purpose == "initial-practice":
                    return dict(result(arena, progress=1.0), id="init", seconds=seconds, purpose=purpose)
                is_cand = source_id(source) == cand
                prog = next(scores[(arena, is_cand)])
                games.append((arena, purpose))
                return dict(result(arena, progress=prog), id=f"t{len(games)}", seconds=seconds, purpose=purpose)

            model = Mock(model="unit-test", calls=0, input_tokens=0, output_tokens=0)
            with patch("lab.training.develop", return_value=(files, {})), patch("lab.training.play", referee_tradeoff), \
                 redirect_stdout(io.StringIO()):
                status = round_once(store, model, "standard", 1)
            self.assertEqual(status, "rejected")
            latest = store.history("standard", 1)[0]
            self.assertIn("regressed on an evaluation arena", latest["detail"]["reason"])

    def test_inconclusive_early_fallback_excluded_final_step_below_t_blocked_and_80kb_budget(self):
        from lab.training import initial_workspace_summary

        # 1. 70 kB modular champion (exceeding old 64 kB cap, e.g. R126 65.2 kB) fits completely inline.
        big_files = {
            "build.sh": "true\n",
            "player.py": "a" * 15000,
            "tools/__init__.py": "",
            "tools/combat.py": "b" * 8000,
            "tools/economy.py": "c" * 6000,
            "tools/feed.py": "d" * 21000,
            "tools/power.py": "e" * 5000,
            "tools/production.py": "f" * 6000,
            "tools/scan.py": "g" * 6000,
            "tools/state.py": "h" * 3000,
        }
        _, inline = initial_workspace_summary(big_files)
        self.assertEqual(set(inline.keys()), set(big_files.keys()))

        # 2. R124 pattern: 150s practice matching early incumbent 3.0 (before factories/units at 200s -> 7.811)
        #    must NOT be chosen as a fallback snapshot when later 240s practices regress!
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a_s = [
                base0,
                {**base0, "t": 150.0, "drills": 8, "smelters": 1, "power_gen": 29, "silicon": 50},  # 3.0
                {**base0, "t": 200.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3},  # 8.621
                {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 3},
            ]
            inc_b_s = [
                base0,
                {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 20},
                {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 20},
            ]
            r0, parent = store.begin("standard")
            c0 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            ra = write_match("m-a", "A", inc_a_s)
            rb = write_match("m-b", "B", inc_b_s)
            store.stage(r0, c0, {})
            store.finish(r0, "rejected", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "matches": (["m-a", "m-b"], ["m-a", "m-b"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            r1, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls_r124 = iter([
                tc("a1", "write", {"path": "player.py", "content": "# early-150s-stub\n"}),
                tc("a2", "practice", {"arena": "A", "seconds": 150}),  # 3.0 vs 3.0 at 150s (inconclusive!)
                tc("a3", "write", {"path": "player.py", "content": "# broken-240s\n"}),
                tc("a4", "practice", {"arena": "A", "seconds": 240}),  # 3.0 vs 8.621 (hard regressed!)
                tc("a5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies_r124 = iter([
                {"report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 50}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 3.0, "gains": {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 50}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel124:
                def completion(self, messages, tools=None):
                    return next(calls_r124)

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies_r124)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx:
                    develop(store, FakeModel124(), r1, "standard", parent, "ctx", max_steps=5)
            self.assertIn("working tree regressed in practice", str(ctx.exception))

            # 3. R119 S47->S48 pattern: scoring below time-matched incumbent with 0 new milestones
            #    must NOT slip through on final-step retry submit!
            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen2 = []
            calls_r119 = iter([
                tc("b1", "write", {"path": "player.py", "content": "# r119-below-t\n"}),
                tc("b2", "practice", {"arena": "A", "seconds": 240}),  # 7.811 vs 8.621 (0 new milestones)
                tc("b3", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # steps_left=1 -> refused
                tc("b4", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # steps_left=0 -> STILL refused!
            ])
            replies_r119 = iter([
                {"report": {"outcome": "timeout", "progress": 7.811, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 160, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel119:
                def completion(self, messages, tools=None):
                    seen2.append([dict(m) for m in messages])
                    return next(calls_r119)

            def fake_prac119(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies_r119)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac119), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx2:
                    develop(store, FakeModel119(), r2, "standard", parent, "ctx", max_steps=4)
            self.assertIn("working tree regressed in practice", str(ctx2.exception))
            fb_s3 = json.loads(seen2[3][-1]["content"])
            self.assertIn("below time-matched incumbent", fb_s3["result"]["error"])

    def test_stagnation_variance_range_no_gain_submit_guard_and_tool_arg_errors(self):
        from lab.training import workspace_call

        # 1. Missing required args on workspace tools raise clear ValueError hints, not raw KeyError.
        dev_mock = Mock()
        for bad_call, expected in (
            ({"tool": "edit", "path": "player.py", "old": "a"}, "edit requires 'path', 'old', and 'new'"),
            ({"tool": "edit", "path": "player.py", "new": "b"}, "edit requires 'path', 'old', and 'new'"),
            ({"tool": "write", "path": "player.py"}, "write requires 'path' and 'content'"),
            ({"tool": "read"}, "read requires 'path'"),
            ({"tool": "delete"}, "delete requires 'path'"),
            ({"tool": "shell"}, "shell requires 'command'"),
        ):
            with self.subTest(bad_call=bad_call), self.assertRaises(ValueError) as ctx:
                workspace_call(dev_mock, bad_call)
            self.assertIn(expected, str(ctx.exception))

        # 2. End-to-end develop():
        #    - Stagnation streak includes confirmation-rejected (+0.052) and dev-only (no-candidate) rejected rounds.
        #    - incumbent_baseline & baseline_delta expose progress_range / incumbent_at_practice_seconds_range & same_round_incumbent_practice.
        #    - Scoring within Arena B's historical 240s range [8.096..8.932] and tying same-round incumbent (8.776)
        #      does NOT falsely clear no_new_milestone_practices, and triggers overridable refused no-gain submit!
        #    - Exceeding Arena A's ceiling (8.285 > 7.811) submits cleanly on the first try.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a = [base0, {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 40, "units": 1}, {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 200, "units": 1}]
            inc_b_low = [base0, {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 5}, {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 8}]
            inc_b_high = [base0, {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 7, "graphite": 18}, {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 8, "graphite": 39}]
            cand_a_up = [base0, {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 200, "units": 2}]

            # Round A (R128 pattern): rejected in paired confirmation despite slightly positive vs_incumbent (+0.052)!
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# r128-confirm-reject\n"})
            ra_o = write_match("r1-oA", "A", inc_a)
            rb_o1 = write_match("r1-oB1", "B", inc_b_low)
            rb_o2 = write_match("r1-oB2", "B", inc_b_high)
            ra_n = write_match("r1-nA", "A", cand_a_up)
            rb_n1 = write_match("r1-nB1", "B", inc_b_low)
            rb_n2 = write_match("r1-nB2", "B", inc_b_low)
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "reason": "Candidate did not hold improvement in paired confirmation",
                "training": {
                    "incumbent": {"games": 3, "wins": 0, "losses": 0, "mean_progress": round((ra_o["progress"] + rb_o1["progress"] + rb_o2["progress"]) / 3, 3)},
                    "candidate": {"games": 3, "wins": 0, "losses": 0, "mean_progress": round((ra_n["progress"] + rb_n1["progress"] + rb_n2["progress"]) / 3, 3)},
                    "matches": (["r1-oA", "r1-oB1", "r1-oB2"], ["r1-nA", "r1-nB1", "r1-nB2"]),
                },
            })
            # Round B & C (R129/R130 pattern): dev-only rejected rounds without candidate.
            for reason in ("development budget finished: source unchanged", "development budget finished: working tree regressed in practice"):
                rx, _ = store.begin("standard")
                store.finish(rx, "rejected", {"reason": reason})
            # Round D (R131 pattern): exact tie rejected.
            r4, _ = store.begin("standard")
            c4 = store.version({"build.sh": "true\n", "player.py": "# r131-tie\n"})
            ra_o4 = write_match("r4-oA", "A", inc_a)
            rb_o4 = write_match("r4-oB", "B", inc_b_high)
            store.stage(r4, c4, {})
            store.finish(r4, "rejected", {
                "reason": "Candidate did not improve the matched comparison",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra_o4["progress"] + rb_o4["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra_o4["progress"] + rb_o4["progress"]) / 2, 3)},
                    "matches": (["r4-oA", "r4-oB"], ["r4-oA", "r4-oB"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            r5, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("s1", "practice", {"arena": "B", "seconds": 240}),  # incumbent B@240s -> 8.776
                tc("s2", "submit", {"hypothesis": "h"}),               # missing change/expected -> clear ValueError
                tc("s3", "write", {"path": "player.py", "content": "# r131-tie-cand\n"}),
                tc("s4", "practice", {"arena": "A", "seconds": 240}),  # A@240s -> 7.811 (tie)
                tc("s5", "practice", {"arena": "B", "seconds": 240}),  # B@240s -> 8.776 (within [8.096..8.932], ties same-round 8.776!)
                tc("s6", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # refused no-gain submit!
                tc("s7", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # 2nd call overrides cleanly!
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 8.776, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 6, "graphite": 20}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 7.811, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 40, "units": 1}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.776, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 6, "graphite": 21}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out_files, _ = develop(store, FakeModel(), r5, "standard", parent, "ctx", max_steps=10)

            self.assertEqual(out_files["player.py"], "# r131-tie-cand\n")
            init_payload = json.loads(seen[0][1]["content"])
            # Stagnation note must fire across all 4 consecutive rejected rounds (2 eval + 2 dev-only)!
            self.assertIn("stagnation_note", init_payload)
            self.assertIn("Last 4 rounds", init_payload["stagnation_note"])
            self.assertIn("2 evaluated with 0 new milestones, 2 ended in development", init_payload["stagnation_note"])
            # progress_range present on noisy arena B, absent on deterministic arena A.
            self.assertNotIn("progress_range", init_payload["incumbent_baseline"]["arenas"]["A"])
            self.assertEqual(init_payload["incumbent_baseline"]["arenas"]["B"]["progress_range"], [8.57, 9.07])
            # Missing submit args returned clean ValueError message.
            fb_bad_sub = json.loads(seen[2][-1]["content"])
            self.assertIn("submit requires 'hypothesis', 'change', and 'expected'", fb_bad_sub["result"]["error"])
            # Candidate B@240s practice shows historical range & same-round incumbent practice, AND keeps zero-gain warning!
            fb_cand_b = json.loads(seen[5][-1]["content"])
            bd_b = fb_cand_b["result"]["baseline_delta"]
            self.assertEqual(bd_b["incumbent_at_practice_seconds_range"], [8.096, 8.932])
            self.assertEqual(bd_b["same_round_incumbent_practice"], {"seconds": 240, "progress": 8.776})
            self.assertIn("2 modified practices unlocked 0 new milestones", fb_cand_b.get("warning", ""))
            # First submit attempt refused with no-gain diagnostic; second attempt overrides cleanly.
            fb_nogain = json.loads(seen[6][-1]["content"])
            self.assertIn("refused no-gain submit", fb_nogain["result"]["error"])
            self.assertIn("range 8.096..8.932", fb_nogain["result"]["error"])
            self.assertIn("same-round 8.776", fb_nogain["result"]["error"])

            # 3. Genuine gain exceeding incumbent ceiling (A=8.285 > 7.811) submits cleanly without no-gain refusal.
            r6, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls_gain = iter([
                tc("g1", "write", {"path": "player.py", "content": "# r128-a-gain\n"}),
                tc("g2", "practice", {"arena": "A", "seconds": 240}),  # A=8.285 > 7.811
                tc("g3", "practice", {"arena": "B", "seconds": 240}),  # B=8.776
                tc("g4", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies_gain = iter([
                {"report": {"outcome": "timeout", "progress": 8.285, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 40, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.776, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 89, "units": 6, "graphite": 21}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModelGain:
                def completion(self, messages, tools=None):
                    return next(calls_gain)

            def fake_prac_gain(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies_gain)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac_gain), redirect_stdout(io.StringIO()):
                gain_files, _ = develop(store, FakeModelGain(), r6, "standard", parent, "ctx", max_steps=10)
            self.assertEqual(gain_files["player.py"], "# r128-a-gain\n")

    def test_ro_2x_block_identical_shell_output_dedup_adaptive_temp_and_sample_timeout(self):
        from lab.arena import Arena
        from lab.model import Model

        # 1. Model.completion passes requested temperature into JSON payload.
        sent_payloads = []
        def fake_post(url, data, headers, timeout, opener=None):
            sent_payloads.append(json.loads(data.decode()))
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        with patch.dict("os.environ", {"SERPULO_LLM_API_KEY": "k", "SERPULO_LLM_ENDPOINT": "http://x", "SERPULO_LLM_MODEL": "m"}), \
             patch("lab.model.post", fake_post):
            mdl = Model()
            mdl.completion([{"role": "user", "content": "hi"}])
            mdl.completion([{"role": "user", "content": "hi"}], temperature=0.85)
        self.assertAlmostEqual(sent_payloads[0]["temperature"], 0.35)
        self.assertAlmostEqual(sent_payloads[1]["temperature"], 0.85)

        # 2. Arena.sample defaults to 20s timeout and honors explicit timeout.
        arena = Arena("A", Path("/tmp"))
        fake_server = Mock()
        seen_waits = []
        def fake_line(wait):
            seen_waits.append(wait)
            return None
        fake_server.line.side_effect = fake_line
        arena.server = fake_server
        with self.assertRaises(LabError):
            arena.sample()
        self.assertTrue(seen_waits and 18.0 <= seen_waits[0] <= 20.5)

        # 3. End-to-end develop():
        #    - 2x identical shell/read/game_spec is blocked immediately (never runs twice),
        #    - blocked_repeat_streak bumps temperature 0.35 -> 0.65 -> 0.85 -> 0.35 on recovery,
        #    - rewritten shell scripts producing identical >=80-char output omit body on 2x and block on 3x,
        #    - short (<80-char) shell outputs and workspace-mutating shell commands are NOT deduplicated/blocked.
        ascii_map = "\n".join(f"{y:2d} sss...B......sssssss..." for y in range(25))
        self.assertGreaterEqual(len(ascii_map), 80)

        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen_temps = []
            seen_msgs = []
            ws_runs = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            calls = iter([
                # S1-S3: identical shell call -> S1 runs, S2 blocked (temp next=0.65), S3 blocked (temp next=0.85)
                tc("c1", "shell", {"command": "echo map1"}),
                tc("c2", "shell", {"command": "echo map1"}),
                tc("c3", "shell", {"command": "echo map1"}),
                # S4: rewritten script returning SAME 600B ascii_map -> omitted on 2x + warning (temp next resets to default)
                tc("c4", "shell", {"command": "echo map2"}),
                # S5: 3rd rewritten script returning SAME 600B ascii_map -> blocked! (temp next=0.65)
                tc("c5", "shell", {"command": "echo map3"}),
                # S6: game_spec -> ok (resets temp to default & shell output streak)
                tc("c6", "game_spec", {"query": "units"}),
                # S7: identical game_spec -> blocked immediately at 2x! (temp next=0.65)
                tc("c7", "game_spec", {"query": "units"}),
                # S8-S10: 3 short (<80B) identical-output shell edits -> never deduplicated or blocked!
                tc("c8", "shell", {"command": "echo ok1"}),
                tc("c9", "shell", {"command": "echo ok2"}),
                tc("c10", "shell", {"command": "echo ok3"}),
                # S11-S12: workspace-mutating shell commands returning identical >=80B test output -> never blocked!
                tc("c11", "shell", {"command": "edit_and_test_1"}),
                tc("c12", "shell", {"command": "edit_and_test_2"}),
                # S13-S14: submit (soft unverified guard on S13, override on S14)
                tc("c13", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                tc("c14", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])

            class TempAwareModel:
                def completion(self, messages, tools=None, temperature=0.35):
                    seen_temps.append(temperature)
                    seen_msgs.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                ws_runs.append(call)
                cmd = call.get("command", "")
                if cmd.startswith("echo map"):
                    return ascii_map
                if cmd.startswith("echo ok"):
                    return "ok\n"
                if cmd.startswith("edit_and_test_"):
                    cur_state["files"]["player.py"] = f"# {cmd}\n"
                    return ascii_map
                return "ok\n"

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 redirect_stdout(io.StringIO()):
                files, _ = develop(store, TempAwareModel(), r1, "standard", parent, "ctx", max_steps=16)

            self.assertEqual(files["player.py"], "# edit_and_test_2\n")
            # echo map1 ran only ONCE (S1); S2 & S3 were blocked before workspace_call!
            self.assertEqual(sum(1 for c in ws_runs if c.get("command") == "echo map1"), 1)
            # Adaptive temperature schedule:
            # S1=0.35 (init), S2=0.35 (after S1 ok), S3=0.65 (after S2 blk1), S4=0.85 (after S3 blk2),
            # S5=0.35 (after S4 non-blocked omit), S6=0.65 (after S5 blk1), S7=0.35 (after S6 ok),
            # S8=0.65 (after S7 game_spec 2x blk1), S9=0.35 (after S8 ok)
            self.assertEqual(seen_temps[:9], [0.35, 0.35, 0.65, 0.85, 0.35, 0.65, 0.35, 0.65, 0.35])
            # Check S2 blocked 2x shell, S4 omitted identical output + warned, S5 blocked 3x identical output, S7 blocked 2x game_spec.
            fb2 = json.loads(seen_msgs[2][-1]["content"])
            self.assertIn("blocked repeated identical shell call (2x in a row)", fb2["result"]["error"])
            fb4 = json.loads(seen_msgs[4][-1]["content"])
            self.assertIn("identical", fb4["result"])
            self.assertIn("omitted", fb4["result"])
            self.assertIn("2 consecutive shell commands produced identical output", fb4.get("warning", ""))
            fb5 = json.loads(seen_msgs[5][-1]["content"])
            self.assertIn("blocked repetitive shell output (3x consecutive shell calls", fb5["result"]["error"])
            fb7 = json.loads(seen_msgs[7][-1]["content"])
            self.assertIn("blocked repeated identical game_spec call (2x in a row)", fb7["result"]["error"])
            # Short outputs (S8-S10) and workspace-mutating shells (S11-S12) returned full output without omission/blocking.
            fb10 = json.loads(seen_msgs[10][-1]["content"])
            self.assertEqual(fb10["result"], "ok\n")
            fb12 = json.loads(seen_msgs[12][-1]["content"])
            self.assertEqual(fb12["result"], ascii_map)

    def test_120kb_inline_budget_omitted_sources_and_parametric_cycle_guard(self):
        from lab.training import _call_template, _detect_template_cycle, initial_workspace_summary

        # 1. 90 kB champion (larger than old 80 kB cap, e.g. R143 86.2 kB) fits completely inline.
        med_files = {
            "build.sh": "true\n",
            "player.py": "a" * 20000,
            "tools/feed.py": "f" * 40000,
            "tools/production.py": "p" * 15000,
            "tools/scan.py": "s" * 10000,
            "tools/state.py": "t" * 5000,
        }
        _, med_inline = initial_workspace_summary(med_files)
        self.assertEqual(set(med_inline.keys()), set(med_files.keys()))

        # 2. >120 kB champion omits overflow files and exposes omitted_sources + omitted_sources_note in init_payload.
        huge_files = {
            "build.sh": "true\n",
            "player.py": "a" * 25000,
            "tools/alpha.py": "x" * 50000,
            "tools/beta.py": "y" * 40000,
            "tools/scan.py": "s" * 12000,
            "tools/state.py": "t" * 4000,
        }
        _, huge_inline = initial_workspace_summary(huge_files)
        # 5 + 25000 + 50000 + 40000 = 115005 -> tools/scan.py (12000) skipped, tools/state.py (4000) still fits!
        self.assertNotIn("tools/scan.py", huge_inline)
        self.assertIn("tools/state.py", huge_inline)

        # 3. _detect_template_cycle catches period-2/3 parametric cycles without colliding with period-1 or read ranges.
        self.assertIsNone(_detect_template_cycle(["A", "A", "A", "A"], "A"))
        self.assertEqual(_detect_template_cycle(["T", "P", "T", "P"], "T"), ("warn", 2, 3))
        self.assertEqual(_detect_template_cycle(["T", "P", "T", "P", "T", "P"], "T"), ("block", 2, 4))
        self.assertEqual(_detect_template_cycle(["A", "B", "C", "A", "B", "C"], "A"), ("warn", 3, 3))
        self.assertEqual(_detect_template_cycle(["A", "B", "C", "A", "B", "C", "A", "B", "C"], "A"), ("block", 3, 4))
        t1 = _call_template({"tool": "shell", "command": "if d > 7:\n    best = p\n# 0c0)"}, "s1")
        t2 = _call_template({"tool": "shell", "command": "if d > 4:\n  best = p\n# 0c0000)"}, "s2")
        self.assertEqual(t1, t2)
        r1 = _call_template({"tool": "read", "path": "player.py", "start_line": 1, "end_line": 50}, "r1")
        r2 = _call_template({"tool": "read", "path": "player.py", "start_line": 51, "end_line": 100}, "r2")
        self.assertNotEqual(r1, r2)

        # 4. End-to-end develop(): R143-style shell(decay N) -> practice(A) warns on cycle 3, blocks on cycle 4,
        #    keeps blocking stubborn retries (bumping temperature 0.65 -> 0.85), and recovers cleanly on new action.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            parent = store.version(huge_files)
            round_id, _ = store.begin("standard")
            cur_state = {"files": dict(huge_files)}
            seen_temps = []
            seen_msgs = []
            shell_runs = []

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def patch_cmd(thresh, zeros, spaces):
                return f"python3 -c 'limit={thresh}; {' ' * spaces}x=1 # 0c{zeros}'"

            calls = iter([
                # Cycle 1
                tc("c1", "shell", {"command": patch_cmd(10, "0", 4)}),
                tc("c2", "practice", {"arena": "A", "seconds": 240}),
                # Cycle 2
                tc("c3", "shell", {"command": patch_cmd(7, "00", 3)}),
                tc("c4", "practice", {"arena": "A", "seconds": 240}),
                # Cycle 3 -> warns on S5!
                tc("c5", "shell", {"command": patch_cmd(5, "000", 2)}),
                tc("c6", "practice", {"arena": "A", "seconds": 240}),
                # Cycle 4 -> BLOCKED on S7! (temp next = 0.65)
                tc("c7", "shell", {"command": patch_cmd(4, "0000", 1)}),
                # Stubborn retry with new number -> STILL BLOCKED on S8! (temp next = 0.85)
                tc("c8", "shell", {"command": patch_cmd(3, "00000", 1)}),
                # Breaks out via practice(B, 240) -> succeeds, resets temp to 0.35!
                tc("c9", "practice", {"arena": "B", "seconds": 240}),
                # Clean submit
                tc("c10", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])

            class TempModel:
                def completion(self, messages, tools=None, temperature=0.35):
                    seen_temps.append(temperature)
                    seen_msgs.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                shell_runs.append(call["command"])
                cur_state["files"]["player.py"] = cur_state["files"]["player.py"] + f"\n# {len(shell_runs)}"
                return "ok\n"

            def fake_practice(dev, model, alias, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append(f"p-{len(practices)}")
                return {
                    "version": ver,
                    "report": {
                        "outcome": "timeout", "progress": 8.8, "duration": float(duration),
                        "accepted_actions": 50, "gains": {"drills": 4, "units": 2},
                    },
                }

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_practice), redirect_stdout(io.StringIO()):
                files, _ = develop(store, TempModel(), round_id, "standard", parent, "ctx", max_steps=12)

            init_payload = json.loads(seen_msgs[0][1]["content"])
            self.assertEqual(init_payload["omitted_sources"], ["tools/scan.py"])
            self.assertIn("omitted_sources_note", init_payload)
            # Only the first 3 shell patches ran; S7 and S8 were blocked before workspace_call!
            self.assertEqual(len(shell_runs), 3)
            self.assertIn("# 3", files["player.py"])
            self.assertNotIn("# 4", files["player.py"])
            # S5 warned on 3rd parametric cycle; S7 & S8 blocked on 4th cycle and retry.
            fb5 = json.loads(seen_msgs[5][-1]["content"])
            self.assertIn("Repeated nearly-identical 2-step tool-call cycle", fb5.get("warning", ""))
            fb7 = json.loads(seen_msgs[7][-1]["content"])
            self.assertIn("blocked repetitive 2-step parametric tool-call loop", fb7["result"]["error"])
            fb8 = json.loads(seen_msgs[8][-1]["content"])
            self.assertIn("blocked repetitive 2-step parametric tool-call loop", fb8["result"]["error"])
            # Temperature escalated after S7 (0.65) and S8 (0.85), then reset on S10 (0.35) after S9 practice(B).
            self.assertEqual(seen_temps, [0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.65, 0.85, 0.35])

    def test_practice_log_caps_truncation_notice_damage_baseline_and_regression_tuning(self):
        from lab.training import _is_practice_regression, practice as run_practice

        # 1. practice() preserves full 180 KB trace.jsonl (including early failed_actions) and flags truncated_logs when exceeded.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            match_id = "m-big-trace"
            mdir = Path(temp) / "matches" / match_id
            mdir.mkdir(parents=True)
            early_err = json.dumps({"t": 4.16, "request": {"op": "build", "x": 1, "y": 2}, "reply": {"error": "invalid placement"}})
            ok_line = json.dumps({"t": 200.0, "request": {"op": "deposit", "x": 1, "y": 2}, "reply": {"accepted": True}})
            # ~180 KB trace.jsonl (> old 48 KB cap, < new 512 KB cap) + ~300 KB player.log (> new 256 KB cap).
            trace_lines = [early_err] + [ok_line] * 1800
            (mdir / "trace.jsonl").write_text("\n".join(trace_lines) + "\n")
            (mdir / "observations.jsonl").write_text('{"t":1.0,"request":{"op":"self"},"reply":{}}\n')
            (mdir / "player.log").write_text(("log-line-0123456789\n") * 15000)

            copied = {}
            dev = Mock()
            dev.snapshot.return_value = {"build.sh": "true\n", "player.py": "pass\n"}
            def fake_exec(cmd, text=""):
                copied[cmd[-1]] = text
                return ""
            dev.exec.side_effect = fake_exec

            fake_report = {"id": match_id, "outcome": "timeout", "progress": 9.3, "gains": {"units": 8}}
            practices = []
            with patch("lab.training.play", return_value=fake_report):
                fb = run_practice(dev, None, "B", 480, practices, store)

            self.assertIn("invalid placement", copied["/tmp/last-actions.jsonl"])
            self.assertEqual(len(fb["failed_actions"]), 1)
            self.assertEqual(fb["failed_actions"][0]["t"], 4.16)
            self.assertIn("truncated_logs", fb)
            self.assertNotIn("trace.jsonl", fb["truncated_logs"])
            self.assertIn("player.log", fb["truncated_logs"])
            self.assertIn("kept last", fb["truncated_logs"]["player.log"])

        # 2. _is_practice_regression ignores tiny sub-0.15 fractional enemy_damage noise, but still catches real damage drops.
        self.assertFalse(_is_practice_regression({
            "seconds": 480, "progress": 9.07, "incumbent_at_t": 9.086,
            "missed_expected": ["enemy_base_damage"], "unlocked": [], "not_yet_hit": ["enemy_base_damage"],
        }))
        self.assertTrue(_is_practice_regression({
            "seconds": 480, "progress": 9.07, "incumbent_at_t": 14.07,
            "missed_expected": ["enemy_base_damage"], "unlocked": [], "not_yet_hit": ["enemy_base_damage"],
        }))

        # 3. End-to-end develop():
        #    (a) R152 S30->S33 pattern: unlocking enemy_base_damage & beating incumbent (9.288 vs 9.07) while missing graphite
        #        emits constructive margin hint without bumping regression_streak, so a following dip does not push restore_champion.
        #    (b) R153 pattern: incumbent_baseline exposes max_enemy_base_damage; tiny 0.0006 enemy_base_damage noise on B (9.07 vs 9.086)
        #        does NOT warn or hard-block submit when A improves.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a = [base0, {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 180, "graphite": 1, "units": 2}]
            inc_b_r151 = [base0, {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "graphite": 18, "units": 8}]
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            ra = write_match("m1-a", "A", inc_a)
            rb = write_match("m1-b", "B", inc_b_r151)
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "matches": (["m1-a", "m1-b"], ["m1-a", "m1-b"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("a1", "write", {"path": "player.py", "content": "# r152-s30\n"}),
                tc("a2", "practice", {"arena": "B", "seconds": 480}),  # 9.288 (ebd=0.0287, gr=0) -> beat incumbent!
                tc("a3", "write", {"path": "player.py", "content": "# r152-s33\n"}),
                tc("a4", "practice", {"arena": "B", "seconds": 480}),  # 8.686 (ebd=0.0046, gr=0) -> streak=1, NOT 2!
                tc("a5", "write", {"path": "player.py", "content": "# r152-s35\n"}),
                tc("a6", "practice", {"arena": "B", "seconds": 480}),  # 9.345 (ebd=0.011, gr=18)
                tc("a7", "practice", {"arena": "A", "seconds": 480}),  # 8.785
                tc("a8", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 9.288, "enemy_base_damage": 0.0287, "gains": {"drills": 3, "smelters": 1, "factories": 1, "power_gen": 132, "units": 8, "graphite": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.686, "enemy_base_damage": 0.0046, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 170, "units": 8, "graphite": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.345, "enemy_base_damage": 0.011, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "units": 8, "graphite": 18}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.785, "enemy_base_damage": 0.0, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 186, "graphite": 1, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel1:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out_files, _ = develop(store, FakeModel1(), r2, "standard", parent, "ctx", max_steps=12)

            self.assertEqual(out_files["player.py"], "# r152-s35\n")
            fb_s30 = json.loads(seen[2][-1]["content"])
            self.assertIn("unlocked ['enemy_base_damage'] and beat incumbent", fb_s30.get("warning", ""))
            self.assertIn("recovering them would add even more margin", fb_s30.get("warning", ""))
            self.assertNotIn("verify this is not a regression", fb_s30.get("warning", ""))
            fb_s33 = json.loads(seen[4][-1]["content"])
            self.assertNotIn("consecutive regressed practices", fb_s33.get("warning", ""))
            self.assertNotIn("restore_champion", fb_s33.get("warning", ""))

            # Part (b): Promote a champion with tiny 0.0006 enemy_base_damage on B (9.086);
            # verify incumbent_baseline exposes max_enemy_base_damage and 2x B=9.07 (ebd=0) + A gain submits cleanly!
            inc_b_tiny = [base0, {**base0, "t": 480.0, "enemy_base_hp": 99940, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "graphite": 18, "units": 8}]
            r3, _ = store.begin("standard")
            champ2 = store.version({"build.sh": "true\n", "player.py": "# champ-ebd\n"})
            ra2 = write_match("m2-a", "A", inc_a)
            rb2 = write_match("m2-b", "B", inc_b_tiny)
            store.stage(r3, champ2, {})
            store.finish(r3, "promoted", {
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra2["progress"] + rb2["progress"]) / 2, 3)},
                    "matches": (["m1-a", "m1-b"], ["m2-a", "m2-b"]),
                },
            })

            r4, parent2 = store.begin("standard")
            self.assertEqual(parent2, champ2)
            cur_state = {"files": dict(store.files(parent2))}
            seen2 = []
            calls2 = iter([
                tc("b1", "write", {"path": "player.py", "content": "# r153-gain-a\n"}),
                tc("b2", "practice", {"arena": "B", "seconds": 480}),  # 9.07 (ebd=0 vs tiny 0.0006)
                tc("b3", "practice", {"arena": "B", "seconds": 480}),  # 9.07 again
                tc("b4", "practice", {"arena": "A", "seconds": 480}),  # 10.5 (strong A gain!)
                tc("b5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies2 = iter([
                {"report": {"outcome": "timeout", "progress": 9.07, "enemy_base_damage": 0.0, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "units": 8, "graphite": 18}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.07, "enemy_base_damage": 0.0, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "units": 8, "graphite": 18}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 10.5, "enemy_base_damage": 0.05, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 186, "graphite": 1, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel2:
                def completion(self, messages, tools=None):
                    seen2.append([dict(m) for m in messages])
                    return next(calls2)

            def fake_prac2(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies2)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac2), redirect_stdout(io.StringIO()):
                out_files2, _ = develop(store, FakeModel2(), r4, "standard", parent2, "ctx", max_steps=10)

            self.assertEqual(out_files2["player.py"], "# r153-gain-a\n")
            init2 = json.loads(seen2[0][1]["content"])
            self.assertEqual(init2["incumbent_baseline"]["arenas"]["B"]["max_enemy_base_damage"], 0.0006)
            self.assertNotIn("max_enemy_core_damage", init2["incumbent_baseline"]["arenas"]["B"])
            self.assertNotIn("max_enemy_base_damage", init2["incumbent_baseline"]["arenas"]["A"])
            fb_b1 = json.loads(seen2[2][-1]["content"])
            self.assertNotIn("verify this is not a regression", fb_b1.get("warning", ""))

    def test_same_round_incumbent_tolerance_and_duration_matching(self):
        from lab.arena import summarize
        from lab.records import Store
        from lab.training import develop

        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            # Historical incumbent B at 240s: mean 8.651 [range 8.276..8.776], at 480s: 9.07.
            inc_b_lo = [
                base0,
                {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "graphite": 0, "units": 6},
                {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "graphite": 18, "units": 8},
            ]
            inc_b_hi = [
                base0,
                {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "graphite": 8, "units": 6},
                {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 125, "graphite": 18, "units": 8},
            ]
            inc_a = [
                base0,
                {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 20, "graphite": 3, "units": 2},
                {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 170, "graphite": 20, "units": 3},
            ]
            r1, parent = store.begin("standard")
            c1 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            ra1 = write_match("m1-a1", "A", inc_a)
            rb1 = write_match("m1-b1", "B", inc_b_lo)
            rb2 = write_match("m1-b2", "B", inc_b_hi)
            rb3 = write_match("m1-b3", "B", inc_b_hi)
            rb4 = write_match("m1-b4", "B", inc_b_hi)
            store.stage(r1, c1, {})
            store.finish(r1, "rejected", {
                "training": {
                    "incumbent": {"games": 5, "wins": 0, "losses": 0, "mean_progress": 8.9},
                    "candidate": {"games": 5, "wins": 0, "losses": 0, "mean_progress": 8.8},
                    "matches": (["m1-a1", "m1-b1", "m1-b2", "m1-b3", "m1-b4"], ["m1-a1", "m1-b1", "m1-b2", "m1-b3", "m1-b4"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            # Part 1 (R159 S19/S39 pattern):
            # - Incumbent practices B@240s -> 9.07 (high roll above historical 8.651 [8.276..8.776]).
            # - Candidate 1 misses graphite -> 8.276 (regression_streak=1).
            # - Candidate 2 recovers all milestones -> 8.932 (-0.138 vs 9.07, within 0.15 tolerance):
            #     must NOT warn regression, must RESET regression_streak=0, yet keep same-round 9.07 in baseline_delta
            #     and keep no-gain submit guard active.
            # - Candidate 3 drops > 0.15 below same-round 9.07 -> 8.776 (-0.294):
            #     MUST warn same-round regression (streak=1, NOT 2, proving Candidate 2 reset the streak!).
            # - Candidate 4 unlocks enemy_base_damage & scores 9.05 (-0.02 vs 9.07, misses graphite):
            #     net_gain_with_unlock holds (within 0.15 tolerance), emits constructive hint without regression warning!
            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("s1", "practice", {"arena": "B", "seconds": 240}),  # incumbent high roll 9.07
                tc("s2", "write", {"path": "player.py", "content": "# c1-miss\n"}),
                tc("s3", "practice", {"arena": "B", "seconds": 240}),  # 8.276 (missed graphite, streak=1)
                tc("s4", "write", {"path": "player.py", "content": "# c2-recover-8932\n"}),
                tc("s5", "practice", {"arena": "B", "seconds": 240}),  # 8.932 (-0.138 vs 9.07 -> clean, streak=0!)
                tc("s6", "practice", {"arena": "A", "seconds": 240}),  # 8.785 (tie)
                tc("s7", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # refused no-gain (same-round 9.07)
                tc("s8", "write", {"path": "player.py", "content": "# c3-drop-8776\n"}),
                tc("s9", "practice", {"arena": "B", "seconds": 240}),  # 8.776 (-0.294 vs 9.07 -> warns same-round, streak=1!)
                tc("s10", "write", {"path": "player.py", "content": "# c4-unlock-905\n"}),
                tc("s11", "practice", {"arena": "B", "seconds": 240}),  # 9.05 (ebd unlock, missed graphite, within 0.15 of 9.07)
                tc("s12", "practice", {"arena": "A", "seconds": 240}),  # 8.785
                tc("s13", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 9.07, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 8, "graphite": 11}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.276, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 6, "graphite": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.932, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 209, "units": 7, "graphite": 13}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.785, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 20, "graphite": 3, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.776, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 6, "graphite": 10}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.05, "enemy_base_damage": 0.02, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 8, "graphite": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.785, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 20, "graphite": 3, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel1:
                def completion(self, messages, tools=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_prac1(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac1), redirect_stdout(io.StringIO()):
                out_files, _ = develop(store, FakeModel1(), r2, "standard", parent, "ctx", max_steps=16)

            self.assertEqual(out_files["player.py"], "# c4-unlock-905\n")
            # S5 (8.932 vs same-round 9.07): no regression warning, same_round still exposed in baseline_delta.
            fb_s5 = json.loads(seen[5][-1]["content"])
            self.assertNotIn("verify this is not a regression", fb_s5.get("warning", ""))
            self.assertNotIn("consecutive regressed practices", fb_s5.get("warning", ""))
            self.assertEqual(fb_s5["result"]["baseline_delta"]["same_round_incumbent_practice"], {"seconds": 240, "progress": 9.07})
            # S7 submit still refused as no-gain because 8.932 did not beat same-round 9.07 ceiling.
            fb_s7 = json.loads(seen[7][-1]["content"])
            self.assertIn("refused no-gain submit", fb_s7["result"]["error"])
            self.assertIn("same-round 9.07", fb_s7["result"]["error"])
            # S9 (8.776 vs same-round 9.07, -0.294 > 0.15): warns same-round regression with streak=1 (NOT 2!).
            fb_s9 = json.loads(seen[9][-1]["content"])
            self.assertIn("vs same-round incumbent practice 9.07", fb_s9.get("warning", ""))
            self.assertNotIn("consecutive regressed practices", fb_s9.get("warning", ""))
            # S11 (9.05 with enemy_base_damage unlock, within 0.15 of 9.07): constructive hint, no regression warning.
            fb_s11 = json.loads(seen[11][-1]["content"])
            self.assertIn("unlocked ['enemy_base_damage'] and beat incumbent", fb_s11.get("warning", ""))
            self.assertNotIn("verify this is not a regression", fb_s11.get("warning", ""))

            # Part 2: Longer same-round incumbent practice (B@480s=9.07) must NOT raise B@240s ceiling above historical 8.776!
            r3, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls2 = iter([
                tc("d1", "practice", {"arena": "B", "seconds": 480}),  # incumbent 480s = 9.07
                tc("d2", "write", {"path": "player.py", "content": "# faster-240s\n"}),
                tc("d3", "practice", {"arena": "B", "seconds": 240}),  # 8.95 beats historical 240s max 8.776!
                tc("d4", "practice", {"arena": "A", "seconds": 240}),  # 8.785
                tc("d5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # should submit without no-gain refusal!
            ])
            replies2 = iter([
                {"report": {"outcome": "timeout", "progress": 9.07, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 8, "graphite": 18}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.95, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 7, "graphite": 13}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.785, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 20, "graphite": 3, "units": 2}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel2:
                def completion(self, messages, tools=None):
                    return next(calls2)

            def fake_prac2(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies2)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac2), redirect_stdout(io.StringIO()):
                out_files2, _ = develop(store, FakeModel2(), r3, "standard", parent, "ctx", max_steps=10)
            self.assertEqual(out_files2["player.py"], "# faster-240s\n")

    def test_protocol_documents_exact_playerio_semantics_and_loop_blocks_steer_off_shell(self):
        from lab.training import PROTOCOL
        # Exact bridge/PlayerIO.java semantics documented without map-specific assumptions.
        self.assertIn('self: team, dead,', PROTOCOL)
        self.assertIn('NOT "enemy"/"own"', PROTOCOL)
        self.assertIn('row["team"] != self()["team"]', PROTOCOL)
        self.assertIn('power-node links are not exposed here', PROTOCOL)
        self.assertIn('linkX/linkY(item bridge only)', PROTOCOL)
        self.assertIn('power nodes TOGGLE the link', PROTOCOL)
        self.assertIn('attack=True targets a visible enemy building', PROTOCOL)

        # Read-only loop block explicitly tells the developer to use edit/write (not shell).
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            r1, parent = store.begin("standard")

            class FakeWorker:
                def __init__(self, files, **kw):
                    self.files = dict(files)
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(self.files)
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            seq = [tc(f"r{k}", "read", {"path": "player.py", "start_line": k + 1, "end_line": k + 2}) for k in range(20)]
            seq.append(tc("s21", "shell", {"command": "echo edit_attempt"}))
            seq.extend(tc(f"r_end{k}", "read", {"path": "player.py", "start_line": 50 + k, "end_line": 51 + k}) for k in range(6))
            calls = iter(seq)
            seen = []

            class FakeModel:
                def completion(self, messages, tools=None, temperature=None):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", return_value="line\n"), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError):
                    develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=30)
            fb21 = json.loads(seen[21][-1]["content"])
            self.assertIn("blocked prolonged read-only loop", fb21["result"]["error"])
            self.assertIn("use the edit/write tool (not shell)", fb21["result"]["error"])

    def test_cached_sample_retry_stale_skip_and_eval_infra_retry(self):
        # 1. Arena.sample() with pre-defined __serpuloSample(seq) uses sequenced tags,
        #    retries once on silent timeout, and ignores stale late responses from prior seqs.
        arena = Arena("A", Path("/tmp"))
        arena._sample_ready = True
        fake_server = Mock()
        sent = []
        fake_server.send.side_effect = sent.append
        p1 = json.dumps({"team": 1, "players": 1, "wave": 1})
        p2 = json.dumps({"team": 1, "players": 1, "wave": 2})
        # Call 1 (seq=1): first attempt silent (None), second attempt returns DATA#1.
        # Call 2 (seq=2): stale late DATA#1 arrives first, then real DATA#2.
        lines = iter([
            None,
            f"[12-12-2026 05:47:01] [I] {arena.marker}DATA#1 {p1}",
            f"[12-12-2026 05:47:02] [I] {arena.marker}DATA#1 {p1}",
            f"[12-12-2026 05:47:03] [I] {arena.marker}DATA#2 {p2}",
            "java.lang.RuntimeException: boom",
        ])
        fake_server.line.side_effect = lambda wait: next(lines, None)
        arena.server = fake_server

        snap1 = arena.sample(timeout=1.0)
        self.assertEqual(snap1["wave"], 1)
        self.assertEqual(sent, ["js __serpuloSample(1)", "js __serpuloSample(1)"])

        snap2 = arena.sample(timeout=1.0)
        self.assertEqual(snap2["wave"], 2)
        self.assertEqual(sent[-1], "js __serpuloSample(2)")

        # Server Exception fails immediately without retrying.
        with self.assertRaisesRegex(LabError, "server observation failed"):
            arena.sample(timeout=1.0)
        self.assertEqual(sent.count("js __serpuloSample(3)"), 1)

        # Persistent silence raises timeout after 1+retries attempts.
        with self.assertRaisesRegex(LabError, "server observation timed out"):
            arena.sample(timeout=1.0)
        self.assertEqual(sent.count("js __serpuloSample(4)"), 2)

        # 2. Parallel compare() retries a single transient infra LabError without aborting siblings,
        #    while persistent infra failure still aborts, and CandidateMatchError is never retried.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), \
             patch("lab.training.EVAL_INFRA_RETRY_DELAY", 0.0):
            store = Store()
            self.addCleanup(store.db.close)
            cand = store.version({"player.py": "pass", "build.sh": "true"})
            lock = threading.Lock()

            # 2a. One transient timeout on incumbent arena B recovers on retry.
            flaked = {"done": False}
            calls = []
            def flaky_play(files, alias, seconds, purpose, model, abort=None):
                is_cand = source_id(files) == cand
                with lock:
                    calls.append((alias, is_cand))
                    if not is_cand and alias == "B" and not flaked["done"]:
                        flaked["done"] = True
                        raise LabError("server observation timed out")
                    idx = len(calls)
                return dict(result(alias, progress=5 if is_cand else 1), id=f"ok-{idx}", seconds=seconds, purpose=purpose)

            buf = io.StringIO()
            with patch("lab.training.play", flaky_play), redirect_stdout(buf):
                verdict, info = compare(store, None, 1, (store.seed, cand), ("A", "B"), 60, 2, "comparison", jobs=3)
            self.assertEqual(verdict, 1)
            self.assertEqual(info["incumbent"]["games"], 4)
            self.assertEqual(info["candidate"]["games"], 4)
            self.assertEqual(len(calls), 9)  # 8 matches + 1 retried match
            self.assertIn("retrying comparison B", buf.getvalue())

            # 2b. Persistent infra error fails after exhausting retries and aborts remaining matches.
            fail_calls = []
            def dead_play(files, alias, seconds, purpose, model, abort=None):
                with lock:
                    fail_calls.append(alias)
                raise LabError("server observation timed out")

            with patch("lab.training.play", dead_play), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(LabError, "server observation timed out"):
                    compare(store, None, 1, (store.seed, cand), ("A", "B"), 60, 2, "comparison", jobs=2)
            self.assertGreaterEqual(len(fail_calls), 2)
            self.assertLess(len(fail_calls), 16)

            # 2c. CandidateMatchError is never retried.
            cand_calls = []
            def bad_cand_play(files, alias, seconds, purpose, model, abort=None):
                is_cand = source_id(files) == cand
                with lock:
                    cand_calls.append((alias, is_cand))
                if is_cand:
                    raise CandidateMatchError("bad-c", "kicked")
                return dict(result(alias, progress=1), id="inc", seconds=seconds, purpose=purpose)

            with patch("lab.training.play", bad_cand_play), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateMatchError):
                    compare(store, None, 1, (store.seed, cand), ("A",), 60, 1, "comparison", jobs=1)
            self.assertEqual(sum(1 for _, is_c in cand_calls if is_c), 1)

            # 2d. practice() retries transient infra LabError once and succeeds, but does not retry CandidateMatchError.
            with patch("lab.training.DATA", Path(temp)):
                dev, ids = Mock(), []
                dev.snapshot.return_value = {"player.py": "pass", "build.sh": "true"}
                store_mock = Mock()
                store_mock.version.return_value = "v-prac"
                p_attempts = {"n": 0}
                def flaky_prac(*args, **kwargs):
                    p_attempts["n"] += 1
                    if p_attempts["n"] == 1:
                        raise LabError("server observation timed out")
                    return {"id": "p-ok", "outcome": "timeout", "progress": 1.0}
                with patch("lab.training.play", flaky_prac), redirect_stdout(io.StringIO()):
                    fb = practice(dev, None, "A", 10, ids, store_mock)
                self.assertEqual(p_attempts["n"], 2)
                self.assertEqual(ids, ["p-ok"])
                self.assertEqual(fb["report"]["progress"], 1.0)


class TeamFilterAndSubmitHardeningTests(unittest.TestCase):
    def test_player_broker_rejects_invalid_team_filters_and_allows_vanilla_teams(self):
        fake_arena = Mock()
        fake_events = Mock()
        fake_arena.call.return_value = {"rows": [], "total": 0}
        broker = PlayerBroker(fake_arena, fake_events)

        for bad_req in (
            {"op": "buildings", "team": "enemy"},
            {"op": "units", "team": "enemy"},
            {"op": "units", "team": "own"},
            {"op": "units", "team": ""},
            {"op": "buildings", "team": "team#256"},
            {"op": "buildings", "team": 123},
        ):
            reply = broker.request(bad_req)
            self.assertIn("error", reply, bad_req)
            self.assertIn("invalid team filter", reply["error"])
            self.assertLessEqual(len(reply["error"]), 140)
        self.assertEqual(fake_arena.call.call_count, 0)
        self.assertGreaterEqual(sum(broker.errors.values()), 6)

        for ok_req in (
            {"op": "units", "limit": 64},
            {"op": "buildings", "limit": 64},
            {"op": "buildings", "team": ""},
            {"op": "units", "team": "sharded"},
            {"op": "buildings", "team": "crux"},
            {"op": "buildings", "team": "derelict"},
            {"op": "units", "team": "team#0"},
            {"op": "buildings", "team": "team#255"},
        ):
            reply = broker.request(ok_req)
            self.assertNotIn("error", reply, ok_req)
        self.assertEqual(fake_arena.call.call_count, 8)

    def test_observation_buffer_separates_team_filters_for_units_and_buildings(self):
        buf = ObservationBuffer()
        self.assertTrue(buf.record({"op": "buildings", "limit": 64}, {"total": 5}, now=1.0, elapsed=1.0))
        self.assertTrue(buf.record({"op": "buildings", "team": "sharded"}, {"total": 2}, now=1.1, elapsed=1.1))
        self.assertTrue(buf.record({"op": "units", "limit": 64}, {"total": 3}, now=1.2, elapsed=1.2))
        self.assertTrue(buf.record({"op": "units", "team": "sharded"}, {"total": 1}, now=1.3, elapsed=1.3))
        # Identical filter within 0.5s is still throttled.
        self.assertFalse(buf.record({"op": "units", "team": "sharded"}, {"total": 1}, now=1.4, elapsed=1.4))
        entries = [json.loads(line) for line in buf.lines()]
        self.assertEqual(len(entries), 4)
        self.assertEqual([e["request"].get("team") for e in entries], [None, "sharded", None, "sharded"])

    def test_single_arena_submit_non_overridable_and_nogain_shows_eval_score(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a = [base0, {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 3}, {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4}]
            inc_b = [base0, {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 6}, {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8}]
            r0, parent = store.begin("standard")
            c0 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            ra = write_match("r0-oA", "A", inc_a)
            rb = write_match("r0-oB", "B", inc_b)
            store.stage(r0, c0, {})
            store.finish(r0, "rejected", {
                "reason": "tie",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "matches": (["r0-oA", "r0-oB"], ["r0-oA", "r0-oB"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            # Case 1: Defying single-arena submit refusal with 0 gain cannot override and rejects at step limit (0 wasted evals).
            r1, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen1 = []
            calls1 = iter([
                tc("s1", "write", {"path": "player.py", "content": "# single-arena-defy\n"}),
                tc("s2", "practice", {"arena": "B", "seconds": 240}),
                tc("s3", "submit", {"hypothesis": "h1", "change": "c1", "expected": "e1"}),
                tc("s4", "submit", {"hypothesis": "h1b", "change": "c1", "expected": "e1"}),
                tc("s5", "submit", {"hypothesis": "h1c", "change": "c1", "expected": "e1"}),
            ])
            prac_b = {"report": {"outcome": "timeout", "progress": 8.776, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 6}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}}

            class FakeModel1:
                def completion(self, messages, tools=None, **kw):
                    seen1.append([dict(m) for m in messages])
                    return next(calls1)

            def fake_prac1(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **prac_b}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac1), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx1:
                    develop(store, FakeModel1(), r1, "standard", parent, "ctx", max_steps=5)
            self.assertIn("single-arena submit refusal", str(ctx1.exception))
            fb_s3 = json.loads(seen1[3][-1]["content"])
            fb_s4 = json.loads(seen1[4][-1]["content"])
            self.assertIn("cannot override while steps remain", fb_s3["result"]["error"])
            self.assertIn("final remaining step", fb_s4["result"]["error"])

            # Case 2: Obeying single-arena refusal on final step runs practice on missing arena and preserves submit summary.
            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls2 = iter([
                tc("s1", "write", {"path": "player.py", "content": "# single-arena-obey\n"}),
                tc("s2", "practice", {"arena": "B", "seconds": 240}),
                tc("s3", "submit", {"hypothesis": "hyp-saved", "change": "chg-saved", "expected": "exp-saved"}),
                tc("s4", "practice", {"arena": "A", "seconds": 240}),
            ])
            replies2 = iter([
                prac_b,
                {"report": {"outcome": "timeout", "progress": ra["progress"], "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel2:
                def completion(self, messages, tools=None, **kw):
                    return next(calls2)

            def fake_prac2(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies2)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac2), redirect_stdout(io.StringIO()):
                out2, draft2 = develop(store, FakeModel2(), r2, "standard", parent, "ctx", max_steps=4)
            self.assertEqual(out2["player.py"], "# single-arena-obey\n")
            self.assertEqual(draft2["hypothesis"], "hyp-saved")
            self.assertEqual(draft2["change"], "chg-saved")

            # Case 3: Short-practice no-gain submit shows eval@480s incumbent score and short-practice cap note.
            r3, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen3 = []
            calls3 = iter([
                tc("s1", "write", {"path": "player.py", "content": "# nogain-240\n"}),
                tc("s2", "practice", {"arena": "A", "seconds": 240}),
                tc("s3", "practice", {"arena": "B", "seconds": 240}),
                tc("s4", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
                tc("s5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies3 = iter([
                {"report": {"outcome": "timeout", "progress": 9.121, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.776, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 6}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel3:
                def completion(self, messages, tools=None, **kw):
                    seen3.append([dict(m) for m in messages])
                    return next(calls3)

            def fake_prac3(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies3)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac3), redirect_stdout(io.StringIO()):
                out3, _ = develop(store, FakeModel3(), r3, "standard", parent, "ctx", max_steps=6)
            self.assertEqual(out3["player.py"], "# nogain-240\n")
            fb_ng = json.loads(seen3[4][-1]["content"])
            self.assertIn("refused no-gain submit", fb_ng["result"]["error"])
            self.assertIn(f"eval@480s {ra['progress']}", fb_ng["result"]["error"])
            self.assertIn(f"eval@480s {rb['progress']}", fb_ng["result"]["error"])
            self.assertIn("reaching the incumbent's eval@480s score earlier", fb_ng["result"]["error"])

    def test_early_inconclusive_and_single_arena_nogain_fallback_guards(self):
        from lab.training import _best_fallback_snapshot, _is_early_inconclusive_practice

        # 1. SYSTEM documents the exact {t,request,reply} schema for /tmp/last-*.jsonl logs.
        self.assertIn("{t,request,reply}", SYSTEM)
        self.assertIn('request["op"]', SYSTEM)

        # 2. _is_early_inconclusive_practice treats 150s pre-factory runs (even if slightly above at_t)
        #    as inconclusive whenever prog stays >1.5 below incumbent's full eval score with 0 new milestones,
        #    while still recognizing true early breakthroughs or unlocked milestones.
        self.assertTrue(_is_early_inconclusive_practice({
            "seconds": 150, "progress": 3.5, "incumbent_at_t": 3.0, "incumbent_mean": 9.382, "unlocked": [],
        }))
        self.assertFalse(_is_early_inconclusive_practice({
            "seconds": 150, "progress": 8.8, "incumbent_at_t": 3.0, "incumbent_mean": 9.382, "unlocked": [],
        }))
        self.assertFalse(_is_early_inconclusive_practice({
            "seconds": 150, "progress": 3.5, "incumbent_at_t": 3.0, "incumbent_mean": 9.382, "unlocked": ["enemy_base_damage"],
        }))

        # 3. _best_fallback_snapshot prefers a promising snapshot (beat ceiling or cross-arena) over
        #    an unpromising single-arena no-gain snapshot even if the latter has a larger within-range mean_delta.
        snaps = {"v-nogain": {"player.py": "# a"}, "v-beat": {"player.py": "# b"}}
        vpracs = {
            "v-nogain": [{"arena": "A", "seconds": 240, "progress": 9.382, "incumbent_at_t": 9.173, "incumbent_mean": 9.349, "unlocked": [], "not_yet_hit": [], "missed_expected": [], "beat_inc_at_t": False}],
            "v-beat": [{"arena": "B", "seconds": 240, "progress": 9.15, "incumbent_at_t": 9.02, "incumbent_mean": 9.07, "unlocked": [], "not_yet_hit": [], "missed_expected": [], "beat_inc_at_t": True}],
        }
        self.assertEqual(_best_fallback_snapshot(snaps, vpracs, ("A", "B")), snaps["v-beat"])

        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a = [
                base0,
                {**base0, "t": 150.0, "drills": 8, "smelters": 1, "power_gen": 29, "silicon": 10},  # 3.0
                {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4},  # 9.382
                {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4},  # 9.382
            ]
            inc_b = [
                base0,
                {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8},  # 9.07
                {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8},  # 9.07
            ]
            r0, parent = store.begin("standard")
            c0 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            ra = write_match("f0-oA", "A", inc_a)
            rb = write_match("f0-oB", "B", inc_b)
            store.stage(r0, c0, {})
            store.finish(r0, "rejected", {
                "reason": "tie",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "matches": (["f0-oA", "f0-oB"], ["f0-oA", "f0-oB"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            # Case 1 (R180 pattern): early A@150s=3.5 (pre-factory) must NOT become fallback when later v2 regresses on B;
            # also verify steps_left_now==1 single-arena refusal warns truthfully about the existing B regression.
            r1, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen1 = []
            calls1 = iter([
                tc("a1", "write", {"path": "player.py", "content": "# r180-early-150s\n"}),
                tc("a2", "practice", {"arena": "A", "seconds": 150}),  # 3.5 vs at_t=3.0 (inconclusive!)
                tc("a3", "write", {"path": "player.py", "content": "# r180-late\n"}),
                tc("a4", "practice", {"arena": "B", "seconds": 240}),  # 8.276 missing graphite (regression)
                tc("a5", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # premature regression
                tc("a6", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # steps_left=1 single-arena
                tc("a7", "practice", {"arena": "A", "seconds": 240}),  # 9.382 on A, but B still regressed
            ])
            replies1 = iter([
                {"report": {"outcome": "timeout", "progress": 3.5, "gains": {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 20, "graphite": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.276, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "units": 6, "graphite": 0}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.382, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel1:
                def completion(self, messages, tools=None, **kw):
                    seen1.append([dict(m) for m in messages])
                    return next(calls1)

            def fake_prac1(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies1)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac1), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx1:
                    develop(store, FakeModel1(), r1, "standard", parent, "ctx", max_steps=7)
            self.assertIn("working tree regressed in practice", str(ctx1.exception))
            fb_s6 = json.loads(seen1[6][-1]["content"])
            self.assertIn("still have an unrecovered practice regression", fb_s6["result"]["error"])
            self.assertNotIn("will be evaluated automatically", fb_s6["result"]["error"])

            # Case 2 (R183 pattern): unsubmitted single-arena no-gain snapshot (A@480s=9.382, missing B)
            # must NOT trigger a 25-min fallback evaluation after later edits regress and final submit is refused!
            r2, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls2 = iter([
                tc("b1", "practice", {"arena": "A", "seconds": 480}),  # incumbent 9.382
                tc("b2", "write", {"path": "player.py", "content": "# r183-tie-A-only\n"}),
                tc("b3", "practice", {"arena": "A", "seconds": 480}),  # 9.382 tie on A only (missing B)
                tc("b4", "write", {"path": "player.py", "content": "# r183-reg\n"}),
                tc("b5", "practice", {"arena": "A", "seconds": 480}),  # 9.121 regressed
                tc("b6", "write", {"path": "player.py", "content": "# r183-unverified\n"}),
                tc("b7", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),  # refused unverified final-step
            ])
            replies2 = iter([
                {"report": {"outcome": "timeout", "progress": 9.382, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.382, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 5, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.121, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 1, "units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel2:
                def completion(self, messages, tools=None, **kw):
                    return next(calls2)

            def fake_prac2(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies2)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac2), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx2:
                    develop(store, FakeModel2(), r2, "standard", parent, "ctx", max_steps=7)
            self.assertIn("remained unpracticed on ['B'] with 0 new milestones and no gain over incumbent", str(ctx2.exception))

            # Case 3: early-inconclusive working tree at step limit (no submit, no fallback) is also rejected cleanly.
            r3, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            calls3 = iter([
                tc("c1", "write", {"path": "player.py", "content": "# early-only-tree\n"}),
                tc("c2", "practice", {"arena": "A", "seconds": 150}),
            ])
            replies3 = iter([
                {"report": {"outcome": "timeout", "progress": 3.5, "gains": {"drills": 8, "smelters": 1, "power_gen": 29, "silicon": 20, "graphite": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel3:
                def completion(self, messages, tools=None, **kw):
                    return next(calls3)

            def fake_prac3(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies3)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac3), redirect_stdout(io.StringIO()):
                with self.assertRaises(CandidateError) as ctx3:
                    develop(store, FakeModel3(), r3, "standard", parent, "ctx", max_steps=2)
            self.assertIn("early inconclusive practice", str(ctx3.exception))

    def test_blind_practice_streak_survives_short_eval_tie_and_resets_on_log_inspection(self):
        # R184 pattern: B@240s incumbent max is 8.932 while eval@480s is 9.07.
        # Scoring 9.07 in 240s with 0 unlocked milestones must NOT falsely reset blind_practice_streak;
        # at >=4 consecutive blind practices it warns with short_tie_note + log inspection instructions,
        # and inspecting /tmp/last-actions.jsonl via shell (or exceeding eval@480s) resets the streak cleanly.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {"t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 300000, "drills": 0, "smelters": 0, "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0, "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1}
            inc_a = [
                base0,
                {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 3},
                {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 4},
            ]
            inc_b = [
                base0,
                {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 7},
                {**base0, "t": 480.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8},
            ]
            r0, parent = store.begin("standard")
            c0 = store.version({"build.sh": "true\n", "player.py": "# prev\n"})
            ra = write_match("n0-oA", "A", inc_a)
            rb = write_match("n0-oB", "B", inc_b)
            store.stage(r0, c0, {})
            store.finish(r0, "rejected", {
                "reason": "Candidate did not improve the matched comparison",
                "training": {
                    "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra["progress"] + rb["progress"]) / 2, 3)},
                    "matches": (["n0-oA", "n0-oB"], ["n0-oA", "n0-oB"]),
                },
            })

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def fake_ws(dev, call):
                if call["tool"] == "shell":
                    return "ok"
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            r1, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("s1", "write", {"path": "player.py", "content": "# v1\n"}),
                tc("s2", "practice", {"arena": "A", "seconds": 240}),  # 9.121 -> blind=1
                tc("s3", "practice", {"arena": "B", "seconds": 240}),  # 9.07 (beats at_t 8.932, ties eval 9.07) -> blind=2
                tc("s4", "write", {"path": "player.py", "content": "# v2\n"}),
                tc("s5", "practice", {"arena": "B", "seconds": 240}),  # 8.932 -> blind=3
                tc("s6", "write", {"path": "player.py", "content": "# v3\n"}),
                tc("s7", "practice", {"arena": "B", "seconds": 240}),  # 9.07 -> blind=4 (fires with short_tie_note!)
                tc("s8", "shell", {"command": "head -n 5 /tmp/last-actions.jsonl"}),  # resets blind=0!
                tc("s9", "write", {"path": "player.py", "content": "# v4\n"}),
                tc("s10", "practice", {"arena": "B", "seconds": 240}),  # 8.932 -> blind=1 (no blind warning!)
                tc("s11", "practice", {"arena": "A", "seconds": 240}),  # 9.55 (> eval 9.382) -> resets both streaks!
                tc("s12", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 9.121, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 3}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.07, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.932, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 7}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.07, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 12, "units": 8}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 8.932, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 7}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.55, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 17, "graphite": 4, "units": 5}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None, **kw):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out, _ = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=20)

            self.assertEqual(out["player.py"], "# v4\n")
            fb_s7 = json.loads(seen[7][-1]["content"])
            self.assertIn("4 consecutive modified practices without inspecting practice logs", fb_s7.get("warning", ""))
            self.assertIn("still does not exceed incumbent's eval@480s 9.07", fb_s7.get("warning", ""))
            self.assertIn("/tmp/last-actions.jsonl", fb_s7.get("warning", ""))
            self.assertIn("stop blind edit-practice guessing", fb_s7.get("warning", ""))
            fb_s10 = json.loads(seen[10][-1]["content"])
            self.assertNotIn("without inspecting practice logs", fb_s10.get("warning", ""))
            fb_s11 = json.loads(seen[11][-1]["content"])
            self.assertNotIn("warning", fb_s11)

    def test_observations_1mb_cap_and_longer_duration_practice_dedup(self):
        from lab.training import develop, practice as run_practice

        # 1. practice() preserves full ~700 KB observations.jsonl (early t=0.35 self/area checkpoints intact),
        #    and only truncates when exceeding the 1 MB (1048576 byte) cap.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            match_id = "m-big-obs"
            mdir = Path(temp) / "matches" / match_id
            mdir.mkdir(parents=True)
            early_self = json.dumps({"t": 0.35, "request": {"op": "self"}, "reply": {"x": 70, "y": 40}})
            early_area = json.dumps({"t": 0.40, "request": {"op": "area", "x": 70, "y": 40, "radius": 12}, "reply": {"tiles": ["t"] * 500}})
            mid_obs = json.dumps({"t": 240.0, "request": {"op": "building", "x": 66, "y": 40}, "reply": {"block": "silicon-smelter", "pad": "x" * 7000}})
            # ~700 KB observations.jsonl (> old 512 KB cap, < new 1 MB cap).
            obs_lines = [early_self, early_area] + [mid_obs] * 98
            (mdir / "observations.jsonl").write_text("\n".join(obs_lines) + "\n")
            (mdir / "trace.jsonl").write_text('{"t":1.0,"request":{"op":"build"},"reply":{"accepted":true}}\n')
            (mdir / "player.log").write_text("ok\n")

            copied = {}
            dev = Mock()
            dev.snapshot.return_value = {"build.sh": "true\n", "player.py": "pass\n"}
            def fake_exec(cmd, text=""):
                copied[cmd[-1]] = text
                return ""
            dev.exec.side_effect = fake_exec

            fake_report = {"id": match_id, "outcome": "timeout", "progress": 9.07, "gains": {"units": 8}}
            with patch("lab.training.play", return_value=fake_report):
                fb = run_practice(dev, None, "B", 480, [], store)

            self.assertNotIn("observations.jsonl", fb.get("truncated_logs", {}))
            self.assertIn('"t": 0.35', copied["/tmp/last-observations.jsonl"])
            self.assertIn('"op": "area"', copied["/tmp/last-observations.jsonl"])

            # Exceeding 1 MB still reports truncated_logs["observations.jsonl"].
            (mdir / "observations.jsonl").write_text("\n".join([early_self] + [mid_obs] * 165) + "\n")
            with patch("lab.training.play", return_value=fake_report):
                fb_over = run_practice(dev, None, "B", 600, [], store)
            self.assertIn("observations.jsonl", fb_over.get("truncated_logs", {}))
            self.assertIn("kept last", fb_over["truncated_logs"]["observations.jsonl"])

        # 2. develop() allows meaningfully longer (+60s) identical-source verification (e.g. 120s->240s->480s)
        #    without false duplicate warning/blocking, caps total runs at 3, still warns/blocks same-duration
        #    repeats, and still immediately blocks retries of failed sources even at longer duration.
        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            parent = store.champion("standard")

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            r1, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("s1", "write", {"path": "player.py", "content": "# v-long\n"}),
                tc("s2", "practice", {"arena": "A", "seconds": 120}),   # 1st on A (ok)
                tc("s3", "practice", {"arena": "A", "seconds": 240}),   # +120s longer (ok, NO duplicate note)
                tc("s4", "practice", {"arena": "A", "seconds": 480}),   # +240s longer (ok, NO duplicate note)
                tc("s5", "practice", {"arena": "A", "seconds": 600}),   # 4th on (v, A) -> blocked (hard cap 3)
                tc("s6", "practice", {"arena": "B", "seconds": 240}),   # 1st on B (ok)
                tc("s7", "practice", {"arena": "B", "seconds": 250}),   # +10s (< 60s) -> warns identical source
                tc("s8", "practice", {"arena": "B", "seconds": 260}),   # 3rd (< 60s longer) -> blocked duplicate practice
                tc("s9", "write", {"path": "player.py", "content": "# v-crash\n"}),
                tc("s10", "practice", {"arena": "A", "seconds": 240}),  # crashes
                tc("s11", "practice", {"arena": "A", "seconds": 480}),  # longer retry of failed source -> blocked!
                tc("s12", "write", {"path": "player.py", "content": "# v-long\n"}),
                tc("s13", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 8.0, "gains": {"drills": 4}, "requests": {"self": 20, "build": 10}, "accepted_actions": 10}},
                {"report": {"outcome": "timeout", "progress": 9.1, "gains": {"drills": 4, "units": 3}, "requests": {"self": 40, "build": 20}, "accepted_actions": 20}},
                {"report": {"outcome": "timeout", "progress": 9.5, "gains": {"drills": 4, "units": 4}, "requests": {"self": 80, "build": 40}, "accepted_actions": 40}},
                {"report": {"outcome": "timeout", "progress": 9.0, "gains": {"drills": 4, "units": 7}, "requests": {"self": 40, "build": 20}, "accepted_actions": 20}},
                {"report": {"outcome": "timeout", "progress": 9.0, "gains": {"drills": 4, "units": 7}, "requests": {"self": 40, "build": 20}, "accepted_actions": 20}},
                {"report": {"error": "player crashed"}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None, **kw):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out, _ = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=20)

            self.assertEqual(out["player.py"], "# v-long\n")
            fb_s3 = json.loads(seen[3][-1]["content"])
            self.assertNotIn("identical source already practiced", fb_s3["result"].get("note", ""))
            self.assertNotIn("identical source already practiced", fb_s3.get("warning", ""))
            fb_s4 = json.loads(seen[4][-1]["content"])
            self.assertNotIn("error", fb_s4["result"])
            self.assertNotIn("identical source already practiced", fb_s4["result"].get("note", ""))
            fb_s5 = json.loads(seen[5][-1]["content"])
            self.assertIn("blocked duplicate practice", fb_s5["result"].get("error", ""))
            fb_s7 = json.loads(seen[7][-1]["content"])
            self.assertIn("identical source already practiced", fb_s7["result"].get("note", ""))
            fb_s8 = json.loads(seen[8][-1]["content"])
            self.assertIn("blocked duplicate practice", fb_s8["result"].get("error", ""))
            fb_s11 = json.loads(seen[11][-1]["content"])
            self.assertIn("blocked duplicate practice", fb_s11["result"].get("error", ""))
            self.assertIn("already failed practice", fb_s11["result"].get("error", ""))

    def test_sub_noise_enemy_damage_stays_missing_in_baseline_delta_and_unlock(self):
        # R190/R191 pattern: sporadic 0.001..0.0023 enemy_base_damage scratches (+0.025..+0.058 progress)
        # must NOT hide enemy_base_damage from missing_milestones, emit fake lost_milestones in
        # _experiment_delta, or allow another sub-noise scratch to claim an unlock over the incumbent.
        from lab.arena import summarize
        from lab.records import Store
        from lab.training import _experiment_delta, _incumbent_at_duration, _incumbent_baseline, develop

        with tempfile.TemporaryDirectory() as temp, patch("lab.state.DATA", Path(temp)), patch("lab.training.DATA", Path(temp)):
            store = Store()
            self.addCleanup(store.db.close)
            matches_dir = Path(temp) / "matches"

            def write_match(mid, arena, samples):
                d = matches_dir / mid
                d.mkdir(parents=True, exist_ok=True)
                rep = summarize(samples, "timeout")
                (d / "samples.json").write_text(json.dumps(samples))
                (d / "result.json").write_text(json.dumps({
                    "arena": arena, "purpose": "comparison", "wave": 1, "duration": samples[-1]["t"],
                    "requests": {"self": 100, "build": 50}, "accepted_actions": 50, "action_errors": [],
                    **rep,
                }))
                return rep

            base0 = {
                "t": 0.0, "enemy_hp": 1000, "enemy_base_hp": 100000, "drills": 0, "smelters": 0,
                "factories": 0, "reconstructors": 0, "power_gen": 0, "units": 0, "heavy": 0,
                "silicon": 0, "graphite": 0, "titanium": 0, "lead": 0, "copper": 0, "wave": 1,
            }
            # Incumbent gets sub-noise ebd=0.0023 on A and ebd=0.002 on B (< 0.01 threshold)
            inc_a_scratch = [
                base0,
                {**base0, "t": 240.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 16, "graphite": 4, "units": 3},
                {**base0, "t": 480.0, "enemy_base_hp": 99770, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 16, "graphite": 4, "units": 4},
            ]
            inc_b_scratch = [
                base0,
                {**base0, "t": 240.0, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 7},
                {**base0, "t": 480.0, "enemy_base_hp": 99800, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8},
            ]
            cand_a_zero = [
                base0,
                {**base0, "t": 480.0, "drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 16, "graphite": 4, "units": 4},
            ]
            cand_b_real = [
                base0,
                {**base0, "t": 480.0, "enemy_base_hp": 98200, "drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8},
            ]
            r0, parent = store.begin("standard")
            c0 = store.version({"build.sh": "true\n", "player.py": "# prev-cand\n"})
            ra_inc = write_match("s0-ia", "A", inc_a_scratch)
            rb_inc = write_match("s0-ib", "B", inc_b_scratch)
            ra_cand = write_match("s0-ca", "A", cand_a_zero)
            rb_cand = write_match("s0-cb", "B", cand_b_real)
            ev0 = {
                "incumbent": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra_inc["progress"] + rb_inc["progress"]) / 2, 3)},
                "candidate": {"games": 2, "wins": 0, "losses": 0, "mean_progress": round((ra_cand["progress"] + rb_cand["progress"]) / 2, 3)},
                "matches": (["s0-ia", "s0-ib"], ["s0-ca", "s0-cb"]),
            }
            store.stage(r0, c0, {})
            store.finish(r0, "rejected", {"training": ev0})

            rows = store.history("standard", 10)
            base = _incumbent_baseline(rows, parent, 999)
            self.assertIn("enemy_base_damage", base["arenas"]["A"]["missing_milestones"])
            self.assertNotIn("enemy_base_damage", base["arenas"]["A"]["achieved_milestones"])
            self.assertEqual(base["arenas"]["A"]["max_enemy_base_damage"], 0.0023)
            self.assertIn("enemy_base_damage", base["arenas"]["B"]["missing_milestones"])
            self.assertNotIn("enemy_base_damage", base["arenas"]["B"]["achieved_milestones"])
            self.assertEqual(base["arenas"]["B"]["max_enemy_base_damage"], 0.002)

            at480_a = _incumbent_at_duration([inc_a_scratch], 480)
            self.assertNotIn("enemy_base_damage", at480_a["achieved_milestones"])
            at480_real = _incumbent_at_duration([cand_b_real], 480)
            self.assertIn("enemy_base_damage", at480_real["achieved_milestones"])

            delta0 = _experiment_delta(ev0)
            self.assertNotIn("lost_milestones", delta0)
            self.assertEqual(delta0["new_milestones"], {"B": ["enemy_base_damage"]})

            class FakeWorker:
                def __init__(self, files, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    pass
                def snapshot(self):
                    return dict(cur_state["files"])
                def build(self):
                    pass

            def tc(cid, name, args):
                return {"tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}

            def fake_ws(dev, call):
                cur_state["files"][call["path"]] = call["content"]
                return "saved " + call["path"]

            r1, _ = store.begin("standard")
            cur_state = {"files": dict(store.files(parent))}
            seen = []
            calls = iter([
                tc("s1", "write", {"path": "player.py", "content": "# scratch-vs-real\n"}),
                tc("s2", "practice", {"arena": "A", "seconds": 480}),  # ebd=0.0008 (< 0.01) -> NOT unlocked!
                tc("s3", "write", {"path": "player.py", "content": "# real-dmg\n"}),
                tc("s4", "practice", {"arena": "A", "seconds": 480}),  # ebd=0.018 (>= 0.01) -> UNLOCKED!
                tc("s5", "practice", {"arena": "B", "seconds": 480}),  # clean B tie
                tc("s6", "submit", {"hypothesis": "h", "change": "c", "expected": "e"}),
            ])
            replies = iter([
                {"report": {"outcome": "timeout", "progress": 9.402, "enemy_base_damage": 0.0008, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 16, "graphite": 4, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.832, "enemy_base_damage": 0.018, "gains": {"drills": 8, "smelters": 1, "factories": 1, "power_gen": 29, "silicon": 16, "graphite": 4, "units": 4}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
                {"report": {"outcome": "timeout", "progress": 9.07, "enemy_base_damage": 0.0, "gains": {"drills": 4, "smelters": 1, "factories": 1, "power_gen": 149, "graphite": 10, "units": 8}, "requests": {"self": 100, "build": 50}, "accepted_actions": 50}},
            ])

            class FakeModel:
                def completion(self, messages, tools=None, **kw):
                    seen.append([dict(m) for m in messages])
                    return next(calls)

            def fake_prac(dev, model, arena, duration, practices, st):
                ver = st.version(dev.snapshot())
                practices.append("p-" + ver[:6])
                return {"version": ver, **next(replies)}

            with patch("lab.training.Worker", FakeWorker), patch("lab.training.workspace_call", fake_ws), \
                 patch("lab.training.practice", fake_prac), redirect_stdout(io.StringIO()):
                out, _ = develop(store, FakeModel(), r1, "standard", parent, "ctx", max_steps=10)

            self.assertEqual(out["player.py"], "# real-dmg\n")
            fb_scratch = json.loads(seen[2][-1]["content"])
            self.assertEqual(fb_scratch["result"]["baseline_delta"]["new_milestones"], [])
            self.assertIn("enemy_base_damage", fb_scratch["result"]["baseline_delta"]["still_missing"])
            fb_real = json.loads(seen[4][-1]["content"])
            self.assertEqual(fb_real["result"]["baseline_delta"]["new_milestones"], ["enemy_base_damage"])
            self.assertNotIn("enemy_base_damage", fb_real["result"]["baseline_delta"]["still_missing"])




