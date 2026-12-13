import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lab.arena import PlayerBroker
from lab.common import CandidateError
from lab.experiments import Room
from lab.model import Model
from lab.research import Session, cycle, overview, playable, read_state
from lab.state import Store


class FakeWorker:
    def __init__(self, files):
        self.files = files.copy()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def snapshot(self):
        return self.files.copy()

    def build(self):
        pass


def tool(name, **args):
    return {"tool_calls": [{"id": "1", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


class ResearchTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        data = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = data / "v2" / "standard"
        self.root.mkdir(parents=True)
        for module in ("state", "arena", "research", "training"):
            stack.enter_context(patch("lab." + module + ".DATA", data))
        stack.enter_context(patch("lab.research.Worker", FakeWorker))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.store = Store()
        stack.callback(self.store.db.close)
        self.files = self.store.files(self.store.seed)
        self.model = Mock(model="test", calls=0, input_tokens=0, output_tokens=0, native_tools=True)
        self.args = SimpleNamespace(profile="standard", lead_effort="max", worker_effort="high",
                                    researchers=2, steps=3, worker_steps=2, jobs=1)

    def agent(self, name="lead"):
        return Session(self.root, name, "research", self.files, self.files, self.model, self.args)

    def test_unsuccessful_investigation_is_resumable_without_promotion(self):
        def write(dev, call):
            dev.files[call["path"]] = call["content"]
            return "saved"
        self.model.completion.side_effect = [
            {**tool("write", path="research/tool.py", content="pass"), "reasoning_content": "private-token"},
            tool("remember", text="Trial failed"), {"content": "Try another experiment."}]
        with patch("lab.research.workspace_call", write):
            cycle(self.store, self.model, self.args)
        self.assertEqual(self.store.history("standard"), [])
        self.assertEqual(self.store.champion("standard"), self.store.seed)
        state = self.agent().state
        self.assertEqual(state["files"]["research/tool.py"], "pass")
        self.assertEqual(state["report"], "Try another experiment.")
        self.assertEqual(playable(state["files"]), self.files)
        self.assertEqual(self.agent().dispatch(self.store, {"tool": "recall", "query": "trial"})[0]["text"],
                         "Trial failed")
        self.assertNotIn("private-token", "".join(p.read_text() for p in self.root.iterdir() if p.is_file()))
        self.assertEqual(self.model.completion.call_args.kwargs["reasoning_effort"], "max")
        self.assertEqual(self.model.completion.call_args.args[0][2]["reasoning_content"], "private-token")

    def test_delegation_is_isolated_bounded_and_resumes(self):
        self.model.completion.return_value = tool("report", text="provisional")
        lead = self.agent()
        tasks = [{"name": n, "goal": "investigate"} for n in ("first", "second")]
        result = lead.delegate(tasks)
        self.assertEqual(set(result), {"first", "second"})
        self.assertEqual(self.model.completion.call_args.kwargs["reasoning_effort"], "high")
        with self.assertRaises(ValueError):
            lead.delegate(tasks[:1])
        self.assertEqual(self.agent().delegate(tasks[:1])["first"]["sessions"], 2)
        self.assertEqual(overview(self.root)["second"]["sessions"], 1)
        for name in ("../path", "champion", "lead"):
            with self.assertRaises(ValueError):
                self.agent().delegate([dict(name=name, goal="test")])
        with self.assertRaises(ValueError):
            self.agent("first").dispatch(self.store, {"tool": "submit"})

    def test_public_updates_are_optional_and_separate_from_tool_inputs(self):
        def execute(dev, call):
            self.assertEqual(call, {"tool": "shell", "command": "secret-command"})
            activity = json.loads((self.root / "lead.activity").read_text())
            self.assertEqual((activity["phase"], activity["step"], activity["update"]), ("tool", 1, "测试接口"))
        self.model.completion.side_effect = [
            {**tool("shell", command="secret-command", update="测试接口"), "reasoning_content": "private-token"},
            tool("remember", text="done", update="SaltFlats"), tool("report", text="result", update=123)]
        with patch("lab.research.workspace_call", execute):
            cycle(self.store, self.model, self.args)
        self.assertFalse((self.root / "lead.activity").exists())
        trace = (self.root / "lead.events").read_text()
        rows = [json.loads(line) for line in trace.splitlines()]
        self.assertEqual([e.get("update") for e in rows], ["测试接口", None, None])
        self.assertTrue(all(e["ok"] and e["tool_seconds"] >= 0 for e in rows))
        self.assertNotIn("secret-command", trace)
        self.assertNotIn("private-token", trace)
        self.assertEqual(json.loads((self.root / "lead.jsonl").read_text().splitlines()[0])["session"], 1)

    def test_budget_saves_handoff_and_never_auto_submits(self):
        self.model.completion.return_value = tool("remember", text="not finished")
        self.model.chat.return_value = "Resume at test 2."
        self.assertEqual(cycle(self.store, self.model, self.args), "research")
        self.assertEqual(read_state(self.root, "lead")["report"], "Resume at test 2.")
        self.assertEqual(self.store.history("standard"), [])

    def test_formal_judge_rejects_regression_without_losing_branch(self):
        self.model.completion.side_effect = [
            tool("write", path="player.py", content="pass"),
            tool("submit", hypothesis="test", change="replace", expected="better")]
        def write(dev, call):
            dev.files["player.py"] = "pass"
            return "saved"
        def judge(files, arena, seconds, purpose, model):
            changed = files["player.py"] == "pass"
            return dict(arena=arena, outcome="timeout", purpose=purpose, seconds=seconds,
                        speed=1, strict=True, id="test", progress=3 if changed and arena != "V" else int(not changed))
        with patch("lab.research.workspace_call", write), patch("lab.training.play", judge):
            self.assertEqual(cycle(self.store, self.model, self.args), "rejected")
        self.assertEqual(self.store.champion("standard"), self.store.seed)
        self.assertEqual(self.agent().state["files"]["player.py"], "pass")
        self.assertEqual(self.store.history("standard")[0]["detail"]["validation"]["candidate"]["games"], 2)

    def test_restricted_arenas_and_names(self):
        for alias in ("V", "H", "invalid"):
            with self.assertRaises(ValueError):
                Room(self.root, self.model).open(alias, "sandbox")
            with self.assertRaises(ValueError):
                self.agent().dispatch(self.store, {"tool": "practice", "arena": alias, "seconds": 30})
        with self.assertRaises(CandidateError):
            playable({**self.files, "probe.py": "from lab.common import SaltFlats"})
        with self.assertRaises(ValueError):
            playable({**self.files, "../secret": "x"})

    def test_async_inference_keeps_sdk_live_and_shares_budget(self):
        gate = threading.Event()
        self.model.chat.side_effect = lambda *a, **kw: gate.wait(4) and "done"
        broker = PlayerBroker(Mock(), Mock(), self.model)
        self.addCleanup(broker.close)
        self.addCleanup(gate.set)
        start = {"op": "reason_start", "prompt": "help", "effort": "low", "max_tokens": 2048}
        self.assertTrue(broker.request(start)["pending"])
        self.assertIn("error", broker.request(start))
        self.assertTrue(broker.request({"op": "reason_poll"})["pending"])
        self.assertTrue(broker.request({"op": "decision", "summary": "active"})["accepted"])
        gate.set()
        broker.pending.result(timeout=3)
        self.assertEqual(broker.request({"op": "reason_poll"}), {"text": "done"})
        for _ in range(3):
            self.assertEqual(broker.request({**start, "op": "reason"}), {"text": "done"})
        self.assertIn("error", broker.request(start))
        self.assertEqual(self.model.chat.call_count, 4)

    def test_effort_is_explicit_and_v1_keeps_default_payload(self):
        model = Model.__new__(Model)
        model.endpoint, model.opener, model.native_tools = "test", None, True
        model.calls = model.input_tokens = model.output_tokens = 0
        model._lock = threading.Lock()
        model.model = "fake"
        with patch.object(model, "bearer", return_value=""), patch("lab.model.post",
                return_value={"choices": [{"message": {"content": "ok"}}]}) as post:
            for effort in ("high", "max", "none", None):
                model.completion([], reasoning_effort=effort)
                payload = json.loads(post.call_args.args[1])
                self.assertEqual(payload.get("reasoning_effort"), effort)
                self.assertEqual("temperature" in payload, not effort)

    def test_general_tools_do_not_leak_into_practice(self):
        agent = self.agent()
        agent.dev = FakeWorker(self.files)
        agent.state["files"] = {**self.files, "research/work.py": "pass"}
        with patch("lab.research.practice", return_value={"report": {"outcome": "timeout"}, "version": "test"}) as run:
            agent.dispatch(self.store, {"tool": "practice", "arena": "A", "seconds": 30})
        self.assertEqual(run.call_args.kwargs["files"], self.files)
        self.assertIn("research/work.py", self.agent().state["files"])

    def test_pacing_survives_restarts(self):
        from datetime import datetime
        from lab.research import hourly_usage, journal
        from lab.state import timestamp
        now = datetime.fromisoformat(timestamp()).timestamp()
        self.assertEqual(hourly_usage(self.root, now), 0)
        journal(self.root / "usage.jsonl", {"input_tokens": 39, "output_tokens": 1})
        self.assertEqual(hourly_usage(self.root, now), 40)
        self.assertEqual(hourly_usage(self.root, now + 3605), 0)

    def test_thoughts_saved_in_sidecar_and_served_on_demand(self):
        from lab.dashboard import Board
        seen_activity = {}
        def execute(dev, call):
            seen_activity.update(json.loads((self.root / "lead.activity").read_text()))
            return "ok"
        self.model.completion.side_effect = [
            {**tool("shell", command="ls", update="查看目录"), "reasoning_content": "先检查文件再做决定"},
            {**tool("report", text="阶段总结"), "reasoning": "已经完成验证，准备总结"}]
        with patch("lab.research.workspace_call", execute):
            cycle(self.store, self.model, self.args)
        self.assertEqual(seen_activity["thought_chars"], len("先检查文件再做决定"))
        self.assertNotIn("先检查文件再做决定", "".join(p.read_text() for p in self.root.iterdir() if p.is_file()))
        with patch("lab.dashboard.DATA", self.root.parent.parent):
            board = Board(SimpleNamespace(bind="127.0.0.1", profile="standard", port=8766, debug_port=8765))
            overview_data = board.api("/api/research", {})
            events = overview_data["projects"][0]["events"]
            self.assertEqual([e.get("thought_chars") for e in events],
                             [len("先检查文件再做决定"), len("已经完成验证，准备总结")])
            self.assertNotIn("先检查文件再做决定", json.dumps(overview_data, ensure_ascii=False))
            first = board.api("/api/research/thought", {"project": ["lead"], "session": ["1"], "step": ["1"]})
            second = board.api("/api/research/thought", {"project": ["lead"], "session": ["1"], "step": ["2"]})
            self.assertEqual(first["thought"], "先检查文件再做决定")
            self.assertEqual(second["thought"], "已经完成验证，准备总结")
            with self.assertRaises(FileNotFoundError):
                board.api("/api/research/thought", {"project": ["lead"], "session": ["1"], "step": ["99"]})
            for bad in ("../etc", "thoughts", "usage"):
                with self.assertRaises(ValueError):
                    board.api("/api/research/thought", {"project": [bad], "session": ["1"], "step": ["1"]})
        with self.assertRaises(ValueError):
            self.agent().delegate([{"name": "thoughts", "goal": "reserved"}])


@unittest.skipUnless(os.environ.get("SERPULO_TEST_GAME") == "1", "requires built game images")
class LiveResearchTest(unittest.TestCase):
    def test_experiment_resume_and_real_quick_evaluation(self):
        from lab.state import exclusive
        with exclusive(), tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            data = Path(temp)
            for module in ("state", "arena", "research", "training"):
                stack.enter_context(patch("lab." + module + ".DATA", data))
            store = Store()
            stack.callback(store.db.close)
            args = SimpleNamespace(profile="quick", lead_effort="max", worker_effort="high",
                                   researchers=2, steps=5, worker_steps=2, jobs=2)
            model = Mock(model="test", calls=0, input_tokens=0, output_tokens=0, native_tools=True)
            model.completion.side_effect = [
                tool("room", arena="B", mode="sandbox"), tool("game", request={"op": "self"}),
                tool("run", seconds=2), tool("write", path="research/note.txt", content="saved"),
                tool("report", text="resume"),
                tool("edit", path="player.py", old="time.sleep(1)", new="time.sleep(0.8)"),
                tool("practice", arena="B", seconds=10),
                tool("submit", hypothesis="test the observation cadence", change="poll faster", expected="compare")]
            self.assertEqual(cycle(store, model, args), "research")
            self.assertEqual(store.history("quick"), [])
            self.assertIn(cycle(store, model, args), ("promoted", "rejected"))
            row = store.history("quick", 1)[0]
            self.assertEqual(row["detail"]["training"]["candidate"]["games"], 1)
            self.assertNotIn("research/note.txt", store.files(row["candidate"]))
            self.assertEqual(store.champion("standard"), store.seed)
            root = data / "v2/quick"
            self.assertIn("research/note.txt", read_state(root, "lead")["files"])
            self.assertTrue(all(json.loads(x)["ok"] for x in (root / "lead.events").read_text().splitlines()))
