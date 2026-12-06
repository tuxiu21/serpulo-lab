import contextlib
import json
import os
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lab.arena import Arena
from lab.common import ARENA, LabError
from lab.debugger import Window
from lab.events import Events
from lab.mirror import relay
from lab.records import PAGE, legacy_events, page_file
from lab.sandbox import Channel, docker_name, remove
from lab.state import Store, exclusive
from lab.training import comparison


class RecordTests(unittest.TestCase):
    def test_private_games_cannot_be_compared_for_promotion(self):
        with self.assertRaises(LabError):
            comparison([{"purpose": "interactive"}], [{"purpose": "interactive"}])

    def test_forward_and_backward_pages_during_an_append(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with Events(root) as events:
                for i in range(3 * PAGE):
                    events.game({"op": "decision", "summary": str(i)}, {"data": "矿" * 5000})
            path = root / "events.jsonl"
            with path.open("ab") as f:
                f.write(b'{"summary":"pending"')
            page = page_file(path, None, None)
            self.assertEqual([int(e["summary"]) for e in page["events"]], list(range(2 * PAGE, 3 * PAGE)))
            self.assertTrue(page["events"][0]["result"]["truncated"])
            old = page_file(path, page["before"], None)
            self.assertEqual(old["after"], page["before"])
            self.assertEqual(int(old["events"][0]["summary"]), PAGE)
            self.assertFalse(page_file(path, None, page["after"])["events"])
            with path.open("ab") as f:
                f.write(b'}\n')
            self.assertEqual(page_file(path, None, page["after"])["events"], [{"summary": "pending"}])

    def test_old_match_preserves_evidence_and_omissions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "trace.jsonl").write_text('{"t":2,"request":{"op":"stop"},"reply":{"accepted":true}}\n'
                                              '{"omitted_actions":8}\n')
            (root / "observations.jsonl").write_text('{"t":1,"op":"area","truncated":true,"prefix":"abc"}\n')
            read, action, gap = legacy_events(root)
            self.assertTrue(read["result"]["truncated"])
            self.assertTrue(action["result"]["accepted"])
            self.assertIn("8", gap["summary"])


def until(probe, seconds=12):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = probe()
        if value:
            return value
        time.sleep(.12)
    raise AssertionError("timed out waiting for " + probe.__name__)


def free_port():
    # Keep published test ports outside the OS's ephemeral outbound port pool.
    for port in range(16670, 16770):
        with socket.socket() as tcp, socket.socket(type=socket.SOCK_DGRAM) as udp:
            try:
                tcp.bind(("127.0.0.1", port))
                udp.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free game test port")


@contextlib.contextmanager
def client(port, log):
    name = docker_name("test-client")
    with contextlib.ExitStack() as stack:
        stack.callback(remove, name)
        channel = Channel(["docker", "run", "-i", "--rm", "--name", name, "--network", "host",
                           "--user", "10001:10001", "--read-only", "--tmpfs", "/tmp:mode=1777", "-w", "/tmp",
                           "--entrypoint", "/opt/java/openjdk/bin/java", ARENA, "-Xmx300m", "-XX:ActiveProcessorCount=2",
                           "-cp", "/opt/serpulo/client:/opt/serpulo/server.jar", "lab.PlayerClient", "Guest", str(port)],
                          log=log)
        stack.callback(channel.close)

        def query(op, **args):
            channel.send(json.dumps({"op": op, **args}))
            line = channel.until(lambda line: line.startswith("PLAYER "), 12)
            return json.loads(line[7:])
        until(lambda: query("status")["connected"], 20)
        yield query


@unittest.skipUnless(os.environ.get("SERPULO_TEST_GAME") == "1", "requires the built game images")
class DebugGameTests(unittest.TestCase):
    def test_late_join_live_build_and_read_only_input(self):
        with exclusive(), tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            directory = Path(temp)
            arena = stack.enter_context(Arena("A", directory))
            def game(op, **args):
                return arena.call({"op": op, **args})
            def place():
                u = game("self")["unit"]
                cells = game("area", x=u["x"], y=u["y"], radius=8)["tiles"]
                for tile in cells:
                    pos = {k: tile[k] for k in ("x", "y")}
                    if tile["block"] == "air" and game("canBuild", **pos, block="copper-wall").get("valid"):
                        self.assertTrue(game("build", **pos, block="copper-wall")["accepted"])
                        until(lambda: (game("building", **pos) or {}).get("block") == "copper-wall")
                        return pos
                self.fail("no buildable tile near the player's unit")

            first = place()
            port = free_port()
            log = stack.enter_context((directory / "mirror-test.log").open("w"))
            broadcast = stack.enter_context(relay(arena.name, port, log))
            try:
                broadcast.until(lambda line: line == "MIRROR_READY", 20)
            except (EOFError, TimeoutError) as exc:
                self.fail(f"broadcast startup: {exc}\n{Path(log.name).read_text()[-1600:]}")
            watch = stack.enter_context(client(port, log))
            self.assertTrue(watch("self")["dead"])
            self.assertEqual(watch("building", **first)["block"], "copper-wall")
            u = game("self")["unit"]
            def observed():
                units = watch("units", id=u["id"])["rows"]
                return units and units[0]
            until(observed)
            tiles = game("area", x=u["x"], y=u["y"], radius=6)["tiles"]
            goal = max((t for t in tiles if not t["solid"]), key=lambda t: abs(t["x"]-u["x"]) + abs(t["y"]-u["y"]))
            self.assertTrue(game("move", x=goal["x"], y=goal["y"])["accepted"])
            until(lambda: (observed() or {}).get("x") == goal["x"] and observed()["y"] == goal["y"])
            second = place()
            self.assertNotEqual(first, second)
            until(lambda: (watch("building", **second) or {}).get("block") == "copper-wall")
            self.assertTrue(watch("say", text="spectator input test")["accepted"])
            time.sleep(.5)
            self.assertEqual(game("chat"), [])
            sample = arena.sample()
            self.assertEqual((sample["players"], sample["admins"], sample["strict"]), (1, 0, True))
            self.assertFalse(subprocess.check_output(["docker", "port", arena.name]).strip())

    def test_interactive_chat_edits_and_runs_only_in_private_game(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            root = Path(temp)
            for module in ("lab.state", "lab.debugger", "lab.records"):
                stack.enter_context(patch(module + ".DATA", root))
            store = Store()
            stack.callback(store.db.close)
            def training_state():
                return [list(store.db.execute("SELECT * FROM " + table)) for table in ("profiles", "rounds", "versions")]
            initial = training_state()
            script = ("from sdk import game\nimport time\n"
                      "s = game('self')\ngame('packets', limit=1)\n"
                      "game('decision', summary='checked the current unit')\n"
                      "while True: time.sleep(.1)\n")
            model = Mock()
            model.completion.side_effect = [{"content": "WRITE player.py\n" + script},
                                            {"content": '{"tool":"run","seconds":1}'},
                                            {"content": "Private trial complete"}]
            stack.enter_context(patch("lab.interactive.Model", return_value=model))
            port = free_port()
            w = Window(SimpleNamespace(profile="standard", arena="A", game_port=port, watch_port=free_port()))
            meta = w.interact({"action": "start", "arena": "A"})
            session = w.session
            stack.callback(session.close)
            until(lambda: session.status()["phase"] == "standby", 25)
            self.assertFalse(model.completion.called)
            with self.assertRaises(LabError):
                w.interact({"action": "message", "id": "wrong-game", "text": "run 2"})
            log = stack.enter_context((root / "human-client.log").open("w"))
            human = stack.enter_context(client(port, log))
            until(lambda: not human("self")["dead"])
            # Vanilla ignores chat during the first 500 ms after a connection begins.
            time.sleep(.6)
            self.assertTrue(human("say", text="@ai try a private diagnostic")["accepted"])
            until(lambda: any("Private trial complete" in s for s in human("chat")), 35)
            self.assertEqual(model.completion.call_count, 3)
            page = w.api("/api/records/interactive/" + meta["id"], {})
            self.assertTrue(any(e.get("tool") == "decision" and e["summary"] == "checked the current unit"
                                for e in page["events"]))
            self.assertTrue(any(e.get("tool") == "packets" and "frames" in e["result"] for e in page["events"]))
            until(lambda: session.status()["phase"] == "standby")
            with session.arena.bridge_lock:
                dropped = session.arena.bridge
                dropped.p.stdin.close()
            until(lambda: session.arena.bridge is not dropped and session.status()["phase"] == "standby", 35)
            self.assertTrue(human("status")["connected"])
            self.assertIn("checked the current unit", session.dev.snapshot()["player.py"])
            self.assertEqual(model.completion.call_count, 3)
            w.interact({"action": "end", "id": meta["id"]})
            session.thread.join(20)
            self.assertFalse(session.thread.is_alive())
            self.assertEqual(w.api("/api/records/interactive/" + meta["id"], {})["meta"]["outcome"], "closed")
            self.assertFalse((root / "matches").exists())
            self.assertEqual(training_state(), initial)
