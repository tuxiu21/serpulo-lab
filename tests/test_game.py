import base64
import os
import struct
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from lab.arena import Arena
from lab.common import CandidateError
from lab.sandbox import Worker
from lab.state import Store, exclusive
from lab.training import practice, previous_feedback, workspace_call


@unittest.skipUnless(os.environ.get("SERPULO_TEST_GAME") == "1", "requires the built game image")
class StockGameTests(unittest.TestCase):
    def test_developer_can_recover_own_practice_code_and_logs(self):
        files = {"build.sh": "true\n", "player.py": """import sys, time
from sdk import game
s = game('self')
print('spawned ' + s['unit']['type'], file=sys.stderr, flush=True)
while True:
    game('packets', limit=1)
    time.sleep(0.25)
"""}
        with exclusive(), tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with patch("lab.arena.DATA", path), patch("lab.training.DATA", path), patch("lab.state.DATA", path):
                store, matches = Store(), []
                try:
                    with Worker(files) as dev:
                        out = workspace_call(dev, {"tool": "edit", "path": "player.py",
                                                   "old": "time.sleep(0.25)", "new": "time.sleep(0.2)"})
                        self.assertIn("edited player.py", out)
                        with self.assertRaises(CandidateError):
                            workspace_call(dev, {"tool": "edit", "path": "player.py", "old": "nonexistent", "new": "x"})
                        feedback = practice(dev, None, "A", 3, matches, store)
                        self.assertIn("spawned ", feedback.get("stderr_tail", ""))
                        self.assertIn("spawned ", dev.exec(["cat", feedback["player.log"]]))
                        self.assertIn("packets", dev.exec(["cat", feedback["observations.jsonl"]]))
                    allowed = set()
                    notes = previous_feedback({"practices": matches}, allowed, store)
                    self.assertIn(feedback["version"], allowed)
                    self.assertEqual(notes["recent_practice"][0]["version"], feedback["version"])
                    self.assertIn("time.sleep(0.2)", store.files(feedback["version"])["player.py"])
                    self.assertGreater(feedback["report"]["requests"]["packets"], 0)
                    self.assertEqual(store.champion("standard"), store.seed)
                finally:
                    store.db.close()

    def test_ordinary_client_snapshots_and_referee_event(self):
        with exclusive(), tempfile.TemporaryDirectory() as temp, Arena("V", Path(temp)) as arena:
            initial = arena.sample()
            self.assertEqual(initial["players"], 1)
            self.assertEqual(initial["admins"], 0)
            self.assertTrue(initial["strict"] and initial["attack"])
            self.assertGreater(initial["enemy_hp"], 0)
            state = arena.call({"op": "self"})
            unit, core = state["unit"], state["core"]
            fields = arena.call({"op": "sense", "id": unit["id"], "fields": ["health", "type"]})
            self.assertEqual(fields, {"health": unit["hp"], "type": unit["type"]})
            buildings = arena.call({"op": "area", "x": core["x"], "y": core["y"], "radius": 0})
            self.assertEqual(buildings["tiles"][0]["block"], core["block"])
            self.assertIn("health", arena.call({"op": "catalog"})["sensors"])
            self.assertTrue(arena.call({"op": "block", "name": "ground-factory"})["plans"])
            smelter = arena.call({"op": "block", "name": "silicon-smelter"})
            self.assertEqual(smelter["sizeOffset"], 0)
            self.assertGreater(smelter["consumePower"], 0)
            self.assertIn("coal", smelter["consumeItems"])
            self.assertIn("silicon", smelter["outputItems"])
            rec = arena.call({"op": "block", "name": "additive-reconstructor"})
            self.assertTrue(rec["upgrades"])
            self.assertIn("enemy_base_hp", initial)
            self.assertEqual(initial["power_gen"], 0)
            self.assertIn("total_power_gen", initial)
            time.sleep(1.5)
            later = arena.sample()
            self.assertEqual(later["power_gen"], 0)
            stream = arena.call({"op": "world", "length": 128})
            if state["fog"]:
                self.assertIn("error", stream)
            else:
                self.assertEqual(stream["offset"], 0)
                self.assertEqual(stream["next"], 128)
                rest = arena.call({"op": "world", "offset": stream["next"], "length": 128})
                self.assertEqual(rest["offset"], 128)
                self.assertGreater(stream["size"], rest["next"])
                compressed = base64.b64decode(stream["base64"]) + base64.b64decode(rest["base64"])
                self.assertGreater(len(zlib.decompressobj().decompress(compressed)), 0)
            deadline = time.monotonic() + 6
            cursor = 0
            entity = None
            while not entity and time.monotonic() < deadline:
                page = arena.call({"op": "packets", "after": cursor})
                for frame in page["frames"]:
                    self.assertGreater(frame["seq"], cursor)
                    cursor = frame["seq"]
                    if frame["type"] == "EntitySnapshotCallPacket":
                        entity = base64.b64decode(frame["base64"], validate=True)
                time.sleep(.1)
            self.assertIsNotNone(entity)
            self.assertGreater(struct.unpack_from(">h", entity)[0], 0)
            self.assertGreater(len(entity), 7)

            # Only this disposable referee test issues the stock gameover command.
            # There is no policy or scored match in this calibration.
            arena.server.send("gameover")
            deadline = time.monotonic() + 5
            while arena.winner is None and time.monotonic() < deadline:
                arena.sample()
            self.assertIsNotNone(arena.winner)
            self.assertNotEqual(arena.winner, initial["team"])

    def test_held_out_arena_starts_with_two_live_teams(self):
        with exclusive(), tempfile.TemporaryDirectory() as temp, Arena("H", Path(temp)) as arena:
            start = arena.sample()
            self.assertEqual(start["players"], 1)
            self.assertGreater(min(start["own_hp"], start["enemy_hp"]), 0)
