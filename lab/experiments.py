"""V2 research facilities. No referee controls or validation rooms are exposed."""
import contextlib
import functools
import io
import json
import subprocess
import tarfile
import time
import uuid
from collections import deque

from .arena import Arena, PlayerBroker, Policy, _ARENA_START_LOCK, built_player
from .common import DATA, TRAINING, LabError
from .events import Events, preview

REVISION = "19a0f40d44514f4802a8b79770456e7e32e34da0"  # Mindustry v160.8
CATALOG = DATA / "v160.8-mechanics.json"


def import_source(repo):
    """Copy only selected public Java definitions from the pinned upstream commit."""
    prefix = "core/src/mindustry/"
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])
    names = git("ls-tree", "-r", "--name-only", REVISION, prefix).decode().splitlines()
    paths = [n for n in names if n.endswith(".java") and (
        n[len(prefix):].startswith(("world/", "entities/", "logic/", "ai/types/")) or
        n[len(prefix):] in {"content/Blocks.java", "content/UnitTypes.java", "content/Items.java",
                            "content/Liquids.java", "type/UnitType.java", "type/Item.java",
                            "type/Liquid.java", "game/Gamemode.java", "game/Rules.java"})]
    if not paths:
        raise LabError("missing Mindustry v160.8 sources")
    with tarfile.open(fileobj=io.BytesIO(git("archive", REVISION, *paths))) as arc:
        texts = {m.name[len(prefix):]: arc.extractfile(m).read().decode()
                 for m in arc if m.isfile() and m.name in paths}
    CATALOG.parent.mkdir(exist_ok=True, mode=0o700)
    tmp = CATALOG.with_suffix(".tmp")
    tmp.write_text(json.dumps({"revision": REVISION, "license": git("show", REVISION + ":LICENSE").decode(),
                               "texts": texts}, ensure_ascii=False))
    tmp.replace(CATALOG)
    return len(texts)


@functools.lru_cache(maxsize=1)
def _texts():
    if not CATALOG.is_file():
        raise LabError("optional source archive unavailable; use game_spec")
    data = json.loads(CATALOG.read_text())
    if data["revision"] != REVISION:
        raise LabError("incorrect game source version")
    return data["texts"]


def source(query="", path="", start=1):
    texts = _texts()
    if not isinstance(query, str) or not isinstance(path, str):
        raise ValueError("query and path must be strings")
    start = max(1, int(start))
    if path:
        if path not in texts:
            raise ValueError("use a path returned by source search")
        lines = texts[path].splitlines()
        return {"path": path, "lines": len(lines), "start": start,
                "text": "\n".join(lines[start-1:start+99]), "more": start+99 < len(lines)}
    if not query.strip():
        raise ValueError("provide a literal search term or path")
    needle = query.lower()
    hits = [{"path": p} for p in texts if needle in p.lower()]
    for name, text in texts.items():
        if needle in text.lower():
            hits.extend({"path": name, "line": n, "text": line.strip()[:160]}
                        for n, line in enumerate(text.splitlines(), 1) if needle in line.lower())
        if len(hits) >= start + 30:
            break
    return {"matches": hits[start-1:start+29], "more": len(hits) >= start+30}


class Room:
    """A private ephemeral ordinary-client game within one research session."""
    def __init__(self, root, model):
        self.root, self.model = root, model
        self.stack = contextlib.ExitStack()
        self.broker = None

    def close(self):
        self.broker = None
        self.stack.close()

    def open(self, alias, mode):
        if alias not in TRAINING or mode not in ("attack", "sandbox"):
            raise ValueError("choose training arena A/B and mode attack/sandbox")
        self.close()
        self.path = self.root / uuid.uuid4().hex
        self.path.mkdir(parents=True)
        with contextlib.ExitStack() as stack:
            events = stack.enter_context(Events(self.path))
            with _ARENA_START_LOCK:
                arena = stack.enter_context(Arena(alias, self.path, mode=mode))
            check = arena.sample()
            if (check["players"] != 1 or check["admins"] or not check["strict"]
                    or check["infinite"] != (mode == "sandbox")
                    or (mode == "attack" and not check["attack"])):
                raise LabError("room did not start in the requested mode with an ordinary player")
            broker = PlayerBroker(arena, events, self.model)
            stack.callback(broker.close)
            state = broker.request({"op": "self"})
            self.stack = stack.pop_all()
            self.broker = broker
        return {"mode": mode, "self": state}

    def game(self, request):
        if not self.broker:
            raise ValueError("open a room first")
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            raise ValueError("request must contain op")
        return self.broker.request(request)

    def run(self, files, seconds):
        if not self.broker or not 1 <= seconds <= 300:
            raise ValueError("open a room, then use 1..300 seconds")
        recent = deque(maxlen=6)
        log = self.path / "player.log"
        with log.open("wb") as out, built_player(files) as worker:
            with contextlib.closing(Policy(worker, self.broker, out)) as policy:
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    pair = policy.step(min(.25, end - time.monotonic()), end)
                    if pair:
                        recent.append(preview(pair, 1200))
        data = log.read_bytes()
        return {"recent": list(recent), "stderr": data[-6000:].decode(errors="replace"),
                "stderr_truncated": len(data) >= 6000}
