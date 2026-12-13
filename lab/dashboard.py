"""Small read-only projections of V2 logs for the research dashboard."""
import json
import math
import re
import threading
import time
from pathlib import Path

from .common import ACTIONS, DATA, READS, TRAINING
from .records import MATCH_ID
from .state import controller_active, timestamp

ASSETS = {"/research": ("research.html", "text/html"), "/research.css": ("research.css", "text/css"),
          "/research.js": ("research.js", "text/javascript")}
ROOM_ID = re.compile("[a-f0-9]{32}")
PROJECT = re.compile("[a-zA-Z][a-zA-Z0-9_-]{0,39}")
PLAYER_TOOLS = READS | ACTIONS | {"decision", "reason", "reason_start", "reason_poll"}


def decode(raw):
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (ValueError, RecursionError):
        return {}


def read(path):
    try:
        return decode(path.read_bytes())
    except OSError:
        return {}


def tail(path, rows, limit=128 * 1024):
    """Read only complete journal entries even while a worker is appending."""
    try:
        with path.open("rb") as stream:
            offset = max(0, stream.seek(0, 2) - limit)
            stream.seek(offset)
            lines = stream.read(limit).split(b"\n")
    except OSError:
        return [], False
    complete = lines[1 if offset else 0:-1]
    items = [item for line in complete[-rows:] if (item := decode(line))]
    clipped = bool(offset or lines[-1] or len(items) < len(complete))
    return items, clipped


def fields(item, keys):
    # Never pass through arbitrary nested logs, workspace files, prompts or raw results.
    return {k: v for k in keys.split() if (v := item.get(k)) is not None
            and (isinstance(v, (str, int)) or isinstance(v, float) and math.isfinite(v))}


def note(row):
    out = fields(row, "time session kind")
    kind, text = row.get("kind"), row.get("text")
    if not isinstance(text, str):
        return None
    if kind in ("remember", "report"):
        out["text"] = text[:6000]
    elif kind == "practice":
        report = decode(text)
        out.update(fields(report, "version outcome duration progress enemy_core_damage enemy_base_damage"))
        gains = report.get("gains")
        if isinstance(gains, dict):
            out["gains"] = fields(gains, "drills smelters factories power_gen units heavy silicon graphite")
    elif kind == "evaluation":
        out.update(fields(decode(text), "round status candidate reason"))
    else:
        return None
    return out


def step(row):
    out = fields(row, "time session step tool effort model_seconds tool_seconds ok update match room thought_chars")
    if row.get("ok") is False:
        error = str(row.get("error", ""))
        code = re.match(r"exit (-?\d{1,5}):", error)
        categories = {"source path must be relative": "工作区路径无效", "player protocol failed": "玩家协议出错",
                      "sandbox command timed out": "沙箱命令超时", "invalid tool JSON": "工具参数格式错误"}
        out["failure"] = ("命令退出码 " + code[1] if code else
                          next((v for k, v in categories.items() if error.startswith(k)), "工具返回错误"))
    return out


def project(path, running):
    state = read(path)
    if not state:
        return None
    result = fields(state, "goal sessions updated last started budget effort")
    result["name"] = path.stem
    events, partial = tail(path.with_suffix(".events"), 96)
    notes, clipped = tail(path.with_suffix(".jsonl"), 32)
    result["events"] = [step(e) for e in events]
    result["notes"] = [entry for n in notes if (entry := note(n))]
    result["partial"] = partial or clipped
    activity = read(path.with_suffix(".activity")) if running else {}
    pid = activity.get("pid")
    if (type(pid) is int and pid > 0 and Path(f"/proc/{pid}").is_dir()
            and activity.get("session") == state.get("sessions")):
        result["activity"] = fields(activity, "phase since step tool update room thought_chars")
    return result


def player_events(directory):
    rows, partial = tail(directory / "events.jsonl", 160, 192 * 1024)
    relevant = []
    for row in rows:
        tool = row.get("tool")
        if row.get("actor") != "player" or not isinstance(tool, str) or tool not in PLAYER_TOOLS:
            continue
        event = fields(row, "t tool")
        reply = row.get("result")
        if isinstance(reply, dict) and "error" in reply:
            event["failed"] = True
        if tool == "decision" or tool in ACTIONS:
            summary = row.get("summary")
            if isinstance(summary, str):
                event["summary"] = summary[:600]
        # Collapse adjacent reads, keeping actions and explicit plan changes distinct.
        if relevant and tool in READS and tool == relevant[-1]["tool"] and not (
                event.get("failed") or relevant[-1].get("failed")):
            event["count"] = relevant.pop().get("count", 1) + 1
        relevant.append(event)
    return {"events": relevant, "partial": partial}


def practice_feed(data, item, live, owner=None):
    key = item.get("id")
    if not isinstance(key, str) or not MATCH_ID.fullmatch(key):
        return None
    directory = data / "matches" / key
    meta = read(directory / "meta.json")
    if meta.get("purpose") != "practice" or meta.get("arena") not in TRAINING:
        return None
    feed = {"id": key, "kind": "practice", "live": live, "owner": owner,
            **fields(meta, "arena seconds version"), **player_events(directory)}
    if live:
        feed.update(fields(item, "phase t wave requests decision"))
    else:
        feed.update(fields(read(directory / "result.json"), "outcome duration progress"))
    return feed


def feeds(data, root, projects):
    result = []
    practicing = [p["name"] for p in projects if p.get("activity", {}).get("tool") == "practice"]
    if practicing:
        current = read(data / "live.json")
        matches = current.get("active_matches") or [current]
        for item in matches:
            if item.get("id") == current.get("id"):
                item = current
            owner = practicing[0] if len(practicing) == len(matches) == 1 else None
            if item.get("purpose") == "practice" and (feed := practice_feed(data, item, True, owner)):
                result.append(feed)
    archived = []
    for p in projects:
        active_room = p.get("activity", {}).get("room")
        room = active_room
        for event in reversed(p["events"]):
            if "match" in event:
                archived.append((event.get("time", ""), event["match"], p["name"]))
            if not room and "room" in event:
                room = event["room"]
        directory = root / "rooms" / p["name"]
        if not room and directory.is_dir():
            # Legacy sessions did not record a room identifier.
            last = max((d for d in directory.iterdir() if ROOM_ID.fullmatch(d.name)),
                       key=lambda d: d.stat().st_mtime, default=None)
            room = last.name if last else None
        if isinstance(room, str) and ROOM_ID.fullmatch(room) and (directory / room).is_dir():
            result.append({"id": room, "kind": "room", "live": bool(active_room), "owner": p["name"],
                           **player_events(directory / room)})
    for _, key, name in sorted(archived, reverse=True)[:3]:
        if not any(x["id"] == key for x in result):
            if feed := practice_feed(data, {"id": key}, False, name):
                result.append(feed)
    return sorted(result, key=lambda f: (not f["live"], f["kind"] != "practice"))


def snapshot(data, profile, running):
    root = data / "v2" / profile
    paths = [path for path in root.glob("*.json") if PROJECT.fullmatch(path.stem)]
    paths.sort(key=lambda p: (p.stem != "lead", -p.stat().st_mtime))
    projects = [p for path in paths[:12] if (p := project(path, running))]
    usage, _ = tail(root / "usage.jsonl", 1)
    return {"time": timestamp(), "profile": profile, "controller": running,
            "projects": projects, "project_count": len(paths), "feeds": feeds(data, root, projects),
            "usage": fields(usage[-1], "time model session calls input_tokens output_tokens") if usage else {}}


def thought(data, profile, name, session, step_no):
    if not isinstance(name, str) or not PROJECT.fullmatch(name) or name in ("usage", "rooms", "thoughts"):
        raise ValueError("无效的项目名称")
    if not (type(session) is int and 1 <= session <= 1000000 and type(step_no) is int and 1 <= step_no <= 1000000):
        raise ValueError("无效的会话或步骤编号")
    path = data / "v2" / profile / "thoughts" / name / f"s{session}-{step_no}.json"
    row = read(path)
    if not row or not isinstance(row.get("thought"), str):
        raise FileNotFoundError(path)
    return fields(row, "time session step tool effort thought")


class Board:
    assets = {**ASSETS, "/": ASSETS["/research"]}

    def __init__(self, args):
        self.bind, self.profile = getattr(args, "bind", "127.0.0.1"), args.profile
        self.debug_port = getattr(args, "debug_port", getattr(args, "port", 8765))
        self.lock = threading.Lock()
        self.latest = None
        self.expires = 0

    def api(self, path, query):
        if path == "/api/research/thought":
            name = query.get("project", [""])[0]
            try:
                session = int(query.get("session", ["0"])[0])
                step_no = int(query.get("step", ["0"])[0])
            except ValueError as exc:
                raise ValueError("无效的会话或步骤编号") from exc
            return thought(DATA, self.profile, name, session, step_no)
        if path != "/api/research":
            raise FileNotFoundError(path)
        with self.lock:
            if self.latest is None or time.monotonic() > self.expires:
                self.latest = {**snapshot(DATA, self.profile, controller_active()), "debug_port": self.debug_port}
                self.expires = time.monotonic() + 1
            return self.latest
