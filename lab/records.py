"""Read the current and archived human-facing evidence, including pre-debugger matches."""
import contextlib
import json
import re

from .common import DATA, LabError
from .events import action_summary, preview
from .state import Store
from .training import model_call

PAGE = 40
MATCH_ID = re.compile(r"[0-9]{8}T[0-9]{6}-[a-f0-9]{8}")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def matches(scope):
    if scope == "training":
        return DATA / "matches"
    if scope == "interactive":
        return DATA / "debug" / "matches"
    raise ValueError("无效的对局类型")


def db():
    if not (DATA / "lab.sqlite3").is_file():
        raise LabError("请先运行 ./labctl setup")
    return contextlib.closing(Store(readonly=True).db)


def records(scope, before, active):
    if scope == "rounds":
        if before and not re.fullmatch(r"[1-9][0-9]{0,15}", before):
            raise ValueError("无效的轮次")
        with db() as conn:
            rows = conn.execute("SELECT id,profile,status,created FROM rounds WHERE id < ? ORDER BY id DESC LIMIT ?",
                                (int(before) if before else 2**63-1, PAGE+1)).fetchall()
            items = [dict(r) for r in rows[:PAGE]]
    else:
        root = matches(scope)
        rows = sorted((p.name for p in root.iterdir() if MATCH_ID.fullmatch(p.name) and (not before or p.name < before)),
                      reverse=True) if root.is_dir() else []
        items = []
        for key in rows[:PAGE]:
            meta = match_meta(root / key, key, active)
            items.append({k: meta[k] for k in ("id", "purpose", "arena", "phase", "outcome", "version") if k in meta})
    return {"items": items, "more": len(rows) > PAGE}


def match_meta(directory, key, active):
    if active.get("id") == key and active.get("phase") != "ended":
        return active
    if not directory.is_dir():
        raise FileNotFoundError(key)
    result = read_json(directory / "result.json")
    if result:
        return result
    return {"id": key, **read_json(directory / "meta.json"), "phase": "interrupted"}


def lines(path):
    if path.is_file():
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue


def legacy_events(directory):
    events = []
    for name in ("trace.jsonl", "observations.jsonl"):
        last = 0
        for row in lines(directory / name):
            last = row.get("t", last)
            if "omitted_actions" in row:
                events.append({"t": last, "actor": "system", "summary": f"原日志省略 {row['omitted_actions']} 个动作"})
            else:
                q = row.get("request") or {"op": row.get("op", "?")}
                reply = row.get("reply")
                event = {"t": last, "actor": "player", "summary": action_summary(q, reply),
                         "tool": q.get("op", "?"), "request": preview(q)}
                event["result"] = preview(row if row.get("truncated") else reply)
                events.append(event)
    return sorted(events, key=lambda e: e["t"])


def round_events(key):
    events = []
    last_tool = {}
    for entry in lines(DATA / "rounds" / key / "developer.jsonl"):
        step = entry.get("step")
        event = {"step": step, "actor": "developer", "summary": ""}
        if "reply" in entry:
            reply = entry["reply"]
            native = (reply.get("tool_calls") or [None])[0]
            content = reply.get("content") or ""
            try:
                call = model_call(reply, native)
                last_tool[step] = call["tool"]
                event.update(tool=call["tool"], request=preview(call))
                if native:
                    event["summary"] = content[:1000]
                elif call["tool"] == "submit":
                    event["summary"] = str(call.get("hypothesis", ""))[:1000]
            except (ValueError, KeyError, TypeError):
                event["summary"] = content[:1000]
        elif "result" in entry:
            event.update(tool=last_tool.get(step, "?"), result=preview(entry["result"]))
        events.append(event)
    return events


def page_list(rows, before, after):
    end = min(len(rows), before) if before is not None else len(rows)
    start = max(0, end - PAGE) if after is None else min(after, end)
    end = min(end, start + PAGE)
    return {"events": rows[start:end], "before": start, "after": end, "older": start > 0, "newer": end < len(rows)}


def page_file(path, before, after):
    # Byte cursors let a live poll read only new complete records. Backward reads also stay bounded.
    with path.open("rb") as f:
        size = f.seek(0, 2)
        end = min(size, before) if before is not None else size
        start = min(after, end) if after is not None else end
        if after is None:
            chunks, count = [], 0
            while start and count <= PAGE:
                pos = max(0, start - 65536)
                f.seek(pos)
                chunk = f.read(start - pos)
                chunks.append(chunk)
                count += chunk.count(b"\n")
                start = pos
            data = b"".join(reversed(chunks))
            complete = data[:data.rfind(b"\n")+1].splitlines(keepends=True)
            start += sum(map(len, complete[:-PAGE]))
        f.seek(start)
        events = []
        cursor = start
        while len(events) < PAGE and cursor < end:
            line = f.readline(end - cursor)
            if not line.endswith(b"\n"):
                break
            events.append(json.loads(line))
            cursor += len(line)
        return {"events": events, "before": start, "after": cursor, "older": start > 0,
                "newer": len(events) == PAGE and cursor < end}


def timeline(scope, key, before, after, active):
    if before is not None and after is not None or any(n is not None and n < 0 for n in (before, after)):
        raise ValueError("无效的分页参数")
    if scope == "rounds":
        if not re.fullmatch(r"[1-9][0-9]{0,15}", key):
            raise ValueError("无效的轮次")
        with db() as conn:
            row = conn.execute("SELECT * FROM rounds WHERE id=?", (int(key),)).fetchone()
            if not row:
                raise FileNotFoundError(key)
            meta = {**dict(row), "detail": json.loads(row["detail"])}
        return {"meta": meta, **page_list(round_events(key), before, after)}
    if not MATCH_ID.fullmatch(key):
        raise ValueError("无效的对局编号")
    directory = matches(scope) / key
    meta = match_meta(directory, key, active)
    path = directory / "events.jsonl"
    if path.is_file():
        return {"meta": meta, **page_file(path, before, after)}
    return {"meta": meta, "legacy": True, **page_list(legacy_events(directory), before, after)}
