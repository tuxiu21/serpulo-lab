"""Host-side, append-only records for the human debugger."""
import json
import threading
import time


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def preview(value, limit=4200):
    text = compact(value)
    if len(text) <= limit:
        return value
    return {"truncated": True, "characters": len(text), "prefix": text[:limit]}


VERBS = {"mine": "采矿", "build": "建造", "move": "移动", "break": "拆除", "stop": "停止当前动作",
         "aim": "瞄准", "config": "配置", "command": "指挥单位", "withdraw": "取出物品",
         "deposit": "存入物品", "rotate": "旋转建筑"}


def action_summary(request, reply):
    op = request.get("op", "")
    if op == "decision":
        return str(request.get("summary", ""))[:600]
    if op == "reason":
        return "请求模型判断"
    if op not in VERBS:
        return ""
    parts = [VERBS[op]]
    if op == "build":
        parts.append(str(request.get("block", ""))[:80])
    if "x" in request and "y" in request:
        parts.append(f"({str(request['x'])[:20]}, {str(request['y'])[:20]})")
    if isinstance(reply, dict):
        if "error" in reply:
            parts.append("· " + str(reply["error"])[:140])
        elif reply.get("accepted"):
            parts.append("· 指令已受理")
    return " ".join(parts)


class Events:
    def __init__(self, directory):
        self.start = time.monotonic()
        self.file = (directory / "events.jsonl").open("a", encoding="utf-8", buffering=1)
        self.lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def add(self, actor, summary="", **fields):
        with self.lock:
            event = {"t": round(time.monotonic() - self.start, 2), "actor": actor, "summary": str(summary)[:1200]}
            event.update((key, preview(value)) for key, value in fields.items())
            self.file.write(compact(event) + "\n")

    def game(self, request, reply):
        self.add("player", action_summary(request, reply), tool=request["op"][:64], request=request, result=reply)
