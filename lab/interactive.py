"""A personal game and disposable development workspace. No training store writes."""
import contextlib
import json
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone

from .arena import Arena, PlayerBroker, Policy, built_player
from .common import LabError
from .events import Events, compact, preview
from .model import Model
from .sandbox import DEBUG_OWNER, Worker, source_id
from .training import DEV_TOOLS, PROTOCOL, WORKSPACE_TOOLS, function, model_call, workspace_call

DEBUG_TOOLS = [t for t in DEV_TOOLS if t["function"]["name"] in WORKSPACE_TOOLS] + [
    function("game", "Use one ordinary player SDK operation. request is a JSON object including op.", request="object"),
    function("run", "Build and run the current player.py in this same game for 1 to 300 seconds.", seconds="integer"),
    function("reply", "Answer the person in their language with observations and results.", text="string"),
]
DEBUG_SYSTEM = """You are an interactive Mindustry debugging partner. Answer the person's request in their language.
You work on a private copy of the policy in /work. You may inspect, edit, build and try generic code.
Use game to query or act as the ordinary player in this game. Use run to try the edited policy through the SDK.
Briefly state the intended change or observation. Finish with a concrete answer. Do not save map-specific
knowledge or locations in source. For a text-only provider use one JSON object with tool and arguments per turn,
or WRITE path followed by file contents, or SHELL followed by commands. A plain text answer ends your turn.
Available tools: read, edit, write, delete, shell, game, run, reply.
"""


class Interactive:
    def __init__(self, directory, alias, port, files, bind="127.0.0.1"):
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.directory = directory / self.id
        self.directory.mkdir(parents=True)
        self.files = files
        self.bind = bind
        self.meta = {"id": self.id, "purpose": "interactive", "arena": alias, "port": port,
                     "version": source_id(files), "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (self.directory / "meta.json").write_text(compact(self.meta))
        self.phase = "starting"
        self.error = ""
        self.lock = threading.RLock()
        self.closing = threading.Event()
        self.cancel = threading.Event()
        self.task = None
        self.broker = None
        self.players = None
        self.dialog = deque(maxlen=8)
        self.thread = threading.Thread(target=self.serve, name="interactive-match")

    def status(self):
        with self.lock:
            state = {**self.meta, "phase": self.phase, "error": self.error}
            if self.broker and self.broker.decision:
                state["decision"] = self.broker.decision
            if self.players is not None:
                state["players"] = self.players
            return state

    def serve(self):
        outcome = "closed"
        try:
            with Events(self.directory) as self.events, Worker(self.files, owner=DEBUG_OWNER) as self.dev, \
                    Arena(self.meta["arena"], self.directory, interactive_port=self.meta["port"],
                          interactive_bind=self.bind) as self.arena:
                try:
                    try:
                        model = Model()
                    except (LabError, OSError) as exc:
                        model = None
                        self.events.add("system", "模型未就绪", result={"error": str(exc)})
                    self.broker = PlayerBroker(self.arena, self.events, model)
                    self.events.add("system", "AI 待命，等待调试指令")
                    with self.lock:
                        self.phase = "standby"
                    next_sample = 0
                    while not self.closing.wait(.3):
                        if time.monotonic() >= next_sample:
                            self.players = self.arena.sample()["players"]
                            if self.arena.winner is not None:
                                outcome = "gameover"
                                break
                            next_sample = time.monotonic() + 2
                        try:
                            messages = self.arena.call({"op": "chat"})
                        except (OSError, EOFError, TimeoutError) as exc:
                            messages = {"error": str(exc)}
                        if not isinstance(messages, list):
                            self.reconnect(messages)
                            next_sample = 0
                            continue
                        for line in messages:
                            addressed = re.match(r"^@ai(?:\s+|[：:]\s*)(.+)$", line.strip(), re.I)
                            if addressed:
                                try:
                                    self.command(addressed[1])
                                except (ValueError, LabError) as exc:
                                    self.say(str(exc))
                finally:
                    with self.lock:
                        self.phase = "closing"
                        self.cancel.set()
                    if self.task:
                        self.task.join()
                    if self.broker:
                        self.broker.close()
                    self.events.add("system", "互动局已结束")
        except Exception as exc:
            outcome = "error"
            self.error = str(exc)[:1000]
        finally:
            report = {**self.status(), "outcome": outcome, "phase": "ended"}
            (self.directory / "result.json").write_text(compact(report))
            with self.lock:
                self.phase = "ended"

    def reconnect(self, cause):
        with self.lock:
            self.phase = "reconnecting"
            self.cancel.set()
        self.events.add("system", "AI 连接中断，正在重新加入当前互动局", result=cause)
        if self.task:
            self.task.join()
        while not self.closing.is_set():
            self.players = self.arena.sample()["players"]
            if self.arena.winner is not None:
                return
            try:
                self.arena.join_player()
            except (OSError, EOFError, TimeoutError, LabError) as exc:
                self.events.add("system", "AI 重连失败，稍后重试", result={"error": str(exc)})
                self.closing.wait(3)
                continue
            self.events.add("system", "AI 已回到当前对局，等待指令")
            with self.lock:
                self.phase = "standby"
            return

    def say(self, text):
        message = "AI · " + " ".join(text.split())[:95]
        self.arena.call({"op": "say", "text": message})

    def command(self, text):
        text = text.strip()
        if not text or len(text) > 4000:
            raise ValueError("消息长度应为 1 到 4000 个字符")
        with self.lock:
            if self.closing.is_set() or self.phase not in ("standby", "working"):
                raise LabError("互动局尚未就绪或已结束")
            if text.lower() in ("stop", "停止"):
                self.events.add("human", text)
                self.cancel.set()
                self.broker.request({"op": "stop"})
                return
            if self.phase == "working":
                raise LabError("AI 正在处理上一条指令，可发送 stop")
            self.events.add("human", text, request={"text": text})
            self.cancel.clear()
            self.phase = "working"
            self.task = threading.Thread(target=self.work, args=(text,), name="interactive-task")
            self.task.start()

    def work(self, text):
        try:
            direct = re.fullmatch(r"(?:run|试跑)(?:\s+(\d+))?", text, re.I)
            if direct:
                seconds = int(direct[1] or 30)
                self.events.add("debugger", "试跑当前策略", tool="run", request={"seconds": seconds})
                result = self.trial(seconds)
                self.events.add("debugger", "试跑结束", tool="run", result=result)
                answer = f"试跑结束，共处理 {result['requests']} 次玩家请求。"
            else:
                answer = self.converse(text)
            if self.cancel.is_set():
                answer = "已停止，AI 待命。"
            self.events.add("assistant", answer, result=answer)
            self.say(answer)
        except Exception as exc:
            error = str(exc)[:900] or type(exc).__name__
            self.events.add("assistant", "调试指令结束", result={"error": error})
            with contextlib.suppress(Exception):
                self.say(error)
        finally:
            with self.lock:
                if self.phase == "working":
                    self.phase = "standby"

    def trial(self, seconds):
        if not 1 <= seconds <= 300:
            raise ValueError("试跑时长应为 1 到 300 秒")
        before = sum(self.broker.calls.values())
        recent = deque(maxlen=4)
        path = self.directory / "player.log"
        with path.open("ab") as log:
            offset = log.tell()
            try:
                with built_player(self.dev.snapshot(), DEBUG_OWNER) as worker:
                    if not self.cancel.is_set():
                        with contextlib.closing(Policy(worker, self.broker, log)) as policy:
                            deadline = time.monotonic() + seconds
                            while not self.cancel.is_set() and time.monotonic() < deadline:
                                step = policy.step(min(.2, deadline - time.monotonic()), deadline)
                                if step:
                                    recent.append(preview({"request": step[0], "result": step[1]}, 1500))
            finally:
                self.broker.request({"op": "stop"})
                with path.open("rb") as diagnostics:
                    diagnostics.seek(max(offset, path.stat().st_size - 8000))
                    stderr = diagnostics.read().decode(errors="replace")
                self.dev.exec(["sh", "-c", "cat > /tmp/last-player.log"], stderr)
        return {"requests": sum(self.broker.calls.values()) - before - 1, "recent": list(recent),
                "stderr": stderr, "cancelled": self.cancel.is_set()}

    def converse(self, text):
        model = self.broker.model
        if not model:
            raise LabError("请先配置宿主模型，或用 run 30 直接试跑策略")
        messages = [{"role": "system", "content": DEBUG_SYSTEM + PROTOCOL}, *self.dialog,
                    {"role": "user", "content": text}]
        for _ in range(12):
            response = model.completion(messages, tools=DEBUG_TOOLS, timeout=60)
            if self.cancel.is_set():
                return "已停止"
            native = (response.get("tool_calls") or [None])[0]
            assistant = {"role": "assistant", "content": response.get("content") or ""}
            if native:
                assistant["tool_calls"] = [native]
            messages.append(assistant)
            try:
                call = model_call(assistant, native)
            except ValueError:
                if native or not assistant["content"].strip():
                    raise
                answer = assistant["content"]
                break
            tool = call["tool"]
            self.events.add("debugger", assistant["content"] if native else "", tool=tool, request=call)
            try:
                if tool == "reply":
                    answer = str(call["text"])
                    self.events.add("debugger", tool=tool, result=answer)
                    break
                if tool in WORKSPACE_TOOLS:
                    result = workspace_call(self.dev, call)
                elif tool == "run":
                    result = self.trial(int(call["seconds"]))
                elif tool == "game":
                    q = call["request"]
                    if isinstance(q, str):
                        q = json.loads(q)
                    if not isinstance(q, dict) or not isinstance(q.get("op"), str):
                        raise ValueError("game requires an object with op")
                    result = self.broker.request(q)
                else:
                    raise ValueError("unknown debug tool")
            except (LabError, KeyError, ValueError, TypeError) as exc:
                result = {"error": str(exc)[:3500]}
            self.events.add("debugger", tool=tool, result=result)
            if self.cancel.is_set():
                return "已停止"
            feedback = {"role": "user", "content": compact(preview(result, 18000))}
            if native:
                feedback.update(role="tool", tool_call_id=native["id"])
            messages.append(feedback)
        else:
            answer = "本次调试已用完 12 个开发步骤，可在窗口查看调用结果。"
        self.dialog.extend([{"role": "user", "content": text}, {"role": "assistant", "content": answer[:4000]}])
        return answer

    def close(self):
        self.closing.set()
        with self.lock:
            self.cancel.set()
        self.thread.join()
