"""Persistent V2 research. A session is a compute slice, never a promotion deadline."""
import concurrent.futures
import contextlib
import copy
import json
import os
import re
import subprocess
import time
from datetime import datetime

from .arena import prune_matches
from .common import DATA, TRAINING, CandidateError, LabError
from .events import compact, preview
from .experiments import Room, source, CATALOG
from .sandbox import Worker, check_sources, source_id, source_path
from .state import Store, timestamp
from .training import (DEV_TOOLS, PROTOCOL, WORKSPACE_TOOLS, _incumbent_baseline,
                       check_general, function, lookup_game_spec, model_call, practice,
                       previous_feedback, round_once, workspace_call)

GOAL = """Win previously unseen medium-difficulty Serpulo attack maps as an ordinary external player.
Choose your own research agenda, development method and playing architecture (any mix of code and inference).
You have many sessions. No requirement to submit or improve a score this session. Try to establish causes with
experiments. Preserve useful negative results and unfinished work. Distinguish observations from hypotheses.
Only normal client actions and observations. Never persist map identities, coordinates, layouts, wave scripts
or map-specific knowledge in files, reports or memory. No validation data beyond supplied aggregates.
Your private /work persists across sessions as UTF-8 text files including unfinished code (128 files, 512kB
total, 160kB/file; build/ and caches excluded). Keep build.sh and player.py present. Keep any private
research tools and notes under research/; everything else is the playable snapshot. /tmp is temporary.
Exercise any tools you want. One tool per message. If tool calling is unavailable, output a single JSON
object with "tool" and its named arguments. Include a short public 'update' in Chinese with each tool:
the observable result or the purpose of this action (one sentence, up to 120 characters). No private
reasoning, code, map details or coordinates. A plain final answer or report ends this slice and is saved
for next time. Record general conclusions and next steps. Timed practices and rooms cannot promote.
practice copies your latest diagnostics to /tmp/last-player.log, /tmp/last-actions.jsonl and
/tmp/last-observations.jsonl (bounded JSONL with t, request, reply or truncated preview). Use shell for analysis.
The judge compares win count, then fewer losses, then progress (enemy core/base damage, units and economy).
Standard uses 480s at 1x, repeats marginal results and checks independent validation. Aim for actual wins.
"""
LEAD = """You are the persistent lead. You own integration. Research yourself or delegate independent tasks.
Delegation runs named researchers concurrently and returns their reports. Existing names resume their own
workspaces; new names fork your current playable files. Review results before selectively importing files.
Only submit a tested general player when ready. Submission ends this slice and invokes the independent judge.
Rejection never rolls back your workspace. You may fetch files from 'champion' to undo a change.
"""
COMMON = [copy.deepcopy(t) for t in DEV_TOOLS if t["function"]["name"] in WORKSPACE_TOOLS | {"practice", "game_spec"}] + [
    function("source", "Search public v160.8 Java by literal query or read exact returned path. start is 1-based.",
             required=[], query="string", path="string", start="integer"),
    function("room", "Open/reset private persistent game within this session. mode attack or vanilla sandbox.",
             arena="string", mode="string"),
    function("game", "Perform a single ordinary SDK request in open room, including op.", request="object"),
    function("run", "Run current player in open room for 1..300 seconds, keeping the game alive.", seconds="integer"),
    function("close_room", "Close open room."),
    function("remember", "Save a general finding, hypothesis or plan without ending this session.", text="string"),
    function("report", "Finish this session with a durable general handoff, including failed experiments.", text="string"),
    function("recall", "Search your past notes and reports, newest first. Empty query for latest.", query="string"),
    function("inspect", "List files or read one path in project 'champion' or another named workspace.",
             required=["project"], project="string", path="string"),
    function("adopt", "Copy selected files from a project or champion, overwriting same paths. Comma-separated.",
             project="string", paths="string"),
]
DELEGATE = function("delegate", "Start or resume independent projects. Each task has a stable name and a goal.",
                    tasks="array")
DELEGATE["function"]["parameters"]["properties"]["tasks"]["items"] = {
    "type": "object", "required": ["name", "goal"],
    "properties": {"name": {"type": "string"}, "goal": {"type": "string"}}}
LEAD_TOOLS = COMMON + [DELEGATE, copy.deepcopy(next(t for t in DEV_TOOLS if t["function"]["name"] == "submit"))]
for schema in LEAD_TOOLS:
    schema["function"]["parameters"]["properties"]["update"] = {
        "type": "string", "description": "Public progress caption in Chinese."}


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(compact(value), encoding="utf8")
    tmp.replace(path)


def project_name(name):
    if (not isinstance(name, str) or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,39}", name)
            or name in ("usage", "rooms", "thoughts")):
        raise ValueError("use a short ASCII project identifier")
    return name


def extract_thought(response):
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts = [p.get("text") or p.get("content") or "" for p in value if isinstance(p, dict)]
            text = "\n".join(p for p in parts if isinstance(p, str) and p.strip())
            if text.strip():
                return text
    return ""


def text_arg(value, limit=6000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"provide 1..{limit} characters of text")
    check_general({"note": value})
    return value


def playable(files):
    policy = {k: v for k, v in files.items() if not k.startswith("research/")}
    check_sources(policy)
    check_general(policy)
    return policy


def journal(path, item):
    with path.open("a", encoding="utf8") as log:
        log.write(compact({"time": timestamp(), **item}) + "\n")


def read_state(root, name):
    return json.loads((root / (project_name(name) + ".json")).read_text())


def overview(root):
    items = {}
    for path in sorted(root.glob("*.json")):
        state = read_state(root, path.stem)
        items[path.stem] = {k: state.get(k) for k in
                            ("goal", "sessions", "updated", "last", "last_step", "report", "base")}
    return items


def hourly_usage(root, now):
    path = root / "usage.jsonl"
    total = 0
    if path.exists():
        for line in reversed(path.read_text().splitlines()):
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if datetime.fromisoformat(entry["time"]).timestamp() <= now - 3600:
                break
            total += entry["input_tokens"] + entry["output_tokens"]
    return total


def history(store, profile):
    rows = store.history(profile, 20)
    champion = store.champion(profile)
    return {"baseline": _incumbent_baseline(rows, champion, None),
            "recent": [{"round": r["id"], "status": r["status"],
                        **previous_feedback(r["detail"], set(), store, include_practice_when_evaluated=False)}
                       for r in rows[:4]]}


class Session:
    def __init__(self, root, name, goal, initial, champion, model, args):
        self.root, self.name, self.champion = root, project_name(name), champion
        self.model, self.args = model, args
        self.lead = name == "lead"
        self.path = root / (name + ".json")
        self.notes = root / (name + ".jsonl")
        self.trace = root / (name + ".events")
        self.activity = root / (name + ".activity")
        self.thoughts = root / "thoughts" / name
        self.state = read_state(root, name) if self.path.exists() else {
            "files": initial, "base": source_id(initial), "sessions": 0, "recent": []}
        self.state["goal"] = goal
        self.lab = Room(root / "rooms" / name, model)
        self.practices = []
        self.submission = None
        self.spawned = 0
        self.done = False

    def save(self, action):
        self.state.update(last=action, updated=timestamp())
        atomic(self.path, self.state)

    def signal(self, phase, **fields):
        # Ephemeral observer data never enters the next model turn or the judge.
        with contextlib.suppress(OSError):
            if phase is None:
                self.activity.unlink(missing_ok=True)
                return
            if self.lab.broker and (phase == "model" or fields.get("tool") in ("game", "run")):
                fields["room"] = self.lab.path.name
            atomic(self.activity, {"pid": os.getpid(), "session": self.state["sessions"],
                                   "phase": phase, "since": timestamp(), **fields})

    def save_thought(self, step, tool, effort, thought):
        # Host-only observer sidecar: never fed back to the model, workspace container or judge.
        if not thought:
            return 0
        with contextlib.suppress(OSError):
            self.thoughts.mkdir(mode=0o700, parents=True, exist_ok=True)
            atomic(self.thoughts / f"s{self.state['sessions']}-{step}.json", {
                "time": timestamp(), "session": self.state["sessions"], "step": step,
                "tool": tool, "effort": effort or "default", "thought": thought,
            })
        return len(thought)

    def record(self, kind, text):
        note = {"kind": kind, "text": text_arg(text)}
        journal(self.notes, {"session": self.state["sessions"], **note})
        self.state["recent"] = (self.state["recent"] + [note])[-6:]
        if kind == "report":
            self.state["report"] = text
        self.save(kind)
        return "saved"

    def checkpoint(self):
        files = self.dev.snapshot()
        check_general(files)
        self.state["files"] = files
        self.save("checkpoint")

    def peer(self, project):
        if project == "champion":
            return self.champion
        if not self.lead and project not in ("lead", self.name):
            raise ValueError("use champion or lead")
        return read_state(self.root, project)["files"]

    def delegate(self, tasks):
        if not self.lead or not isinstance(tasks, list) or not 1 <= len(tasks) <= self.args.researchers - self.spawned:
            raise ValueError("exceeded researcher budget for this slice")
        goals = {}
        for task in tasks:
            name = project_name(task["name"])
            if name in ("champion", "lead") or name in goals:
                raise ValueError("choose distinct non-reserved names")
            goals[name] = text_arg(task["goal"], 2000)
        self.lab.close()
        self.spawned += len(goals)
        seed = playable(self.state["files"])
        def work(name):
            agent = Session(self.root, name, goals[name], seed, self.champion, self.model, self.args)
            try:
                return agent.run({"parent": "lead"})
            except (LabError, OSError, ValueError, TimeoutError, EOFError, subprocess.SubprocessError) as err:
                agent.save("interrupted")
                return {"error": str(err)[:500], "workspace_retained": True}
            finally:
                agent.signal(None)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(goals)) as pool:
            return dict(zip(goals, pool.map(work, goals)))

    def dispatch(self, store, call):
        op = call["tool"]
        if op in WORKSPACE_TOOLS:
            try:
                return workspace_call(self.dev, call)
            finally:
                if op != "read":
                    self.checkpoint()
        if op in ("remember", "report"):
            result = self.record(op, call["text"])
            self.done = op == "report"
            return result
        if op == "recall":
            if not isinstance(call["query"], str):
                raise ValueError("expected a literal search string")
            query = call["query"].lower()
            if not self.notes.exists():
                return []
            return [json.loads(line) for line in reversed(self.notes.read_text().splitlines())
                    if query in line.lower()][:10]
        if op == "delegate":
            return self.delegate(call["tasks"])
        if op in ("inspect", "adopt"):
            files = self.peer(call["project"])
            if op == "inspect":
                if call.get("path") in (None, "", ".", "/work"):
                    return sorted(files)
                return files[source_path(call["path"])]
            if not isinstance(call.get("paths"), str):
                raise ValueError("paths must be comma separated")
            paths = [source_path(p.strip()) for p in call["paths"].split(",")]
            chosen = {p: files[p] for p in paths}
            check_sources({**self.state["files"], **chosen})
            for path, content in chosen.items():
                workspace_call(self.dev, {"tool": "write", "path": path, "content": content})
            self.checkpoint()
            return {"copied": paths}
        if op == "game_spec":
            return lookup_game_spec(call.get("query", "catalog"))
        if op == "source":
            return source(call.get("query", ""), call.get("path", ""), call.get("start", 1))
        if op == "room":
            return self.lab.open(call["arena"], call["mode"])
        if op == "close_room":
            self.lab.close()
            return "closed"
        if op == "game":
            return self.lab.game(call["request"])
        if op == "run":
            return self.lab.run(playable(self.state["files"]), int(call["seconds"]))
        if op == "practice":
            alias, seconds = call["arena"], int(call["seconds"])
            if alias not in TRAINING or not 10 <= seconds <= 600:
                raise ValueError("choose A/B and 10..600 seconds")
            self.lab.close()
            result = practice(self.dev, self.model, alias, seconds, self.practices, store,
                              files=playable(self.state["files"]))
            report = result["report"]
            summary = {k: report[k] for k in ("outcome", "progress", "gains", "duration",
                       "enemy_core_damage", "enemy_base_damage") if k in report}
            self.record("practice", compact({"version": result["version"], **summary}))
            return result
        if op == "submit" and self.lead:
            self.checkpoint()
            files = playable(self.state["files"])
            if files == self.champion:
                raise CandidateError("no player changes; use report to save findings")
            meta = {k: text_arg(call[k], 2000) for k in ("hypothesis", "change", "expected")}
            meta.update(submission="v2", practices=self.practices)
            with Worker(files) as player:
                player.build()
            self.record("report", compact({k: meta[k] for k in ("hypothesis", "change", "expected")})[:5000])
            self.submission = files, meta
            self.done = True
            return "queued for independent evaluation"
        raise ValueError("unknown or unavailable tool")

    def run(self, context):
        """Separate conversations and SQLite connections even when researchers run in parallel."""
        effort = self.args.lead_effort if self.lead else self.args.worker_effort
        tools = LEAD_TOOLS if self.lead else COMMON
        budget = self.args.steps if self.lead else self.args.worker_steps
        role = LEAD if self.lead else (
            "You are an independent researcher. Pursue the assigned goal. Keep your own changes and "
            "report findings, evidence, uncertainties and relevant filenames to the lead. You cannot submit.")
        self.state["sessions"] += 1
        self.state.update(budget=budget, effort=effort, started=timestamp())
        self.save("starting")
        self.signal("starting")
        payload = {**context, "name": self.name, "goal": self.state["goal"],
                   "session": self.state["sessions"], "champion": source_id(self.champion),
                   "files": sorted(self.state["files"]), "latest_report": self.state.get("report"),
                   "recent_records": self.state["recent"], "last_step": self.state.get("last_step"),
                   "source_available": CATALOG.is_file(), "steps": budget,
                   "researcher_slots": self.args.researchers if self.lead else 0}
        messages = [{"role": "system", "content": GOAL + role + "\n" + PROTOCOL},
                    {"role": "user", "content": compact(payload)}]
        schemas_added = False
        store = Store()
        with contextlib.closing(store.db), contextlib.closing(self.lab), Worker(self.state["files"]) as self.dev:
            for step in range(1, budget + 1):
                left = budget - step
                if not self.model.native_tools and not schemas_added:
                    messages[0]["content"] += "\nTools: " + compact(tools)
                    schemas_added = True
                # Trim whole turns only. Never leave an orphaned tool result.
                while len(messages) > 6 and sum(len(str(x)) for x in messages[2:]) > 95000:
                    del messages[2:4]
                self.signal("model", step=step)
                start = time.monotonic()
                response = self.model.completion(messages, tools=tools, max_tokens=16384,
                                                 timeout=210, reasoning_effort=effort)
                elapsed = round(time.monotonic() - start, 2)
                native = (response.get("tool_calls") or [None])[0]
                assistant = {"role": "assistant", "content": response.get("content") or ""}
                if native:
                    assistant["tool_calls"] = [native]
                    # Preserve provider continuation only in the current conversation.
                    if response.get("reasoning_content"):
                        assistant["reasoning_content"] = response["reasoning_content"]
                messages.append(assistant)
                op = "invalid"
                caption = {}
                thought = extract_thought(response)
                thought_chars = 0
                action_start = time.monotonic()
                try:
                    try:
                        call = model_call(assistant, native)
                    except ValueError:
                        if native or not assistant["content"].strip():
                            raise
                        call = {"tool": "report", "text": assistant["content"]}
                    if not isinstance(call.get("tool"), str) or call["tool"] not in {t["function"]["name"] for t in tools}:
                        raise ValueError("unknown tool")
                    op = call["tool"]
                    if "update" in call:
                        with contextlib.suppress(ValueError, CandidateError):
                            caption["update"] = text_arg(call.pop("update"), 120).strip()
                    thought_chars = self.save_thought(step, op, effort, thought)
                    thought_meta = {"thought_chars": thought_chars} if thought_chars else {}
                    print(f"v2 {self.name} #{self.state['sessions']} step {step}/{budget} "
                          f"{effort} {elapsed}s {op}", flush=True)
                    self.signal("tool", step=step, tool=op, **caption, **thought_meta)
                    self.save(op)
                    result = self.dispatch(store, call)
                except (LabError, ValueError, KeyError, TypeError, OSError, EOFError, subprocess.SubprocessError) as exc:
                    if thought and not thought_chars:
                        thought_chars = self.save_thought(step, op, effort, thought)
                    result = {"error": str(exc)[:1600] or type(exc).__name__}
                failed = isinstance(result, dict) and "error" in result
                info = {"session": self.state["sessions"], "step": step, "tool": op,
                        "effort": effort, "model_seconds": elapsed, "ok": not failed,
                        "tool_seconds": round(time.monotonic() - action_start, 2), **caption}
                if thought_chars:
                    info["thought_chars"] = thought_chars
                if op == "room" and not failed:
                    info["room"] = self.lab.path.name
                if op == "practice" and not failed and self.practices:
                    info["match"] = self.practices[-1]
                if failed:
                    info["error"] = str(result["error"])[:240]
                journal(self.trace, info)
                self.state["last_step"] = {k: info[k] for k in ("step", "tool", "ok")}
                self.save(op)
                if self.done:
                    break
                feedback = {"steps_left": left, "result": preview(result, 18000)}
                if left <= 2:
                    feedback["notice"] = "Use report for a durable handoff. Unfinished work persists."
                msg = {"role": "user", "content": compact(feedback)}
                if native:
                    msg.update(role="tool", tool_call_id=native["id"])
                messages.append(msg)
            if not self.done:
                # Preserve a handoff even when the final tool consumed the full slice.
                self.signal("handoff", step=budget)
                summary = self.model.chat([*messages, {"role": "user", "content":
                    "Session over. Write a concise general handoff: findings, failures, next experiment, "
                    "changed files. No tool call, map details or coordinates."}],
                    max_tokens=2048, timeout=90, reasoning_effort=effort)
                if summary.strip():
                    self.record("report", summary[:6000])
                else:
                    self.save("paused")
        return {"report": self.state.get("report"), "files": sorted(self.state["files"]),
                "sessions": self.state["sessions"], "last": self.state["last"]}


def cycle(store, model, args):
    root = DATA / "v2" / args.profile
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    version = store.champion(args.profile)
    champion = store.files(version)
    lead = Session(root, "lead", "Independently reach the long-term goal and integrate proven results.",
                   champion, champion, model, args)
    projects = overview(root)
    projects.pop("lead", None)
    projects = {name: {"goal": p["goal"][:240], "report": (p["report"] or "")[:500],
                       "sessions": p["sessions"]} for name, p in projects.items()}
    start = (model.calls, model.input_tokens, model.output_tokens)
    try:
        print(f"v2 starting session {lead.state['sessions'] + 1}, champion={version}", flush=True)
        lead.run({"profile": args.profile, "projects": projects, **history(store, args.profile)})
        if lead.submission:
            lead.signal("evaluating")
            status = round_once(store, model, args.profile, 0, jobs=args.jobs, submission=lead.submission)
            row = store.history(args.profile, 1)[0]
            lead.record("evaluation", compact({"round": row["id"], "status": status,
                        "candidate": row["candidate"], "reason": row["detail"].get("reason", "")[:240]}))
            return status
        return "research"
    finally:
        lead.signal(None)
        usage = [a-b for a,b in zip((model.calls, model.input_tokens, model.output_tokens), start)]
        journal(root / "usage.jsonl", {"session": lead.state["sessions"], "model": model.model,
                "calls": usage[0], "input_tokens": usage[1], "output_tokens": usage[2]})
        print(f"v2 session usage calls/input/output={usage}", flush=True)
        prune_matches()
