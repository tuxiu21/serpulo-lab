import json
import re

from .arena import CandidateMatchError, play
from .common import DATA, MAPS, TRAINING, CandidateError, LabError
from .sandbox import Worker, source_path

# Frozen evaluation policies. Quick has a separate champion and is never mixed with standard.
PROFILES = {"quick": (("B",), 32, 1), "standard": (TRAINING, 480, 2)}
PROTOCOL = """Import game from sdk. game(op, **args) returns a JSON value or raises ValueError.
self: own unit {id,type,x,y,hp,maxHp,plans,carry,item,capacity}, core {x,y,items}, width,height,wave,waveSeconds.
units: optional team,id,offset,limit. buildings: optional team,block,offset,limit. Both return {rows,total}.
area(x,y,radius<=12): {tiles:[{x,y,floor,overlay,ore?,block,rot?,anchorX?,anchorY?,solid,team?}]}.
building(x,y): building or null. Own buildings expose items, progress, payload, front, power, belt contents as applicable.
catalog(): list ordinary blocks, items, units and readable sensor names. block(name): cost, size, factory plans, capacity.
sense(fields=[...],x,y) or sense(fields=[...],id=unit_id): ordinary game logic sensor readings for your own entities.
packets(after=sequence,limit=8): received vanilla RPC bodies (type,seq,base64), including entity/block/state snapshots.
Under fog only server-filtered entity snapshots are available. Advance using the last seq.
world(offset=0,length=12000): chunks of the original zlib WorldStream from your own login on fog-free maps.
Returns {size,offset,next,base64}. Raw map data is for this match only.
canBuild(x,y,block,rot=0): {valid:bool}.
move/mine(x,y); build(x,y,block,rot=0); break(x,y); stop(); aim(x,y,shoot=True);
config(x,y,value=unit or item name or integer); rotate(x,y,clockwise=True);
withdraw(x,y,item,amount), deposit(x,y) require transfer range. command(x,y,ids=[...],attack=False).
decision(summary) records a short player-facing intent when your plan changes.
reason(prompt) can ask the host model for text up to 12 times per match. Output uses the same match clock.
Coordinates are in tiles. Rotations 0,1,2,3 are east,north,west,south. Use on-demand observations.
Build/mine approach the requested target. Other logistics and elapsed-position history are yours to program.
Keep player.py running until the judge ends the match. Only SDK messages go to stdout. Debug logs go to stderr.
Python 3.12, POSIX sh and JDK 21 are installed. Write generated binaries under build/, keep source elsewhere.
"""
SYSTEM = """You develop and train an autonomous Mindustry player. Win attack games against previously unseen
Serpulo maps using a normal external client. Discover your own curriculum. Every round begins with the
incumbent's general source. Work in /work in an isolated Docker container. You can add/change/delete tools,
write Python or Java helpers, compile and run tests, and play real practice matches. Your durable deliverable
is your generic source and strategy. No map identity, saved layouts, absolute action coordinates or wave
scripts tied to a particular map. Keep stored experiment notes generic as well. Temporary per-match locations and planning offsets are allowed. You may
read only ordinary player observations. The judge uses the stock server at normal speed.
Choose a concrete, testable weakness yourself. Start with achievable progress when the policy is primitive.
Working code matters. Use reports and try small experiments before submitting if helpful.
Practice executes player.py and returns its stderr, sampled player-visible readings and actions in /tmp.
Reserve a step to submit a changed, working version. Keep one-off diagnostic output in /tmp.
Use the supplied native function tools one at a time. If this provider exposes text only,
send one tool call per turn. To write source code, put WRITE and its path on the
first line, then the complete literal file on subsequent lines. No JSON escaping or code fences
are needed. For a shell script use SHELL on the first line and the literal commands below.
Other tools accept one JSON object. Examples:
{"tool":"read","path":"player.py"}
{"tool":"write","path":"tools/routing.py","content":"complete UTF-8 file"}
{"tool":"delete","path":"obsolete.py"}
{"tool":"shell","command":"ls -l; sh build.sh"} (inside your disposable working container)
{"tool":"practice","arena":"A or B","seconds":25} (real match; a temporary action trace is supplied)
{"tool":"read_version","version":"a prior candidate id","path":"player.py"}
{"tool":"submit","hypothesis":"problem and cause","change":"how this implementation addresses it",
 "expected":"what should improve, measurably"}
Use only relative paths for source. build.sh builds from scratch; player.py is the executable policy.
The submit tool freezes the whole text source. If time runs out, the judge tries the last changed,
buildable source. Informal practice scores cannot promote a version.
"""

def function(name, description, **fields):
    types = {key: {"type": dtype} for key, dtype in fields.items()}
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": types, "required": list(fields)}}}


DEV_TOOLS = [
    function("read", "Read a workspace source file", path="string"),
    function("write", "Create or replace an entire UTF-8 source file", path="string", content="string"),
    function("delete", "Remove a workspace file", path="string"),
    function("shell", "Run a development command in the disposable container", command="string"),
    function("practice", "Test the current source in a real training match (A or B)", arena="string", seconds="integer"),
    function("read_version", "Read reusable code from a recent candidate", version="string", path="string"),
    function("submit", "Freeze the updated source for the independent judge",
             hypothesis="string", change="string", expected="string"),
]


WORKSPACE_TOOLS = {"read", "write", "delete", "shell"}


def workspace_call(dev, call):
    tool = call["tool"]
    if tool == "read":
        return dev.exec(["cat", "--", source_path(call["path"])])
    elif tool == "write":
        path = source_path(call["path"])
        if not isinstance(call["content"], str) or len(call["content"].encode()) > 160000:
            raise ValueError("invalid source size")
        script = "from pathlib import Path;import sys;p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(sys.stdin.buffer.read())"
        dev.exec(["python3", "-IS", "-c", script, path], call["content"])
        return "saved " + path
    elif tool == "delete":
        return dev.exec(["rm", "--", source_path(call["path"])])
    elif tool == "shell":
        return dev.exec(["sh", "-c", str(call["command"])], timeout=35)
    raise ValueError("unknown workspace tool")


def model_call(assistant, native):
    if native:
        params = native["function"]["arguments"]
        return {**(json.loads(params) if isinstance(params, str) else params), "tool": native["function"]["name"]}
    return parse_call(assistant["content"])


def brief(report):
    # No terrain, map identity, raw coordinates or validation observations in persistent developer feedback.
    return {k: report[k] for k in ("outcome", "enemy_core_damage", "progress", "gains", "wave", "duration", "requests", "action_errors")
            if k in report}


def parse_call(text):
    text = text.strip()
    first, _, body = text.partition("\n")
    if first.startswith("WRITE "):
        return {"tool": "write", "path": first[6:].strip(), "content": unfence(body) + "\n"}
    if first == "SHELL":
        return {"tool": "shell", "command": unfence(body)}
    if text.startswith("```"):
        text = unfence(text)
    # Some Vertex DeepSeek deployments emit their text tool protocol verbatim.
    dsml = re.search(r'<｜DSML｜\s*invoke name="(\w+)">(.*?)</｜DSML｜\s*invoke>', text, re.S)
    if dsml:
        call = {"tool": dsml[1]}
        for key, string, value in re.findall(
            r'<｜DSML｜\s*parameter name="(\w+)" string="(true|false)">(.*?)</｜DSML｜\s*parameter>', dsml[2], re.S
        ):
            call[key] = value if string == "true" else json.loads(value)
        return call
    decoder = json.JSONDecoder()
    for opening in re.finditer(r'\{\s*"tool"\s*:', text):
        try:
            value, _ = decoder.raw_decode(text[opening.start():])
            return value
        except ValueError:
            continue
    raise ValueError("expected a development tool call")


def unfence(text):
    if text.startswith("```") and text.rstrip().endswith("```"):
        return text.partition("\n")[2].rstrip()[:-3].rstrip("\n")
    return text


def practice(dev, model, alias, duration, practices, store):
    files = dev.snapshot()
    check_general(files)
    version = store.version(files)
    try:
        report = play(files, alias, duration, "practice", model)
        match_id, result = report["id"], brief(report)
    except CandidateMatchError as error:
        match_id, result = error.match_id, {"error": str(error)[:3500]}
    practices.append(match_id)
    directory = DATA / "matches" / match_id
    feedback = {"report": result, "version": version}
    for source, destination in (("trace.jsonl", "last-actions.jsonl"),
                                ("observations.jsonl", "last-observations.jsonl"), ("player.log", "last-player.log")):
        path = directory / source
        tail = b""
        if path.is_file():
            with path.open("rb") as file:
                if path.stat().st_size > 48000:
                    file.seek(-48000, 2)
                    file.readline()
                tail = file.read(48000)
        target = "/tmp/" + destination
        dev.exec(["sh", "-c", 'cat > "$1"', "sh", target], tail.decode(errors="replace"))
        feedback[source] = target
    return feedback


def candidate_source(dev, parent):
    files = dev.snapshot()
    if files == parent:
        raise CandidateError("source unchanged")
    check_general(files)
    with Worker(files) as clean:
        clean.build()
    return files


def previous_feedback(detail, allowed, store):
    """Only training games contribute per-game diagnostics to the next developer."""
    info = {k: detail[k] for k in ("hypothesis", "change", "expected", "reason", "submission") if k in detail}
    def report(match_id, purpose):
        path = DATA / "matches" / match_id / "result.json"
        try:
            game = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        if game.get("purpose") == purpose and game.get("arena") in TRAINING:
            return game
        return {}
    evaluation = detail.get("training")
    if evaluation:
        info["training"] = {name: evaluation[name] for name in ("incumbent", "candidate")}
        games = []
        old_ids, new_ids = evaluation.get("matches", ([], []))
        for old_id, new_id in zip(old_ids, new_ids):
            old, new = report(old_id, "comparison"), report(new_id, "comparison")
            if old and new:
                games.append({"arena": new["arena"], "incumbent": brief(old), "candidate": brief(new)})
        info["training"]["pairs"] = games
    trials = []
    for match_id in detail.get("practices", [])[-3:]:
        game = report(match_id, "practice")
        if game:
            trials.append({"arena": game["arena"], **brief(game)})
            if game.get("version") and store.has_version(game["version"]):
                allowed.add(game["version"])
                trials[-1]["version"] = game["version"]
    if trials:
        info["recent_practice"] = trials
    return info


def develop(store, model, number, profile, parent, context, max_steps):
    parent_files = store.files(parent)
    history = []
    allowed_versions = {parent}
    for row in store.history(profile, 7):
        if row["id"] == number:
            continue
        if row["candidate"]:
            allowed_versions.add(row["candidate"])
        history.append({k: row[k] for k in ("candidate", "status")} |
                       previous_feedback(row["detail"], allowed_versions, store))
    messages = [
        {"role": "system", "content": SYSTEM + "\n" + PROTOCOL},
        {"role": "user", "content": json.dumps({"champion": parent, "entrypoint": parent_files["player.py"][:18000],
              "files": list(parent_files), "recent_experiments": history, "practice_reference": context,
              "steps_available": max_steps}, ensure_ascii=False)},
    ]
    practices = []
    directory = DATA / "rounds" / str(number)
    directory.mkdir(parents=True, exist_ok=True)
    with Worker(parent_files) as dev, (directory / "developer.jsonl").open("a") as trace:
        for i in range(max_steps):
            response = model.completion(messages, tools=DEV_TOOLS)
            native = (response.get("tool_calls") or [None])[0]
            assistant = {"role": "assistant", "content": response.get("content") or ""}
            if native:
                assistant["tool_calls"] = [native]
            trace.write(json.dumps({"step": i+1, "reply": assistant}, ensure_ascii=False)+"\n")
            trace.flush()
            # The candidate's text is data, and only a single scoped tool call is dispatched.
            messages.append(assistant)
            try:
                call = model_call(assistant, native)
                tool = call["tool"]
                print(f"  developer {i+1}/{max_steps}: {tool}", flush=True)
                if tool in WORKSPACE_TOOLS:
                    result = workspace_call(dev, call)
                elif tool == "read_version":
                    if call["version"] not in allowed_versions:
                        raise ValueError("choose a recent candidate or incumbent")
                    result = store.files(call["version"])[source_path(call["path"])][:16000]
                elif tool == "practice":
                    if call["arena"] not in TRAINING:
                        raise ValueError("practice arenas: A, B")
                    duration = max(10, min(600, int(call.get("seconds", 35))))
                    result = practice(dev, model, call["arena"], duration, practices, store)
                    allowed_versions.add(result["version"])
                elif tool == "submit":
                    summary = {k: str(call[k])[:1400] for k in ("hypothesis", "change", "expected")}
                    check_general(summary)
                    files = candidate_source(dev, parent_files)
                    trace.write(json.dumps({"step": i+1, "result": "submitted for evaluation"})+"\n")
                    return files, {**summary, "practices": practices}
                else:
                    raise ValueError("unknown tool")
            except (CandidateError, ValueError, KeyError, TypeError) as error:
                result = {"error": str(error)[:3500]}
                print(f"  development feedback: {str(error)[:240]}", flush=True)
            trace.write(json.dumps({"step": i+1, "result": result}, ensure_ascii=False)+"\n")
            trace.flush()
            feedback = {"role": "user", "content": json.dumps(
                {"result": result, "steps_left": max_steps-i-1}, ensure_ascii=False)[:22000]}
            if native:
                feedback.update(role="tool", tool_call_id=native["id"])
            messages.append(feedback)
        try:
            files = candidate_source(dev, parent_files)
        except (ValueError, CandidateError) as error:
            raise CandidateError(f"development budget finished: {error}") from error
        return files, {"submission": "step limit reached; evaluating the last buildable working tree",
                       "practices": practices}


def check_general(files):
    # Map-name screening catches explicit map-specific branches. Blind testing also matters.
    names = [asset.lower() for asset, _ in MAPS.values()]
    for path, content in files.items():
        normalized = re.sub("[^a-z]", "", (path + "\n" + content).lower())
        if any(name in normalized for name in names):
            raise CandidateError("source contains an arena-specific name: " + path)


def totals(results):
    return {"games": len(results), "wins": sum(r["outcome"] == "win" for r in results),
            "losses": sum(r["outcome"] == "loss" for r in results),
            "mean_progress": round(sum(r["progress"] for r in results)/len(results), 3)}


def comparison(incumbent, candidate):
    if not incumbent or len(incumbent) != len(candidate):
        raise LabError("unpaired evaluation")
    for old, new in zip(incumbent, candidate):
        if old["purpose"] not in ("comparison", "validation"):
            raise LabError("only independent evaluation games can be compared")
        if any(old[k] != new[k] for k in ("arena", "purpose", "seconds", "speed", "strict")):
            raise LabError("mismatched evaluation conditions")
        if {old["outcome"], new["outcome"]} - {"win", "loss", "timeout"}:
            raise LabError("invalid game in evaluation")
    scores = [totals(side) for side in (incumbent, candidate)]
    for arena in {r["arena"] for r in incumbent}:
        before = totals([r for r in incumbent if r["arena"] == arena])
        after = totals([r for r in candidate if r["arena"] == arena])
        if after["wins"] < before["wins"] or (after["wins"] == before["wins"] and after["losses"] > before["losses"]):
            return -1, scores
    def rank(s):
        return s["wins"], -s["losses"], s["mean_progress"]
    old, new = map(rank, scores)
    return (new > old) - (new < old), scores


def compare(store, model, number, versions, arenas, seconds, repeats, purpose):
    reports = [[], []]
    for repeat in range(repeats):
        for index, alias in enumerate(arenas):
            order = (0, 1) if (number+repeat+index) % 2 == 0 else (1, 0)
            for side in order:
                report = play(store.files(versions[side]), alias, seconds, purpose, model)
                reports[side].append(report)
                print(f"  {purpose} {alias} {versions[side][:10]}: {report['outcome']} "
                      f"progress={report['progress']} match={report['id']}", flush=True)
    verdict, summaries = comparison(*reports)
    return verdict, {"incumbent": summaries[0], "candidate": summaries[1],
                     "matches": [[r["id"] for r in side] for side in reports]}


def round_once(store, model, profile, max_steps):
    number, parent = store.begin(profile)
    detail = {}
    before = (model.calls, model.input_tokens, model.output_tokens)
    def finish(status):
        detail["model"] = model.model
        detail["llm"] = dict(zip(("calls", "input_tokens", "output_tokens"),
                                  (a-b for a,b in zip((model.calls,model.input_tokens,model.output_tokens), before))))
        store.finish(number, status, detail)
        print(f"round {number}: {status} | {detail.get('reason', '')}", flush=True)
        return status
    print(f"round {number} ({profile}), parent {parent}", flush=True)
    try:
        past = store.history(profile, 3)
        if not any(r["id"] != number and r["detail"].get("training") for r in past):
            # A fresh starting observation. The agent chooses subsequent practice and its own subgoals.
            report = play(store.files(parent), "A", 18, "initial-practice", model)
            detail["reference"] = report["id"]
            context = brief(report)
        else:
            context = "Use the previous results or request a fresh practice match."
        files, draft = develop(store, model, number, profile, parent, context, max_steps)
        detail.update(draft)
        candidate = store.version(files)
        store.stage(number, candidate, detail)
        arenas, seconds, repeats = PROFILES[profile]
        improvement, detail["training"] = compare(store, model, number, (parent, candidate),
                                                   arenas, seconds, repeats, "comparison")
        if improvement <= 0:
            detail["reason"] = "Candidate did not improve the matched comparison"
            return finish("rejected")
        if profile == "standard":
            validation, detail["validation"] = compare(store, model, number, (parent, candidate),
                                                        ("V",), seconds, repeats, "validation")
            if validation < 0:
                detail["reason"] = "Candidate regressed in independent validation"
                return finish("rejected")
        detail["reason"] = "Improved within this evaluation profile"
        return finish("promoted")
    except CandidateError as exc:
        detail["reason"] = str(exc)[:3500]
        return finish("rejected")
    except BaseException as exc:
        detail["reason"] = str(exc)[:3500] or type(exc).__name__
        finish("interrupted")
        raise
