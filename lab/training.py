import concurrent.futures
import functools
import inspect
import json
import re
import subprocess
import threading
import time
from pathlib import Path

from .arena import CandidateMatchError, play, prune_matches, summarize
from .common import ACTIONS, DATA, MAPS, TRAINING, CandidateError, LabError
from .sandbox import Worker, source_id, source_path

# Frozen evaluation policies. Quick has a separate champion and is never mixed with standard.
PROFILES = {"quick": (("B",), 32, 1), "standard": (TRAINING, 480, 2)}
PROTOCOL = """Import game from sdk. game(op, **args) returns a JSON value or raises ValueError.
Coordinates: integer tile (x,y), +x=east, +y=north. Rotations 0,1,2,3 = east(+1,0), north(0,+1), west(-1,0), south(0,-1).
Multi-tile blocks: anchor (x,y) occupies [x+sizeOffset .. x+sizeOffset+size-1] where sizeOffset=-((size-1)//2)
(size 2 -> x..x+1, y..y+1; size 3 -> x-1..x+1, y-1..y+1; size 4 -> x-1..x+2, y-1..y+2). sizeOffset is returned by block()/building().
self: team, dead, own unit {id,type,team,x,y,hp,maxHp,shooting,commandable,vx,vy,plans,buildPlans?,carry,item,canMineTier,capacity}, core {x,y,size,sizeOffset,items}, width,height,wave,waveSeconds,fog.
units: optional team,id,offset,limit(<=256, default 64); rows {id,type,team,x,y,hp,maxHp,shooting,commandable,vx,vy}. buildings: optional team,block,offset,limit(<=256, default 64). Both return {rows,total}; paginate with offset if total>len(rows). team matches the exact Mindustry team name (e.g. self()["team"], NOT "enemy"/"own"); omit team to list all visible teams and filter by row["team"] != self()["team"].
area(x,y,radius<=12): {tiles:[{x,y,floor,overlay,ore?,block,rot?,anchorX?,anchorY?,solid,team?}]}.
building(x,y): building or null ({x,y,block,size,sizeOffset,team,rot,hp,maxHp}). Own buildings also expose items, liquids, power(0..1), powerBalance/powerProduced/powerNeeded(per sec), battery/batteryCapacity, config(content name or int, e.g. factory plan index; power-node links are not exposed here), progress, producing, payload, front, carried(belt items), linkX/linkY(item bridge only). Under construction, block is "build1".."build9" until completed; config applies after completion.
catalog(): list ordinary blocks, items, units and readable sensor names.
block(name): size, sizeOffset, category, cost, rotate, hasPower/hasItems/hasLiquids, consumePower/powerProduction(per sec), consumeItems/consumeLiquids, craftTime, outputItems/outputLiquid, drillTier, laserRange, bridgeRange, range, ammoItems, plans(UnitFactory), upgrades(Reconstructor).
sense(fields=[...],x,y) or sense(fields=[...],id=unit_id): ordinary game logic sensor readings for your own entities.
packets(after=sequence,limit=8): received vanilla RPC bodies (type,seq,base64), including entity/block/state snapshots.
Under fog only server-filtered entity snapshots are available. Advance using the last seq.
world(offset=0,length=12000): chunks of the original zlib WorldStream from your own login on fog-free maps.
Returns {size,offset,next,base64}. Raw map data is for this match only.
canBuild(x,y,block,rot=0): {valid:bool}.
move/mine(x,y); build(x,y,block,rot=0); break(x,y); stop(); aim(x,y,shoot=True).
build/break queue up to 128 plans; your unit flies to and builds plans in order. If resources for the head plan are missing, the queue stalls until supplied or cleared with stop().
config(x,y,value=...): unit name (UnitFactory -> plan index), item/liquid name, integer, {"x":tx,"y":ty} (power nodes TOGGLE the link, so re-configuring an already-linked or auto-linked target disconnects it; item bridges/mass drivers set link), or null (clear).
rotate(x,y,clockwise=True); withdraw(x,y,item,amount), deposit(x,y) require transfer range.
command(x,y,ids=[...],attack=False,targetUnit=id?,queue=False): works on any map tile including fog; attack=True targets a visible enemy building at (x,y) if present (else moves to (x,y)), targetUnit targets a visible enemy unit id.
decision(summary) records a short player-facing intent when your plan changes.
reason(prompt, max_tokens=650, effort=...) asks the host model for text synchronously. Or issue reason_start
with the same arguments and call reason_poll() later until it returns text instead of pending=true.
One outstanding request, prompt<=18000 chars (216000 total per match), optional effort none/low/high/max, 64..2048 output tokens per
call, sum of requested limits <=8192 per match. Game clock runs throughout. Handle errors and stale results.
Use on-demand observations. Keep player.py running until the judge ends the match. Only SDK messages go to stdout. Debug logs go to stderr.
Python 3.12, POSIX sh and JDK 21 are installed. Write generated binaries under build/, keep source elsewhere.
"""
SYSTEM = """You develop and train an autonomous Mindustry player. Win attack games against previously unseen
Serpulo maps using a normal external client. Discover your own curriculum. Every round begins with the
incumbent's general source. Work in /work in an isolated Docker container. You can add/change/delete tools,
write Python or Java helpers, compile and run tests, and play real practice matches. Your durable deliverable
is your generic source and strategy. No map identity, saved layouts, absolute action coordinates or wave
scripts tied to a particular map. Keep stored experiment notes generic as well. Temporary per-match locations and planning offsets are allowed. You may
read only ordinary player observations. The judge uses the stock server at normal speed.
Evaluation and promotion:
- The judge runs paired eval_seconds matches against the incumbent on each arena in eval_arenas (plus paired confirmation repeats on noisy/marginal standard wins, and blind validation on standard). Promotion requires no per-arena win/loss regression, no unoffset per-arena collapse, and a strictly higher (wins, -losses, mean_progress).
- progress = 100*enemy_core_damage + 25*enemy_base_damage + peak alive units (3..6, log-scaled 1..12) + peak alive heavy (5..8, log-scaled 1..6) + binary milestones (factories 1.0, power_gen 1.0, silicon 1.0, drills 0.5, smelters 0.5, graphite 0.5). Raw ore totals (copper/lead/titanium), extra drills/buildings beyond 1, or fewer action errors alone do not raise progress unless they unlock a missing milestone, unit production, or enemy damage.
- Check incumbent_baseline and recent_experiments first: do not repeat hypotheses that already failed or tied. Minor action_errors on the incumbent do not cap progress when the incumbent already achieves those milestones, and short practices (< eval_seconds) may not reach late milestones yet. Target a concrete gap in missing_milestones (or higher unit/damage output) that can strictly raise mean_progress, keep the incumbent's existing milestones working across all training arenas, and verify the new milestone is non-zero in practice before submitting.
Engineering approach:
- Keep code modular (split helpers like map scanning, routing, power, economy, production, combat into clean modules imported by player.py).
- Build incrementally on the incumbent's existing modules in /work (already provided in sources) using edit for targeted changes instead of rewriting working files from scratch. If an edit or rewrite breaks existing milestones in practice, call restore_champion (for one file or all of /work) to recover cleanly rather than stacking patches on a broken tree.
- Choose one concrete, testable bottleneck per round based on recent reports and practice diagnostics (e.g. working conveyors into core, power grid generation & node links, feeding smelters & unit factories, configuring unit production, commanding squads to destroy enemy defenses & cores, scaling up tech tiers). Inspect stalled buildings directly with building(x, y) during practice to verify power, items, config, and production progress.
- Always test your final edits with practice across all eval_arenas before submitting, inspect stderr_tail / failed_actions / gains, fix bugs, and reserve steps to run sh build.sh and call submit cleanly.
- Keep exploration brief (use game_spec for static vanilla catalog/block specs instead of overwriting player.py with throwaway probes; never leave a probe as player.py when steps run low). Prior candidates' file lists appear in recent_experiments and can be inspected with read_version; reusable generic notes/helpers (no map data) may be kept in /work.
- Practice snapshots /work (not /tmp), builds and runs player.py in a separate container, and copies logs into /tmp/last-player.log (up to 256 KB; print short one-line records to stderr), /tmp/last-actions.jsonl (up to 512 KB), and /tmp/last-observations.jsonl (up to 1 MB; keeps first + periodic mid-match checkpoints for self/units/buildings/monitored building + recent entries per op so self polls do not evict area/building/units; each JSONL line is {t,request,reply} with op at request["op"], and entries >96 KB are truncated to {t,op,request,truncated,prefix}; any truncated log file is reported in truncated_logs). Keep one-off diagnostic files in /tmp.
Use the supplied native function tools one at a time. If this provider exposes text only,
send one tool call per turn. To write source code, put WRITE and its path on the
first line, then the complete literal file on subsequent lines. No JSON escaping or code fences
are needed. For a shell script use SHELL on the first line and the literal commands below.
Other tools accept one JSON object. Examples:
{"tool":"read","path":"player.py","start_line":1,"end_line":120}
{"tool":"edit","path":"player.py","old":"exact unique text","new":"replacement text"}
{"tool":"write","path":"tools/routing.py","content":"complete UTF-8 file"}
{"tool":"delete","path":"obsolete.py"}
{"tool":"shell","command":"ls -l; sh build.sh"} (inside your disposable working container)
{"tool":"game_spec","query":"catalog | units | category:units | ground-factory,dagger,silicon-smelter,power-node"} (instant static vanilla v160.8 block/item/unit specs; no container)
{"tool":"practice","arena":"A or B","seconds":45} (real match; returns report + baseline_delta + stderr_tail + /tmp logs)
{"tool":"read_version","version":"a prior candidate id","path":"player.py"}
{"tool":"restore_champion","path":"tools/production.py"} (or omit path to reset all of /work back to the incumbent champion)
{"tool":"submit","hypothesis":"problem and cause","change":"how this implementation addresses it",
 "expected":"what should improve, measurably"}
Use only relative paths for source. build.sh builds from scratch; player.py is the executable policy.
The submit tool freezes the whole text source. If time runs out, the judge tries the last changed,
buildable source. Informal practice scores cannot promote a version.
"""


def function(name, description, required=None, **fields):
    types = {key: {"type": dtype} for key, dtype in fields.items()}
    req = list(fields) if required is None else list(required)
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": types, "required": req}}}


DEV_TOOLS = [
    function("read", "Read a workspace source file (optionally a 1-based line range)", required=["path"],
             path="string", start_line="integer", end_line="integer"),
    function("edit", "Replace one exact unique substring inside an existing UTF-8 source file",
             path="string", old="string", new="string"),
    function("write", "Create or replace an entire UTF-8 source file", path="string", content="string"),
    function("delete", "Remove a workspace file", path="string"),
    function("shell", "Run a development command in the disposable container", command="string"),
    function("game_spec", "Read static vanilla Mindustry v160.8 catalog, unit specs, or block specs without running a container (query: 'catalog', 'units', 'category:<name>', or comma-separated block/unit names)",
             query="string"),
    function("practice", "Test the current source in a real training match (A or B)", arena="string", seconds="integer"),
    function("read_version", "Read reusable code from a recent candidate", version="string", path="string"),
    function("restore_champion", "Restore one workspace file (or the entire /work workspace if path is omitted) back to the initial incumbent champion source",
             required=[], path="string"),
    function("submit", "Freeze the updated source for the independent judge",
             hypothesis="string", change="string", expected="string"),
]


WORKSPACE_TOOLS = {"read", "edit", "write", "delete", "shell"}

VANILLA_CATALOG_PATH = Path(__file__).with_name("vanilla_catalog.json")


@functools.lru_cache(maxsize=1)
def _vanilla_catalog():
    return json.loads(VANILLA_CATALOG_PATH.read_text(encoding="utf-8"))


def lookup_game_spec(query="catalog"):
    """Return static vanilla Mindustry v160.8 catalog, unit, or block definitions (map-agnostic, zero container cost)."""
    data = _vanilla_catalog()
    q = str(query or "catalog").strip()
    low = q.lower()
    blocks = data["blocks"]
    units = data.get("units") or {}
    categories = sorted({b["category"] for b in blocks.values()})
    if low in ("", "catalog", "all"):
        return {"note": data["note"], **data["catalog"], "categories": categories}
    if low == "units":
        return {"note": data["note"], "units": units}
    if low.startswith("category:"):
        cat = q.split(":", 1)[1].strip().lower()
        matched = {k: v for k, v in blocks.items() if v["category"].lower() == cat}
        if not matched:
            raise ValueError(f"unknown category {cat!r}; choose from {', '.join(categories)}")
        return {"note": data["note"], "category": cat, "blocks": matched}
    names = [n.strip() for n in re.split(r"[\s,]+", q) if n.strip()]
    if len(names) > 24:
        raise ValueError("request at most 24 block/unit names per game_spec call (or use units / category:<name>)")
    found_blocks = {}
    found_units = {}
    unknown = []
    for name in names:
        spec = blocks.get(name)
        if spec is not None:
            found_blocks[name] = spec
        elif name in units:
            found_units[name] = units[name]
        else:
            unknown.append(name)
    if not found_blocks and not found_units:
        raise ValueError(
            f"unknown block/unit(s): {', '.join(unknown)}; call game_spec(query='catalog') to list valid names"
        )
    out = {"note": data["note"]}
    if found_blocks:
        out["blocks"] = found_blocks
    if found_units:
        out["units"] = found_units
    if unknown:
        out["unknown"] = unknown
    return out

COMPACT_MARKERS = (
    "[older write (",
    "[older edit ",
    "[older shell command compacted]",
    "[older tool output compacted;",
)


EDIT_SCRIPT = """
import json, sys
from pathlib import Path
req = json.load(sys.stdin)
p = Path(req['path'])
text = p.read_text(encoding='utf-8')
old, new = req['old'], req['new']
if not old:
    raise SystemExit('old text must be non-empty')
if old == new:
    raise SystemExit('old and new are identical; no change made')
count = text.count(old)
if count == 0:
    raise SystemExit('old text not found in ' + req['path'])
if count > 1:
    raise SystemExit(f'old text matches {count} places in {req["path"]}; include more context')
updated = text.replace(old, new, 1)
if len(updated.encode('utf-8')) > 160000:
    raise SystemExit('updated file exceeds 160 kB limit')
p.write_text(updated, encoding='utf-8')
print(f'edited {req["path"]} ({len(updated.splitlines())} lines)')
"""


READ_SCRIPT = """
import sys
from pathlib import Path
p = Path(sys.argv[1])
lines = p.read_text(encoding='utf-8').splitlines(keepends=True)
total = len(lines)
start = max(1, int(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[2] else 1
end = min(total, int(sys.argv[3])) if len(sys.argv) > 3 and sys.argv[3] else total
chunk = ''.join(f'{i}: {lines[i-1]}' for i in range(start, end + 1))
if len(chunk) > 20000:
    chunk = chunk[:20000] + f'\\n[truncated; file has {total} lines, use start_line/end_line]'
sys.stdout.write(chunk)
"""


WRITE_SCRIPT = """
import sys
from pathlib import Path
p = Path(sys.argv[1])
data = sys.stdin.buffer.read()
if p.is_file() and p.read_bytes() == data:
    print('unchanged ' + sys.argv[1] + ' (file already has identical content; edit a different part or proceed to next step)')
else:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    print('saved ' + sys.argv[1])
"""


RESTORE_ALL_SCRIPT = """
import json, shutil, sys
from pathlib import Path
files = json.load(sys.stdin)
root = Path('/work')
for entry in list(root.iterdir()):
    if entry.name == '.git':
        continue
    if entry.is_dir() and not entry.is_symlink():
        shutil.rmtree(entry)
    else:
        entry.unlink()
for name, text in files.items():
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')
print(f'restored workspace ({len(files)} files) to incumbent champion')
"""


def restore_champion_files(dev, parent_files, path=None):
    if path:
        target = source_path(path)
        if target not in parent_files:
            raise ValueError(
                f"{target} is not in the incumbent champion (available: {', '.join(sorted(parent_files))})"
            )
        out = dev.exec(["python3", "-IS", "-c", WRITE_SCRIPT, target], parent_files[target]).strip()
        if out.startswith("saved "):
            return "restored " + out[len("saved "):] + " to incumbent champion"
        return out
    return dev.exec(
        ["python3", "-IS", "-c", RESTORE_ALL_SCRIPT],
        json.dumps(parent_files, ensure_ascii=False),
    ).strip()


def workspace_call(dev, call):
    tool = call["tool"]
    if tool == "read":
        if not isinstance(call.get("path"), str) or not call["path"]:
            raise ValueError("read requires 'path' string argument")
        path = source_path(call["path"])
        start = str(int(call["start_line"])) if call.get("start_line") is not None else ""
        end = str(int(call["end_line"])) if call.get("end_line") is not None else ""
        if start or end:
            return dev.exec(["python3", "-IS", "-c", READ_SCRIPT, path, start, end], limit=24_000)
        return dev.exec(["cat", "--", path], limit=24_000)
    elif tool == "edit":
        if not all(isinstance(call.get(k), str) for k in ("path", "old", "new")) or not call["path"]:
            raise ValueError("edit requires 'path', 'old', and 'new' string arguments")
        path = source_path(call["path"])
        old, new = call["old"], call["new"]
        if any(m in old or m in new for m in COMPACT_MARKERS):
            raise ValueError("refused to edit with compaction placeholder text; call read(path=...) to inspect the actual file first")
        return dev.exec(["python3", "-IS", "-c", EDIT_SCRIPT],
                        json.dumps({"path": path, "old": old, "new": new}, ensure_ascii=False))
    elif tool == "write":
        if not isinstance(call.get("path"), str) or not call["path"] or not isinstance(call.get("content"), str):
            raise ValueError("write requires 'path' and 'content' string arguments")
        path = source_path(call["path"])
        if len(call["content"].encode()) > 160000:
            raise ValueError("invalid source size")
        if any(m in call["content"] for m in COMPACT_MARKERS):
            raise ValueError("refused to write compaction placeholder text; call read(path=...) to inspect the actual file first, then write real code")
        return dev.exec(["python3", "-IS", "-c", WRITE_SCRIPT, path], call["content"]).strip()
    elif tool == "delete":
        if not isinstance(call.get("path"), str) or not call["path"]:
            raise ValueError("delete requires 'path' string argument")
        return dev.exec(["rm", "--", source_path(call["path"])])
    elif tool == "shell":
        if call.get("command") is None:
            raise ValueError("shell requires 'command' string argument")
        return dev.exec(["sh", "-c", str(call["command"])], timeout=35)
    raise ValueError("unknown workspace tool")


def model_call(assistant, native):
    if native:
        params = native["function"]["arguments"]
        try:
            parsed = json.loads(params) if isinstance(params, str) else params
        except ValueError as exc:
            raise ValueError(f"invalid tool JSON (if output was truncated, use edit or smaller modules): {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must decode to an object")
        return {**parsed, "tool": native["function"]["name"]}
    return parse_call(assistant["content"])


def brief(report):
    # No terrain, map identity, raw coordinates or validation observations in persistent developer feedback.
    return {k: report[k] for k in ("outcome", "enemy_core_damage", "enemy_base_damage", "progress",
                                   "gains", "wave", "duration", "requests", "accepted_actions", "action_errors")
            if k in report}


def _performed_action(report):
    if "accepted_actions" in report and report["accepted_actions"] is not None:
        return int(report["accepted_actions"]) > 0
    requests = report.get("requests")
    if not isinstance(requests, dict):
        return True
    action_calls = sum(int(requests.get(op, 0) or 0) for op in ACTIONS)
    if action_calls <= 0:
        return False
    errs = report.get("action_errors") or []
    err_total = sum(int(item[1]) for item in errs if isinstance(item, (list, tuple)) and len(item) >= 2)
    return action_calls > err_total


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


def practice(dev, model, alias, duration, practices, store, *, files=None):
    files = dev.snapshot() if files is None else files
    check_general(files)
    version = store.version(files)
    try:
        report = _play_with_infra_retry(files, alias, duration, "practice", model, version)
        match_id, result = report["id"], brief(report)
    except CandidateMatchError as error:
        match_id, result = error.match_id, {"error": str(error)[:3500]}
    practices.append(match_id)
    directory = DATA / "matches" / match_id
    feedback = {"report": result, "version": version}
    tails = {}
    truncated_logs = {}
    for source, destination, max_bytes in (
        ("trace.jsonl", "last-actions.jsonl", 512000),
        ("observations.jsonl", "last-observations.jsonl", 1048576),
        ("player.log", "last-player.log", 256000),
    ):
        path = directory / source
        tail = b""
        if path.is_file():
            with path.open("rb") as file:
                size = path.stat().st_size
                if size > max_bytes:
                    file.seek(-max_bytes, 2)
                    raw = file.read(max_bytes)
                    nl = raw.find(b"\n")
                    tail = raw[nl + 1:] if 0 <= nl < len(raw) - 1 else raw
                    truncated_logs[source] = f"kept last {len(tail)} of {size} bytes"
                else:
                    tail = file.read(max_bytes)
        text = tail.decode(errors="replace")
        tails[source] = text
        target = "/tmp/" + destination
        dev.exec(["sh", "-c", 'cat > "$1"', "sh", target], text)
        feedback[source] = target
    if truncated_logs:
        feedback["truncated_logs"] = truncated_logs
    plog = tails.get("player.log", "")
    if plog.strip():
        feedback["stderr_tail"] = plog[-2400:]
        if len(plog) > 2400:
            feedback["stderr_truncated"] = (
                f"showing last 2400 of {len(plog)} chars; read /tmp/last-player.log via shell instead of shrinking probes"
            )
    failed = []
    for line in tails.get("trace.jsonl", "").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        reply = entry.get("reply")
        if isinstance(reply, dict) and "error" in reply:
            failed.append({"t": entry.get("t"), "request": entry.get("request"), "error": reply["error"]})
    if failed:
        feedback["failed_actions"] = failed[-6:]
    return feedback


def _has_meaningful_change(files, parent):
    if files == parent:
        return False
    non_probe_files = {k: v for k, v in files.items() if not k.startswith("probe/")}
    non_probe_parent = {k: v for k, v in parent.items() if not k.startswith("probe/")}
    if non_probe_files != non_probe_parent:
        return True
    return bool(re.search(r"\bprobe\b", "\n".join(non_probe_files.values())))


def candidate_source(dev, parent):
    files = dev.snapshot()
    if files == parent:
        raise CandidateError("source unchanged")
    if not _has_meaningful_change(files, parent):
        raise CandidateError("source unchanged (only unreferenced probe/ files differ)")
    check_general(files)
    with Worker(files) as clean:
        clean.build()
    return files


def _history_brief(report, *, include_errors=True):
    """Compact summary for recent_experiments history; preserves non-zero signals without repetition."""
    out = {}
    for k in ("outcome", "progress", "wave", "duration"):
        if k in report:
            out[k] = report[k]
    for k in ("enemy_core_damage", "enemy_base_damage"):
        if report.get(k):
            out[k] = report[k]
    gains = report.get("gains")
    if isinstance(gains, dict):
        nonzero = {k: v for k, v in gains.items() if v}
        if nonzero:
            out["gains"] = nonzero
    if include_errors and report.get("action_errors"):
        out["action_errors"] = report["action_errors"][:2]
    return out


SCORED_MILESTONES = (
    "drills", "smelters", "power_gen", "factories", "silicon", "graphite",
    "units", "heavy", "enemy_base_damage", "enemy_core_damage",
)
# Fractional enemy damage below these thresholds (< +0.25 progress) is stray scratch noise,
# not a completed combat milestone; keep it in missing_milestones until meaningfully achieved.
DAMAGE_MILESTONE_MIN = {
    "enemy_base_damage": 0.01,
    "enemy_core_damage": 0.0025,
}


def _match_report(match_id, purpose):
    path = DATA / "matches" / match_id / "result.json"
    try:
        game = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if game.get("purpose") == purpose and game.get("arena") in TRAINING:
        return game
    return {}


def _milestone_value(report, name):
    if name in ("enemy_base_damage", "enemy_core_damage"):
        return report.get(name, 0) or 0
    gains = report.get("gains")
    return (gains.get(name, 0) or 0) if isinstance(gains, dict) else 0


def _milestone_hit(report, name):
    val = float(_milestone_value(report, name) or 0)
    threshold = DAMAGE_MILESTONE_MIN.get(name, 0.0)
    return val >= threshold if threshold > 0 else val > 0


def _milestone_unlocked(report, name, arena_base):
    if name in DAMAGE_MILESTONE_MIN and float((arena_base or {}).get(f"max_{name}", 0.0) or 0.0) > 0:
        return _milestone_hit(report, name)
    return _milestone_value(report, name) > 0


def _incumbent_comparison(rows, parent, exclude_round, max_rounds=4):
    """Aggregate up to max_rounds recent completed training comparisons for the current incumbent."""
    round_ids = []
    seen_mids = set()
    by_arena = {}
    all_games = []
    first_summary = None
    for row in rows:
        if row["id"] == exclude_round:
            continue
        evaluation = row["detail"].get("training")
        if not evaluation:
            continue
        matches_pair = evaluation.get("matches") or ([], [])
        if row["parent"] == parent:
            side_summary = evaluation.get("incumbent") or {}
            match_ids = matches_pair[0]
        elif row["candidate"] == parent and row["status"] == "promoted":
            side_summary = evaluation.get("candidate") or {}
            match_ids = matches_pair[1]
        else:
            continue
        added = False
        for mid in match_ids:
            if mid in seen_mids:
                continue
            game = _match_report(mid, "comparison")
            if game:
                seen_mids.add(mid)
                by_arena.setdefault(game["arena"], []).append((mid, game))
                all_games.append(game)
                added = True
        if added:
            round_ids.append(row["id"])
            if first_summary is None:
                first_summary = side_summary
            if len(round_ids) >= max_rounds:
                break
    if not by_arena:
        return None
    if len(round_ids) == 1 and first_summary:
        agg_summary = dict(first_summary)
    else:
        agg_summary = {
            "games": len(all_games),
            "wins": sum(g.get("outcome") == "win" for g in all_games),
            "losses": sum(g.get("outcome") == "loss" for g in all_games),
            "mean_progress": round(sum(float(g.get("progress", 0.0)) for g in all_games) / len(all_games), 3),
        }
    agg_summary["rounds_sampled"] = len(round_ids)
    return round_ids[0], agg_summary, by_arena


def _load_match_samples(match_id):
    path = DATA / "matches" / match_id / "samples.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data
    return None


def _incumbent_at_duration(samples_list, duration):
    """Compute time-matched aggregate incumbent progress and milestones up to duration seconds."""
    if not samples_list:
        return None
    reps = []
    cutoff = float(duration) + 2.0
    for samples in samples_list:
        sub = [s for s in samples if float(s.get("t", 0.0)) <= cutoff] or samples[:1]
        reps.append(summarize(sub, "timeout"))
    if not reps:
        return None
    achieved = [m for m in SCORED_MILESTONES if sum(_milestone_hit(r, m) for r in reps) * 2 > len(reps)]
    progs = [float(r.get("progress", 0.0)) for r in reps]
    return {
        "games": len(reps),
        "mean_progress": round(sum(progs) / len(progs), 3),
        "min_progress": round(min(progs), 3),
        "max_progress": round(max(progs), 3),
        "achieved_milestones": achieved,
    }


def _incumbent_baseline(rows, parent, exclude_round):
    """Build a compact, map-agnostic baseline of the current champion from recent training comparisons."""
    comp = _incumbent_comparison(rows, parent, exclude_round)
    if comp is None:
        return None
    round_id, side_summary, by_arena = comp
    arenas = {}
    for arena in sorted(by_arena):
        games = [g for _, g in by_arena[arena]]
        achieved = [m for m in SCORED_MILESTONES if any(_milestone_hit(g, m) for g in games)]
        missing = [m for m in SCORED_MILESTONES if m not in achieved]
        max_gains = {}
        for g in games:
            for k, v in (g.get("gains") or {}).items():
                if v and v > max_gains.get(k, 0):
                    max_gains[k] = v
        progs = [float(g.get("progress", 0) or 0) for g in games]
        arena_info = {
            "games": len(games),
            "wins": sum(g.get("outcome") == "win" for g in games),
            "losses": sum(g.get("outcome") == "loss" for g in games),
            "mean_progress": round(sum(progs) / len(progs), 3),
            "achieved_milestones": achieved,
            "missing_milestones": missing,
            "max_gains": max_gains,
        }
        for dmg_key in ("enemy_base_damage", "enemy_core_damage"):
            max_dmg = max((float(g.get(dmg_key, 0.0) or 0.0) for g in games), default=0.0)
            if max_dmg > 0:
                arena_info[f"max_{dmg_key}"] = round(max_dmg, 4)
        if len(progs) >= 2 and max(progs) > min(progs):
            arena_info["progress_range"] = [round(min(progs), 3), round(max(progs), 3)]
        arenas[arena] = arena_info
    out = {
        "from_round": round_id,
        "mean_progress": side_summary.get("mean_progress"),
        "wins": side_summary.get("wins", 0),
        "losses": side_summary.get("losses", 0),
        "arenas": arenas,
    }
    if side_summary.get("rounds_sampled", 1) > 1:
        out["rounds_sampled"] = side_summary["rounds_sampled"]
    return out


def _experiment_delta(evaluation):
    """Compute paired milestone and progress delta for a completed training comparison."""
    if not evaluation:
        return None
    inc_s = evaluation.get("incumbent") or {}
    cand_s = evaluation.get("candidate") or {}
    old_ids, new_ids = evaluation.get("matches", ([], []))
    inc_by_arena, cand_by_arena = {}, {}
    for old_id, new_id in zip(old_ids, new_ids):
        old, new = _match_report(old_id, "comparison"), _match_report(new_id, "comparison")
        if old and new:
            inc_by_arena.setdefault(old["arena"], []).append(old)
            cand_by_arena.setdefault(new["arena"], []).append(new)
    new_ms, lost_ms, arena_delta = {}, {}, {}
    for arena in sorted(set(inc_by_arena) & set(cand_by_arena)):
        inc_hit = {m for m in SCORED_MILESTONES if any(_milestone_hit(g, m) for g in inc_by_arena[arena])}
        cand_hit = {m for m in SCORED_MILESTONES if any(_milestone_hit(g, m) for g in cand_by_arena[arena])}
        gained = [m for m in SCORED_MILESTONES if m in cand_hit - inc_hit]
        lost = [m for m in SCORED_MILESTONES if m in inc_hit - cand_hit]
        if gained:
            new_ms[arena] = gained
        if lost:
            lost_ms[arena] = lost
        inc_mean = sum(float(g.get("progress", 0.0)) for g in inc_by_arena[arena]) / len(inc_by_arena[arena])
        cand_mean = sum(float(g.get("progress", 0.0)) for g in cand_by_arena[arena]) / len(cand_by_arena[arena])
        arena_delta[arena] = round(cand_mean - inc_mean, 3)
    delta = {"new_milestones": new_ms}
    if inc_s.get("mean_progress") is not None and cand_s.get("mean_progress") is not None:
        delta["vs_incumbent"] = round(cand_s["mean_progress"] - inc_s["mean_progress"], 3)
    if arena_delta:
        delta["arena_delta"] = arena_delta
    if lost_ms:
        delta["lost_milestones"] = lost_ms
    return delta


def previous_feedback(detail, allowed, store, *, include_incumbent=True, include_practice_when_evaluated=True):
    """Only training games contribute per-game diagnostics to the next developer."""
    limits = {"hypothesis": 320, "change": 420, "expected": 240, "reason": 240, "submission": 160}
    info = {k: (detail[k][:limits[k]] if isinstance(detail[k], str) else detail[k])
            for k in limits if k in detail}
    evaluation = detail.get("training")
    if evaluation:
        info["training"] = {name: evaluation[name] for name in ("incumbent", "candidate")}
        delta = _experiment_delta(evaluation)
        if delta is not None:
            info["milestone_delta"] = delta
        games = []
        seen_pairs = set()
        old_ids, new_ids = evaluation.get("matches", ([], []))
        for old_id, new_id in zip(old_ids, new_ids):
            old, new = _match_report(old_id, "comparison"), _match_report(new_id, "comparison")
            if old and new:
                sig = (new["arena"], old.get("outcome"), old.get("progress"), new.get("outcome"), new.get("progress"))
                if sig in seen_pairs:
                    continue
                seen_pairs.add(sig)
                pair = {"arena": new["arena"], "candidate": _history_brief(new, include_errors=True)}
                if include_incumbent:
                    pair["incumbent"] = _history_brief(old, include_errors=False)
                else:
                    pair["incumbent_progress"] = old.get("progress")
                games.append(pair)
        info["training"]["pairs"] = games
    validation = detail.get("validation")
    if validation:
        # Aggregate validation counts only; never expose validation terrain, coordinates or per-match logs.
        info["validation_summary"] = {name: validation[name] for name in ("incumbent", "candidate") if name in validation}
    trials = []
    for match_id in detail.get("practices", [])[-2:]:
        game = _match_report(match_id, "practice")
        if game:
            if game.get("version") and store.has_version(game["version"]):
                allowed.add(game["version"])
            if include_practice_when_evaluated or not evaluation:
                trial = {"arena": game["arena"], **_history_brief(game)}
                if game.get("version") and store.has_version(game["version"]):
                    trial["version"] = game["version"]
                trials.append(trial)
    if trials:
        info["recent_practice"] = trials
    return info


def _compact_tool_call(tc):
    fn = tc.get("function")
    if not isinstance(fn, dict):
        return tc
    raw = fn.get("arguments")
    if not isinstance(raw, str) or len(raw) <= 1200:
        return tc
    name = fn.get("name")
    try:
        args = json.loads(raw)
    except ValueError:
        return tc
    if not isinstance(args, dict):
        return tc
    changed = False
    compacted = dict(args)
    if name == "write" and isinstance(compacted.get("content"), str) and len(compacted["content"]) > 900:
        compacted["content"] = f"[older write ({len(compacted['content'])} chars) compacted; use read if needed]"
        changed = True
    elif name == "edit":
        for key in ("old", "new"):
            val = compacted.get(key)
            if isinstance(val, str) and len(val) > 500:
                compacted[key] = f"[older edit {key} ({len(val)} chars) compacted]"
                changed = True
    elif name == "shell" and isinstance(compacted.get("command"), str) and len(compacted["command"]) > 1200:
        compacted["command"] = compacted["command"][:600] + "\n...[older shell command compacted]"
        changed = True
    if not changed:
        return tc
    return {**tc, "function": {**fn, "arguments": json.dumps(compacted, ensure_ascii=False)}}


def compact_history(messages, keep_recent=14, budget=130000):
    total = sum(len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or "")) for m in messages)
    if total <= budget or len(messages) <= 2 + keep_recent:
        return
    for msg in messages[2:-keep_recent]:
        content = msg.get("content")
        if msg.get("role") in ("tool", "user") and isinstance(content, str) and len(content) > 1200:
            msg["content"] = content[:900] + "\n...[older tool output compacted; re-read file if needed]"
        elif msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            msg["tool_calls"] = [_compact_tool_call(tc) for tc in msg["tool_calls"]]


def initial_workspace_summary(parent_files):
    manifest = {name: {"lines": len(text.splitlines()), "bytes": len(text.encode())}
                for name, text in sorted(parent_files.items())}
    inline = {}
    budget = 120000
    ordered = [n for n in ("build.sh", "player.py") if n in parent_files] + [
        n for n in sorted(parent_files) if n not in ("build.sh", "player.py")
    ]
    for name in ordered:
        text = parent_files[name]
        if len(text) <= budget:
            inline[name] = text
            budget -= len(text)
        elif name == "player.py":
            inline[name] = text[:32000] + "\n# [truncated; use read with start_line/end_line]"
            budget = 0
    return manifest, inline


def _detect_repeat_cycle(history, call_sig):
    """Detect repeated identical calls (period 1) or alternating loops (periods 2-3)."""
    seq = history + [call_sig]
    streak = 0
    for sig in reversed(seq):
        if sig == call_sig:
            streak += 1
        else:
            break
    if streak >= 3:
        return "block", 1, streak
    if streak == 2:
        return "warn", 1, 2
    for period in (2, 3):
        if len(seq) >= 2 * period + 1:
            tail = seq[-(2 * period + 1):]
            if all(s is not None for s in tail) and all(tail[j] == tail[j - period] for j in range(period, len(tail))):
                return "block", period, 3
        if len(seq) >= 2 * period:
            tail = seq[-(2 * period):]
            if all(s is not None for s in tail) and tail[:period] == tail[period:]:
                return "warn", period, 2
    return None


def _normalize_template(text):
    norm = re.sub(r"\d+", "<N>", str(text).strip())
    return re.sub(r"[ \t]+", " ", norm)


def _shell_template(call):
    """Normalize standalone numeric literals in shell commands to catch consecutive parametric loops."""
    if call.get("tool") != "shell":
        return None
    cmd = str(call.get("command", "")).strip()
    if not cmd:
        return None
    return re.sub(r"\b\d+\b", "<N>", cmd)


def _call_template(call, call_sig):
    """Build a normalized signature for detecting periodic parametric tool-call loops (e.g. shell -> practice)."""
    tool = call.get("tool")
    if tool == "shell":
        cmd = str(call.get("command", "")).strip()
        return f"shell:{_normalize_template(cmd)}" if cmd else call_sig
    if tool == "practice":
        return f"practice:{call.get('arena')}"
    if tool == "edit":
        path = str(call.get("path", ""))
        old = _normalize_template(call.get("old", ""))
        new = _normalize_template(call.get("new", ""))
        return f"edit:{path}:{old}=>{new}"
    return call_sig


def _detect_template_cycle(history, call_tmpl):
    """Detect repeated periodic parametric cycles (periods 2-3, e.g. shell(N) -> practice -> shell(N-1) -> practice)."""
    if call_tmpl is None:
        return None
    seq = history + [call_tmpl]
    for period in (2, 3):
        if len(seq) >= 3 * period + 1:
            tail = seq[-(3 * period + 1):]
            if (
                all(s is not None for s in tail)
                and len(set(tail[:period])) > 1
                and all(tail[j] == tail[j - period] for j in range(period, len(tail)))
            ):
                return "block", period, 4
        if len(seq) >= 2 * period + 1:
            tail = seq[-(2 * period + 1):]
            if (
                all(s is not None for s in tail)
                and len(set(tail[:period])) > 1
                and all(tail[j] == tail[j - period] for j in range(period, len(tail)))
            ):
                return "warn", period, 3
    return None


def _trailing_streak(items, target):
    if target is None:
        return 0
    streak = 0
    for item in reversed(items):
        if item == target:
            streak += 1
        else:
            break
    return streak


def _is_practice_regression(p):
    """True when a single practice run regressed incumbent milestones without net progress gain."""
    at_t = p.get("incumbent_at_t")
    prog = float(p.get("progress") or 0.0)
    if at_t is not None:
        if prog >= float(at_t) + 0.5:
            return False
        if p["seconds"] >= 90 and p.get("missed_expected"):
            if (
                set(p["missed_expected"]) <= {"enemy_base_damage", "enemy_core_damage"}
                and prog >= float(at_t) - 0.15
            ):
                return False
            if not p["unlocked"]:
                return True
            if p["seconds"] >= 120 and prog < float(at_t) - 1.0:
                return True
        return False
    return not p["unlocked"] and p["seconds"] >= 120 and len(p["not_yet_hit"]) >= 2


def _unrecovered_regressions(cur_pracs):
    """Return latest per-arena practice records that are still in a regressed state."""
    latest_by_arena = {}
    for p in cur_pracs:
        latest_by_arena[p["arena"]] = p
    return [p for p in latest_by_arena.values() if _is_practice_regression(p)]


def _hard_submit_regression(cur_pracs):
    """Return worst practice when cur_id has an unmistakable unrecovered regression that should not be overridden."""
    unrecovered = _unrecovered_regressions(cur_pracs)
    if not unrecovered:
        return None
    by_arena = {}
    for p in cur_pracs:
        by_arena.setdefault(p["arena"], []).append(p)
    for p in unrecovered:
        runs = by_arena.get(p["arena"], [])
        if len(runs) >= 2 and all(_is_practice_regression(r) for r in runs):
            return p
    arena_deltas = []
    for runs in by_arena.values():
        latest = runs[-1]
        if latest.get("incumbent_at_t") is not None:
            arena_deltas.append(float(latest.get("progress") or 0.0) - float(latest["incumbent_at_t"]))
    mean_delta = (sum(arena_deltas) / len(arena_deltas)) if arena_deltas else None
    severe_collapses = [
        p for p in unrecovered
        if p.get("incumbent_at_t") is not None
        and p["seconds"] >= 180
        and float(p.get("progress") or 0.0) < float(p["incumbent_at_t"]) - 1.5
    ]
    if severe_collapses and mean_delta is not None and mean_delta < -0.25:
        return min(severe_collapses, key=lambda p: float(p.get("progress") or 0.0) - float(p["incumbent_at_t"]))
    return None


def _is_early_inconclusive_practice(p):
    """True when practice ended before incumbent's main milestones came online and never proved them."""
    if p.get("unlocked"):
        return False
    prog = float(p.get("progress") or 0.0)
    inc_mean = p.get("incumbent_mean")
    if inc_mean is None:
        return False
    inc_mean = float(inc_mean)
    at_t = p.get("incumbent_at_t")
    if at_t is not None:
        return float(at_t) < inc_mean - 1.5 and prog < inc_mean - 1.5
    return len(p.get("not_yet_hit") or ()) >= 2 and prog < inc_mean - 1.5


def _is_unpromising_single_arena(pracs, eval_arenas):
    """Return missing eval arenas when a version was only practiced on a subset of arenas with 0 gain over incumbent."""
    if len(eval_arenas) <= 1 or not pracs:
        return []
    missing = [a for a in eval_arenas if a not in {p["arena"] for p in pracs}]
    if not missing:
        return []
    if all(
        (p.get("incumbent_at_t") is not None or p.get("same_round_inc_prog") is not None)
        and not p.get("unlocked")
        and not p.get("beat_inc_at_t")
        for p in pracs
    ):
        return missing
    return []


def _best_fallback_snapshot(candidate_snapshots, version_practices, eval_arenas):
    """Select the strongest verified modified snapshot, preferring cross-arena clean versions."""
    best_files = None
    best_rank = None
    eval_set = set(eval_arenas)
    for order, (ver, files) in enumerate(candidate_snapshots.items()):
        pracs = version_practices.get(ver) or []
        if not pracs:
            continue
        by_arena = {}
        for p in pracs:
            by_arena.setdefault(p["arena"], []).append(p)
        meaningful_clean_arenas = 0
        clean_eval_arenas = 0
        clean_total_arenas = 0
        unrecovered_regs = 0
        hard_collapsed = False
        deltas = []
        unlocked_all = set()
        for arena, runs in by_arena.items():
            latest = runs[-1]
            unlocked_all.update(latest.get("unlocked") or ())
            prog = float(latest.get("progress") or 0.0)
            if latest.get("incumbent_at_t") is not None:
                deltas.append(prog - float(latest["incumbent_at_t"]))
            elif latest.get("incumbent_mean") is not None:
                deltas.append(prog - float(latest["incumbent_mean"]))
            else:
                deltas.append(prog)
            if _is_practice_regression(latest):
                unrecovered_regs += 1
                if (
                    latest.get("incumbent_at_t") is not None
                    and latest["seconds"] >= 120
                    and prog < float(latest["incumbent_at_t"]) - 1.0
                ):
                    hard_collapsed = True
            elif (
                latest.get("severe_regression")
                and latest["seconds"] >= 120
                and (latest.get("time_matched_prog_drop") or latest.get("beat_by_inc_drop"))
                and not latest.get("unlocked")
            ):
                unrecovered_regs += 1
            else:
                clean_total_arenas += 1
                if arena in eval_set:
                    clean_eval_arenas += 1
                if not _is_early_inconclusive_practice(latest):
                    meaningful_clean_arenas += 1
        mean_delta = round(sum(deltas) / len(deltas), 3) if deltas else 0.0
        if meaningful_clean_arenas == 0 or unrecovered_regs >= len(by_arena):
            continue
        if (hard_collapsed or unrecovered_regs > 0) and mean_delta < 0:
            continue
        all_clean = 1 if unrecovered_regs == 0 else 0
        promising = 0 if _is_unpromising_single_arena(pracs, eval_arenas) else 1
        rank = (
            promising, all_clean, meaningful_clean_arenas, clean_eval_arenas, clean_total_arenas,
            len(unlocked_all), mean_delta, order,
        )
        if best_rank is None or rank >= best_rank:
            best_rank = rank
            best_files = files
    return best_files


READ_ONLY_TOOLS = {"shell", "read", "game_spec", "read_version"}


def develop(store, model, number, profile, parent, context, max_steps):
    parent_files = store.files(parent)
    recent_rows = store.history(profile, 20)
    baseline = _incumbent_baseline(recent_rows, parent, number)
    incumbent_comp = _incumbent_comparison(recent_rows, parent, number)
    incumbent_samples = {}
    if incumbent_comp is not None:
        for arena, pairs in incumbent_comp[2].items():
            loaded = [s for mid, _ in pairs if (s := _load_match_samples(mid))]
            if loaded:
                incumbent_samples[arena] = loaded
    history = []
    allowed_versions = {parent}
    for row in recent_rows:
        if row["id"] == number:
            continue
        if not row["candidate"] and row["status"] in ("interrupted", "rejected"):
            continue
        compact_inc = baseline is not None and row["parent"] == parent
        fb = previous_feedback(
            row["detail"], allowed_versions, store,
            include_incumbent=not compact_inc,
            include_practice_when_evaluated=False,
        )
        entry = {"round": row["id"], "candidate": row["candidate"], "status": row["status"]} | fb
        if row["candidate"]:
            allowed_versions.add(row["candidate"])
            if store.has_version(row["candidate"]):
                entry["files"] = sorted(store.files(row["candidate"]).keys())
        history.append(entry)
        if len(history) >= 6:
            break
    stagnant_total = 0
    stagnant_dev_only = 0
    stagnant_evals = []
    for row in recent_rows:
        if row["id"] == number or row["status"] == "interrupted":
            continue
        if row["parent"] != parent or row["status"] != "rejected":
            break
        stagnant_total += 1
        ev = row["detail"].get("training")
        if ev:
            md = _experiment_delta(ev) or {}
            stagnant_evals.append({"training": ev, "milestone_delta": md})
        else:
            stagnant_dev_only += 1
    manifest, inline_sources = initial_workspace_summary(parent_files)
    eval_arenas, eval_seconds, _ = PROFILES.get(profile, (TRAINING, 480, 2))
    init_payload = {
        "champion": parent, "files": manifest, "sources": inline_sources,
        "eval_arenas": list(eval_arenas), "eval_seconds": eval_seconds,
        "recent_experiments": history, "practice_reference": context,
        "steps_available": max_steps,
    }
    omitted_sources = [name for name in sorted(parent_files) if name not in inline_sources]
    if omitted_sources:
        init_payload["omitted_sources"] = omitted_sources
        init_payload["omitted_sources_note"] = (
            "These files exceeded the inline source budget and were omitted from 'sources'; "
            "call read(path=...) if you need them."
        )
    if baseline is not None:
        init_payload["incumbent_baseline"] = baseline
        if stagnant_total >= 3:
            if not stagnant_evals:
                init_payload["stagnation_note"] = (
                    f"Last {stagnant_total} rounds on champion {parent[:10]} ended in development without a passing "
                    "candidate (unchanged or regressed in practice). Avoid large rewrites—make one small, verified edit "
                    "targeting a missing milestone from incumbent_baseline and use restore_champion immediately if a "
                    "practice regresses."
                )
            else:
                deltas = [
                    float((e.get("milestone_delta") or {}).get("vs_incumbent") or 0.0)
                    for e in stagnant_evals
                ]
                best_delta = max(deltas)
                best_recent = max(
                    ((e.get("training") or {}).get("candidate") or {}).get("mean_progress", 0)
                    for e in stagnant_evals
                )
                any_new_ms = any((e.get("milestone_delta") or {}).get("new_milestones") for e in stagnant_evals)
                if not any_new_ms:
                    if stagnant_dev_only == 0:
                        lead = (
                            f"Last {len(stagnant_evals)} evaluated rounds on champion {parent[:10]} unlocked 0 new milestones "
                            f"(best matched delta {best_delta:+.3f}, best mean_progress {best_recent} vs incumbent {baseline['mean_progress']})"
                        )
                    else:
                        lead = (
                            f"Last {stagnant_total} rounds on champion {parent[:10]} were rejected "
                            f"({len(stagnant_evals)} evaluated with 0 new milestones, {stagnant_dev_only} ended in "
                            f"development without a valid candidate; best matched delta {best_delta:+.3f}, best "
                            f"mean_progress {best_recent} vs incumbent {baseline['mean_progress']})"
                        )
                    init_payload["stagnation_note"] = (
                        f"{lead}; do not repeat their rejected hypotheses, rely on within-noise "
                        "practice fluctuations, or rewrite working modules from scratch—target a different missing "
                        "milestone (or higher unit/damage output) from incumbent_baseline, inspect live building() "
                        "state in practice if needed, and make small verified edits (use restore_champion if an edit regresses)."
                    )
                else:
                    if stagnant_dev_only == 0:
                        lead = (
                            f"Last {len(stagnant_evals)} evaluated rounds on champion {parent[:10]} were rejected "
                            f"(best matched delta {best_delta:+.3f}, best mean_progress {best_recent} vs incumbent {baseline['mean_progress']})"
                        )
                    else:
                        lead = (
                            f"Last {stagnant_total} rounds on champion {parent[:10]} were rejected "
                            f"({len(stagnant_evals)} evaluated, {stagnant_dev_only} ended in development without a "
                            f"valid candidate; best matched delta {best_delta:+.3f}, best mean_progress {best_recent} "
                            f"vs incumbent {baseline['mean_progress']})"
                        )
                    init_payload["stagnation_note"] = (
                        f"{lead}; some unlocked partial milestones on one arena yet still failed "
                        "matched comparison due to regressions or intermittent collapses across evaluation games. Do not "
                        "repeat their rejected hypotheses—diagnose why existing milestones fail intermittently across runs, "
                        "verify reliability on every eval_arena, and make small targeted edits (use restore_champion if an edit regresses)."
                    )
    messages = [
        {"role": "system", "content": SYSTEM + "\n" + PROTOCOL},
        {"role": "user", "content": json.dumps(init_payload, ensure_ascii=False)},
    ]
    practices = []
    practiced_pairs = {}
    failed_versions = set()
    zero_action_versions = set()
    version_practices = {}
    incumbent_practices = {}
    warned_submit_checks = set()
    single_arena_refused_ids = set()
    pending_submit_summary = None
    modified_practiced_arenas = set()
    failed_practice_streak = 0
    total_failed_practices = 0
    no_new_milestone_practices = 0
    blind_practice_streak = 0
    regression_streak = 0
    blocked_repeat_streak = 0
    shell_no_edit_streak = 0
    shell_error_streak = 0
    read_only_streak = 0
    last_shell_output = None
    same_shell_out_streak = 0
    last_workspace_ver = parent
    stuck_abort = False
    candidate_snapshots = {}
    last_good_files = None
    call_history = []
    template_history = []
    shell_templates = []
    compact_budget = max(130000, len(messages[1]["content"]) + 50000)
    try:
        comp_params = inspect.signature(model.completion).parameters
        accepts_temp = "temperature" in comp_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in comp_params.values()
        )
    except (TypeError, ValueError):
        accepts_temp = False
    directory = DATA / "rounds" / str(number)
    directory.mkdir(parents=True, exist_ok=True)
    with Worker(parent_files) as dev, (directory / "developer.jsonl").open("a") as trace:
        for i in range(max_steps):
            compact_history(messages, budget=compact_budget)
            if blocked_repeat_streak >= 1 and accepts_temp:
                temp = 0.65 if blocked_repeat_streak == 1 else 0.85
                response = model.completion(messages, tools=DEV_TOOLS, temperature=temp)
            else:
                response = model.completion(messages, tools=DEV_TOOLS)
            native = (response.get("tool_calls") or [None])[0]
            assistant = {"role": "assistant", "content": response.get("content") or ""}
            if native:
                assistant["tool_calls"] = [native]
            trace.write(json.dumps({"step": i+1, "reply": assistant}, ensure_ascii=False)+"\n")
            trace.flush()
            # The candidate's text is data, and only a single scoped tool call is dispatched.
            messages.append(assistant)
            tool = None
            call_sig = None
            call_tmpl = None
            repeat_info = None
            template_cycle = None
            is_ro_dup = False
            shell_template_streak = 0
            practice_failed = False
            step_blocked = False
            practice_warnings = []
            try:
                call = model_call(assistant, native)
                tool = call["tool"]
                print(f"  developer {i+1}/{max_steps}: {tool}", flush=True)
                call_sig = json.dumps(call, sort_keys=True, ensure_ascii=False)
                repeat_info = _detect_repeat_cycle(call_history, call_sig)
                call_history.append(call_sig)
                call_tmpl = _call_template(call, call_sig)
                template_cycle = _detect_template_cycle(template_history, call_tmpl)
                tmpl = _shell_template(call)
                shell_templates.append(tmpl)
                shell_template_streak = _trailing_streak(shell_templates, tmpl)
                is_ro_dup = (
                    tool in READ_ONLY_TOOLS
                    and repeat_info is not None
                    and repeat_info[0] == "warn"
                    and repeat_info[1] == 1
                )
                if (repeat_info and repeat_info[0] == "block") or is_ro_dup:
                    step_blocked = True
                    _, period, count = repeat_info
                    if period == 1:
                        raise ValueError(
                            f"blocked repeated identical {tool} call ({count}x in a row); "
                            "stop repeating and choose a different action (edit code, inspect logs, run practice, or submit)"
                        )
                    raise ValueError(
                        f"blocked repeated {period}-step tool-call loop ({tool} repeating identical cycle); "
                        "stop repeating the same sequence and change your code or approach"
                    )
                if template_cycle and template_cycle[0] == "block":
                    step_blocked = True
                    _, t_period, _ = template_cycle
                    raise ValueError(
                        f"blocked repetitive {t_period}-step parametric tool-call loop ({tool} repeating nearly-identical "
                        f"{t_period}-step cycle differing only in numbers); stop tweaking constants in a loop and change "
                        "your approach, inspect logs, test another arena, or submit"
                    )
                if shell_template_streak >= 5:
                    step_blocked = True
                    raise ValueError(
                        f"blocked repetitive shell loop ({shell_template_streak}x consecutive commands differing only in numbers); "
                        "aggregate your inspection in one script or choose a different action (edit code, run practice, or submit)"
                    )
                if tool == "shell" and shell_no_edit_streak >= 16:
                    step_blocked = True
                    raise ValueError(
                        f"blocked prolonged shell-only loop ({shell_no_edit_streak} consecutive shell calls without modifying code or practicing); "
                        "use the edit/write tool (not shell), run practice, or submit"
                    )
                if tool == "shell" and shell_error_streak >= 6:
                    step_blocked = True
                    raise ValueError(
                        f"blocked repeated failing shell commands ({shell_error_streak} consecutive shell errors); "
                        "fix the command syntax or switch to read/edit/write tools"
                    )
                if tool in READ_ONLY_TOOLS and read_only_streak >= 20:
                    step_blocked = True
                    raise ValueError(
                        f"blocked prolonged read-only loop ({read_only_streak} consecutive read/shell/game_spec calls "
                        "without modifying code or practicing); use the edit/write tool (not shell), run practice, or submit"
                    )
                if tool in WORKSPACE_TOOLS:
                    result = workspace_call(dev, call)
                    if tool == "shell":
                        shell_error_streak = 0
                        shell_no_edit_streak += 1
                        read_only_streak += 1
                        cmd_text = str(call.get("command") or "")
                        if any(tok in cmd_text for tok in ("last-actions", "last-observations", "last-player", "/tmp/last-")):
                            blind_practice_streak = 0
                        norm_out = result.strip() if isinstance(result, str) else ""
                        workspace_changed = False
                        if (
                            shell_no_edit_streak >= 8
                            or read_only_streak >= 8
                            or (len(norm_out) >= 80 and norm_out == last_shell_output)
                        ):
                            try:
                                cur_snap_ver = source_id(dev.snapshot())
                            except (CandidateError, ValueError):
                                cur_snap_ver = last_workspace_ver
                            if cur_snap_ver != last_workspace_ver:
                                last_workspace_ver = cur_snap_ver
                                shell_no_edit_streak = 0
                                read_only_streak = 0
                                workspace_changed = True
                        if workspace_changed or len(norm_out) < 80:
                            last_shell_output = None
                            same_shell_out_streak = 0
                        elif norm_out == last_shell_output:
                            same_shell_out_streak += 1
                            if same_shell_out_streak >= 3:
                                step_blocked = True
                                raise ValueError(
                                    f"blocked repetitive shell output ({same_shell_out_streak}x consecutive shell calls "
                                    f"returned identical {len(norm_out)}-char output); stop re-querying the same data "
                                    "and use edit/write, run practice, or submit"
                                )
                            result = (
                                f"[identical {len(norm_out)}-char output to previous shell call omitted; "
                                "stop re-querying the same data]"
                            )
                            practice_warnings.append(
                                "2 consecutive shell commands produced identical output; do not rewrite scripts "
                                "to re-dump the same data—edit code, inspect something new, or run practice."
                            )
                        else:
                            last_shell_output = norm_out
                            same_shell_out_streak = 1
                    elif tool == "read":
                        shell_no_edit_streak = 0
                        shell_error_streak = 0
                        last_shell_output = None
                        same_shell_out_streak = 0
                        read_only_streak += 1
                    else:
                        shell_no_edit_streak = 0
                        shell_error_streak = 0
                        read_only_streak = 0
                        last_shell_output = None
                        same_shell_out_streak = 0
                        if tool in ("edit", "write", "delete"):
                            last_workspace_ver = None
                elif tool == "game_spec":
                    shell_no_edit_streak = 0
                    shell_error_streak = 0
                    last_shell_output = None
                    same_shell_out_streak = 0
                    result = lookup_game_spec(call.get("query", "catalog"))
                    read_only_streak += 1
                elif tool == "read_version":
                    shell_no_edit_streak = 0
                    shell_error_streak = 0
                    last_shell_output = None
                    same_shell_out_streak = 0
                    if not isinstance(call.get("version"), str) or not isinstance(call.get("path"), str) or not call["path"]:
                        raise ValueError("read_version requires 'version' and 'path' string arguments")
                    if call["version"] not in allowed_versions:
                        raise ValueError("choose a recent candidate or incumbent")
                    ver_files = store.files(call["version"])
                    req_path = source_path(call["path"])
                    if req_path not in ver_files:
                        raise ValueError(f"{req_path} not found in version {call['version'][:10]}")
                    result = ver_files[req_path][:16000]
                    read_only_streak += 1
                elif tool == "restore_champion":
                    shell_no_edit_streak = 0
                    shell_error_streak = 0
                    read_only_streak = 0
                    last_shell_output = None
                    same_shell_out_streak = 0
                    restore_path = call.get("path")
                    result = restore_champion_files(dev, parent_files, path=restore_path)
                    regression_streak = 0
                    if not restore_path:
                        candidate_snapshots.clear()
                        last_good_files = None
                        pending_submit_summary = None
                        no_new_milestone_practices = 0
                        blind_practice_streak = 0
                        modified_practiced_arenas.clear()
                        last_workspace_ver = parent
                    else:
                        last_workspace_ver = None
                elif tool == "practice":
                    shell_no_edit_streak = 0
                    shell_error_streak = 0
                    read_only_streak = 0
                    last_shell_output = None
                    same_shell_out_streak = 0
                    if call.get("arena") not in TRAINING:
                        raise ValueError("practice arenas: A, B")
                    duration = max(10, min(600, int(call.get("seconds", 35))))
                    cur_ver = source_id(dev.snapshot())
                    pair = (cur_ver, call["arena"])
                    prior_durs = practiced_pairs.get(pair, [])
                    prior_runs = len(prior_durs)
                    is_longer = bool(prior_durs) and duration >= max(prior_durs) + 60
                    if prior_runs >= 1 and cur_ver in failed_versions:
                        step_blocked = True
                        raise ValueError(
                            f"blocked duplicate practice: unchanged source {cur_ver[:10]} already failed practice on arena "
                            f"{call['arena']}; fix player.py before practicing again"
                        )
                    if prior_runs >= 3 or (prior_runs >= 2 and not is_longer):
                        step_blocked = True
                        raise ValueError(
                            f"blocked duplicate practice: unchanged source {cur_ver[:10]} already practiced {prior_runs}x "
                            f"on arena {call['arena']}; modify code before practicing again"
                        )
                    result = practice(dev, model, call["arena"], duration, practices, store)
                    last_workspace_ver = result["version"]
                    allowed_versions.add(result["version"])
                    pair = (result["version"], call["arena"])
                    res_prior_durs = practiced_pairs.get(pair, [])
                    res_is_longer = bool(res_prior_durs) and duration >= max(res_prior_durs) + 60
                    if len(res_prior_durs) >= 1 and not res_is_longer:
                        result["note"] = "identical source already practiced on this arena; modify code before practicing again"
                    practiced_pairs.setdefault(pair, []).append(duration)
                    report = result.get("report", {})
                    if "error" not in report:
                        failed_versions.discard(result["version"])
                        failed_practice_streak = 0
                        performed_action = _performed_action(report)
                        arena_base = (baseline.get("arenas") or {}).get(call["arena"]) if baseline else None
                        at_t = _incumbent_at_duration(incumbent_samples.get(call["arena"]), duration)
                        unlocked = []
                        not_yet_hit = []
                        still_missing = []
                        missed_at_t = None
                        prog = float(report.get("progress") or 0.0)
                        if arena_base:
                            inc_achieved = arena_base["achieved_milestones"]
                            inc_missing = arena_base["missing_milestones"]
                            unlocked = [m for m in inc_missing if _milestone_unlocked(report, m, arena_base)]
                            not_yet_hit = [m for m in inc_achieved if _milestone_value(report, m) <= 0]
                            still_missing = [m for m in inc_missing if m not in unlocked]
                            delta = {
                                "arena": call["arena"],
                                "practice_seconds": duration,
                                "eval_seconds": eval_seconds,
                                "incumbent_mean_progress": arena_base["mean_progress"],
                                "practice_progress": report.get("progress"),
                                "new_milestones": unlocked,
                                "incumbent_not_seen": not_yet_hit,
                                "still_missing": still_missing,
                            }
                            if at_t is not None:
                                missed_at_t = [m for m in at_t["achieved_milestones"] if _milestone_value(report, m) <= 0]
                                delta["incumbent_at_practice_seconds"] = at_t["mean_progress"]
                                if at_t.get("games", 0) >= 2 and at_t["max_progress"] > at_t["min_progress"]:
                                    delta["incumbent_at_practice_seconds_range"] = [at_t["min_progress"], at_t["max_progress"]]
                                delta["incumbent_not_seen_at_practice_seconds"] = missed_at_t
                            if result["version"] == parent:
                                delta["is_incumbent"] = True
                            else:
                                inc_prac_cur = incumbent_practices.get(call["arena"])
                                if inc_prac_cur is not None:
                                    delta["same_round_incumbent_practice"] = {
                                        "seconds": inc_prac_cur[0],
                                        "progress": inc_prac_cur[1],
                                    }
                            result["baseline_delta"] = delta
                        if result["version"] == parent:
                            prev_inc = incumbent_practices.get(call["arena"])
                            if prev_inc is None or (duration, prog) >= prev_inc:
                                incumbent_practices[call["arena"]] = (duration, prog)
                        if performed_action:
                            zero_action_versions.discard(result["version"])
                            snap = store.files(result["version"])
                            severe_regression = False
                            missed_expected = not_yet_hit
                            time_matched_prog_drop = False
                            beat_by_inc_drop = False
                            beat_inc_at_t = False
                            same_round_inc_prog = None
                            if result["version"] != parent:
                                modified_practiced_arenas.add(call["arena"])
                                inc_prac = incumbent_practices.get(call["arena"])
                                if inc_prac is not None and duration == inc_prac[0]:
                                    same_round_inc_prog = float(inc_prac[1])
                                if arena_base:
                                    beat_by_inc_drop = (
                                        inc_prac is not None and duration >= inc_prac[0] and prog < inc_prac[1] - 0.15
                                    )
                                    clear_prog_gain = at_t is not None and prog >= at_t["mean_progress"] + 0.5
                                    ref_prog = at_t["mean_progress"] if at_t is not None else float(arena_base["mean_progress"])
                                    net_gain_with_unlock = bool(unlocked and prog >= ref_prog and not beat_by_inc_drop)
                                    if at_t is not None:
                                        missed_expected = missed_at_t
                                        tiny_damage_noise = (
                                            bool(missed_expected)
                                            and set(missed_expected) <= {"enemy_base_damage", "enemy_core_damage"}
                                            and prog >= at_t["mean_progress"] - 0.15
                                        )
                                        time_matched_prog_drop = (duration >= 120 and prog < at_t["mean_progress"] - 0.15)
                                        severe_regression = (
                                            (
                                                bool(missed_expected and duration >= 90)
                                                and not clear_prog_gain
                                                and not net_gain_with_unlock
                                                and not tiny_damage_noise
                                            )
                                            or time_matched_prog_drop
                                            or beat_by_inc_drop
                                        )
                                    else:
                                        missed_expected = not_yet_hit
                                        severe_regression = (
                                            bool(
                                                not_yet_hit
                                                and (duration >= 180 or (duration >= 120 and len(not_yet_hit) >= 2))
                                                and not net_gain_with_unlock
                                            )
                                            or beat_by_inc_drop
                                        )
                                    if severe_regression:
                                        regression_streak += 1
                                        if missed_expected and at_t is not None:
                                            msg = (
                                                f"Practice on arena {call['arena']} ({duration}s) did not achieve incumbent "
                                                f"milestone(s) {missed_expected} (progress {report.get('progress')} vs incumbent "
                                                f"{at_t['mean_progress']} at {duration}s / {arena_base['mean_progress']} at {eval_seconds}s); "
                                                "verify this is not a regression before submitting."
                                            )
                                        elif missed_expected and at_t is None:
                                            msg = (
                                                f"Practice on arena {call['arena']} ({duration}s) did not achieve incumbent "
                                                f"milestone(s) {not_yet_hit} (progress {report.get('progress')} vs incumbent "
                                                f"{arena_base['mean_progress']} at {eval_seconds}s); verify this is not a regression before submitting."
                                            )
                                        elif time_matched_prog_drop:
                                            extra = (
                                                f" despite unlocking {unlocked} (check whether peak alive units or another term dropped)"
                                                if unlocked else ""
                                            )
                                            msg = (
                                                f"Practice on arena {call['arena']} ({duration}s) scored {report.get('progress')} "
                                                f"vs incumbent {at_t['mean_progress']} at {duration}s{extra}; "
                                                "verify this is not a regression before submitting."
                                            )
                                        else:
                                            msg = (
                                                f"Practice on arena {call['arena']} ({duration}s) scored {report.get('progress')} "
                                                f"vs same-round incumbent practice {inc_prac[1]} ({inc_prac[0]}s); "
                                                "verify this is not a regression before submitting."
                                            )
                                        if regression_streak >= 2:
                                            msg += (
                                                f" ({regression_streak} consecutive regressed practices; use restore_champion to "
                                                "revert broken files and make a smaller targeted edit instead of patching a broken rewrite.)"
                                            )
                                        practice_warnings.append(msg)
                                    elif duration >= 120:
                                        regression_streak = 0
                                    if not severe_regression and net_gain_with_unlock and missed_expected and duration >= 90:
                                        practice_warnings.append(
                                            f"Practice on arena {call['arena']} ({duration}s) unlocked {unlocked} and beat incumbent "
                                            f"({report.get('progress')} vs {ref_prog}), but missed incumbent milestone(s) {missed_expected}; "
                                            "recovering them would add even more margin."
                                        )
                                    inc_ceiling = float(at_t["max_progress"]) if at_t is not None else None
                                    if same_round_inc_prog is not None:
                                        inc_ceiling = same_round_inc_prog if inc_ceiling is None else max(inc_ceiling, same_round_inc_prog)
                                    beat_inc_at_t = inc_ceiling is not None and prog > inc_ceiling + 0.05
                                    beat_inc_eval = prog > float(arena_base["mean_progress"]) + 0.05
                                    if duration >= 120:
                                        if unlocked or beat_inc_at_t:
                                            no_new_milestone_practices = 0
                                        else:
                                            no_new_milestone_practices += 1
                                            if no_new_milestone_practices >= 2:
                                                practice_warnings.append(
                                                    f"{no_new_milestone_practices} modified practices unlocked 0 new milestones "
                                                    f"(still missing on {call['arena']}: {still_missing[:5]}); reducing action errors "
                                                    f"or tuning existing drills/belts alone will not beat incumbent "
                                                    f"{arena_base['mean_progress']}—target a missing milestone and inspect "
                                                    "/tmp/last-actions.jsonl, /tmp/last-observations.jsonl, or building() state "
                                                    "to diagnose stalled blocks or unit behavior."
                                                )
                                        if unlocked or beat_inc_eval:
                                            blind_practice_streak = 0
                                        else:
                                            blind_practice_streak += 1
                                            if blind_practice_streak >= 4:
                                                short_tie_note = (
                                                    f" (scoring {report.get('progress')} in {duration}s still does not exceed "
                                                    f"incumbent's eval@{eval_seconds}s {arena_base['mean_progress']})"
                                                    if beat_inc_at_t and duration < eval_seconds
                                                    else ""
                                                )
                                                practice_warnings.append(
                                                    f"{blind_practice_streak} consecutive modified practices without inspecting "
                                                    f"practice logs unlocked 0 new milestones and did not exceed incumbent "
                                                    f"eval@{eval_seconds}s ({arena_base['mean_progress']}){short_tie_note}; "
                                                    "stop blind edit-practice guessing—run one shell script to inspect "
                                                    "/tmp/last-actions.jsonl, /tmp/last-observations.jsonl, and /tmp/last-player.log "
                                                    "to confirm why the targeted milestone is still 0 before the next practice."
                                                )
                                elif same_round_inc_prog is not None:
                                    beat_inc_at_t = prog > same_round_inc_prog + 0.05
                                version_practices.setdefault(result["version"], []).append({
                                    "arena": call["arena"],
                                    "seconds": duration,
                                    "progress": report.get("progress"),
                                    "unlocked": unlocked,
                                    "not_yet_hit": not_yet_hit,
                                    "missed_expected": missed_expected,
                                    "incumbent_at_t": at_t["mean_progress"] if at_t is not None else None,
                                    "incumbent_at_t_min": at_t["min_progress"] if at_t is not None else None,
                                    "incumbent_at_t_max": at_t["max_progress"] if at_t is not None else None,
                                    "same_round_inc_prog": same_round_inc_prog,
                                    "beat_inc_at_t": beat_inc_at_t,
                                    "incumbent_mean": float(arena_base["mean_progress"]) if arena_base else None,
                                    "time_matched_prog_drop": time_matched_prog_drop,
                                    "beat_by_inc_drop": beat_by_inc_drop,
                                    "severe_regression": severe_regression,
                                })
                            if _has_meaningful_change(snap, parent_files):
                                candidate_snapshots[result["version"]] = snap
                                last_good_files = _best_fallback_snapshot(
                                    candidate_snapshots, version_practices, eval_arenas
                                )
                        else:
                            zero_action_versions.add(result["version"])
                            candidate_snapshots.pop(result["version"], None)
                            last_good_files = _best_fallback_snapshot(
                                candidate_snapshots, version_practices, eval_arenas
                            )
                            if result["version"] != parent:
                                regression_streak += 1
                            note = (
                                "practice performed 0 accepted game actions (read-only probe or every action failed); "
                                "fix your action loop or call restore_champion to revert broken files before finishing"
                            )
                            result["note"] = f"{result['note']} {note}" if result.get("note") else note
                    else:
                        failed_versions.add(result["version"])
                        candidate_snapshots.pop(result["version"], None)
                        last_good_files = _best_fallback_snapshot(
                            candidate_snapshots, version_practices, eval_arenas
                        )
                        failed_practice_streak += 1
                        total_failed_practices += 1
                        practice_failed = True
                        if "process closed stdout, exit=0" in str(report.get("error", "")):
                            practice_warnings.append(
                                "player.py exited 0 early; use game_spec for static vanilla catalog/block specs instead of "
                                "overwriting player.py with throwaway probes, or keep player.py running until EOF."
                            )
                        elif "kicked by server" in str(report.get("error", "")):
                            practice_warnings.append(
                                "Server kicked the ordinary player for excessive/invalid interaction rate; throttle repeated "
                                "config/build/withdraw/deposit calls and avoid re-configuring blocks that already match the desired state."
                            )
                elif tool == "submit":
                    shell_no_edit_streak = 0
                    shell_error_streak = 0
                    read_only_streak = 0
                    last_shell_output = None
                    same_shell_out_streak = 0
                    if any(call.get(k) is None for k in ("hypothesis", "change", "expected")):
                        raise ValueError("submit requires 'hypothesis', 'change', and 'expected' string arguments")
                    summary = {k: str(call[k])[:1400] for k in ("hypothesis", "change", "expected")}
                    check_general(summary)
                    files = candidate_source(dev, parent_files)
                    cur_id = source_id(files)
                    if cur_id in failed_versions:
                        raise ValueError(
                            f"refused to submit: source {cur_id[:10]} failed practice with a player error; "
                            "fix the bug and re-verify with practice first"
                        )
                    if cur_id in zero_action_versions:
                        raise ValueError(
                            f"refused to submit: source {cur_id[:10]} performed 0 accepted game actions in practice; "
                            "fix your action loop or call restore_champion and make a targeted edit"
                        )
                    cur_pracs = version_practices.get(cur_id) or []
                    steps_left_now = max_steps - i - 1
                    submit_key = (cur_id, len(cur_pracs))
                    unrecovered_regs = _unrecovered_regressions(cur_pracs)
                    hard_reg = _hard_submit_regression(cur_pracs)
                    all_below_t = bool(cur_pracs) and all(
                        p.get("incumbent_at_t") is not None
                        and p["seconds"] >= 120
                        and float(p.get("progress") or 0.0) < p["incumbent_at_t"] - 0.15
                        for p in cur_pracs
                    )
                    if hard_reg is not None:
                        missed = hard_reg.get("missed_expected") or hard_reg["not_yet_hit"]
                        raise ValueError(
                            f"refused submit: source {cur_id[:10]} has an unrecovered severe regression on arena "
                            f"{hard_reg['arena']} ({hard_reg['seconds']}s, progress {hard_reg['progress']} vs incumbent "
                            f"{hard_reg.get('incumbent_at_t')}, missing incumbent milestones {missed}). Fix the "
                            f"regression, pass practice on arena {hard_reg['arena']}, or call restore_champion "
                            "(cannot override without fixing or re-verifying)."
                        )
                    missing_arenas = (
                        [a for a in eval_arenas if a not in {p["arena"] for p in cur_pracs}]
                        if len(eval_arenas) > 1 and cur_pracs
                        else []
                    )
                    if steps_left_now >= 1 and submit_key not in warned_submit_checks:
                        if not cur_pracs:
                            warned_submit_checks.add(submit_key)
                            raise ValueError(
                                f"refused unverified submit: current source {cur_id[:10]} has not passed practice since your "
                                f"last edit; run practice on arena {eval_arenas[0]} to verify your changes before submitting "
                                "(or call submit again to override)."
                            )
                        if unrecovered_regs:
                            worst = max(unrecovered_regs, key=lambda p: len(p.get("missed_expected") or p["not_yet_hit"]))
                            missed = worst.get("missed_expected") or worst["not_yet_hit"]
                            warned_submit_checks.add(submit_key)
                            raise ValueError(
                                f"refused premature submit: source {cur_id[:10]} regressed in practice on arena {worst['arena']} "
                                f"({worst['seconds']}s, progress {worst['progress']}, missing incumbent milestones {missed}, "
                                f"{len(worst['unlocked'])} new milestones unlocked). Fix the regression or call restore_champion "
                                "to revert broken files; if you are certain this improves over eval_seconds, call submit again."
                            )
                        if all_below_t:
                            worst = min(cur_pracs, key=lambda p: float(p.get("progress") or 0.0) - p["incumbent_at_t"])
                            warned_submit_checks.add(submit_key)
                            raise ValueError(
                                f"refused premature submit: source {cur_id[:10]} scored below time-matched incumbent across "
                                f"practiced arenas (e.g. arena {worst['arena']} {worst['seconds']}s: {worst['progress']} vs "
                                f"incumbent {worst['incumbent_at_t']}). Fix the regression (check peak alive units or stalled blocks) "
                                "or call submit again if you are certain it improves over eval_seconds."
                            )
                    if steps_left_now >= 1 and missing_arenas:
                        tested_arenas = {p["arena"] for p in cur_pracs}
                        single_arena_refused_ids.add(cur_id)
                        pending_submit_summary = (cur_id, summary)
                        if steps_left_now == 1 and unrecovered_regs:
                            reg_arenas = sorted({p["arena"] for p in unrecovered_regs})
                            extra = (
                                f" (this is your final remaining step, and arena(s) {reg_arenas} still have an "
                                "unrecovered practice regression, so the step-limit guard will not auto-evaluate "
                                "this tree while that regression remains)."
                            )
                        elif steps_left_now == 1:
                            extra = (
                                " (this is your final remaining step; if the practice passes without regression, "
                                "the working tree will be evaluated automatically at the step limit)."
                            )
                        else:
                            extra = " before submitting (cannot override while steps remain)."
                        raise ValueError(
                            f"refused single-arena submit: source {cur_id[:10]} was only practiced on "
                            f"{sorted(tested_arenas)} (missing eval arena(s): {missing_arenas}); run practice on "
                            f"arena {missing_arenas[0]} to verify cross-map generalization{extra}"
                        )
                    if steps_left_now >= 1 and submit_key not in warned_submit_checks:
                        latest_by_arena = {p["arena"]: p for p in cur_pracs}
                        all_no_gain = bool(latest_by_arena) and all(
                            p["seconds"] >= 120
                            and not p.get("unlocked")
                            and (p.get("incumbent_at_t") is not None or p.get("same_round_inc_prog") is not None)
                            and not p.get("beat_inc_at_t")
                            for p in latest_by_arena.values()
                        )
                        if all_no_gain:
                            details = []
                            for arena in sorted(latest_by_arena):
                                p = latest_by_arena[arena]
                                parts = []
                                if p.get("incumbent_at_t") is not None:
                                    rng = ""
                                    if (
                                        p.get("incumbent_at_t_min") is not None
                                        and p.get("incumbent_at_t_max") is not None
                                        and p["incumbent_at_t_max"] > p["incumbent_at_t_min"]
                                    ):
                                        rng = f" [range {p['incumbent_at_t_min']}..{p['incumbent_at_t_max']}]"
                                    parts.append(f"incumbent {p['incumbent_at_t']}{rng}")
                                if p.get("same_round_inc_prog") is not None:
                                    parts.append(f"same-round {p['same_round_inc_prog']}")
                                if p.get("incumbent_mean") is not None and p["seconds"] < eval_seconds:
                                    parts.append(f"eval@{eval_seconds}s {p['incumbent_mean']}")
                                details.append(f"{arena}@{p['seconds']}s: {p['progress']} vs {', '.join(parts)}")
                            short_cap_note = ""
                            if all(
                                p.get("incumbent_mean") is not None
                                and p["seconds"] < eval_seconds
                                and float(p.get("progress") or 0.0) <= float(p["incumbent_mean"]) + 0.05
                                for p in latest_by_arena.values()
                            ):
                                short_cap_note = (
                                    f" Note: reaching the incumbent's eval@{eval_seconds}s score earlier in a shorter "
                                    f"practice does not raise the {eval_seconds}s evaluation score unless it unlocks a "
                                    "missing milestone, higher peak units, or enemy damage."
                                )
                            warned_submit_checks.add(submit_key)
                            pending_submit_summary = (cur_id, summary)
                            raise ValueError(
                                f"refused no-gain submit: source {cur_id[:10]} unlocked 0 new milestones and did not "
                                f"exceed the incumbent's time-matched range on any practiced arena ({'; '.join(details)})."
                                f"{short_cap_note} Target a missing milestone, verify with a longer/repeat practice if "
                                "the gain appears later or via cross-run reliability, or call submit again to override."
                            )
                    elif steps_left_now == 0:
                        if not cur_pracs and (regression_streak >= 1 or last_good_files is not None):
                            reason = (
                                f"after {regression_streak} consecutive regressed practice(s)"
                                if regression_streak >= 1
                                else "while a verified passing practice snapshot is available"
                            )
                            raise ValueError(
                                f"refused unverified final-step submit: source {cur_id[:10]} was never practiced {reason}"
                            )
                        if unrecovered_regs and submit_key not in warned_submit_checks:
                            worst = max(unrecovered_regs, key=lambda p: len(p.get("missed_expected") or p["not_yet_hit"]))
                            missed = worst.get("missed_expected") or worst["not_yet_hit"]
                            raise ValueError(
                                f"refused regressed final-step submit: source {cur_id[:10]} missed incumbent milestones {missed} "
                                f"on arena {worst['arena']} ({worst['seconds']}s, progress {worst['progress']})"
                            )
                        if all_below_t and not any(p.get("unlocked") for p in cur_pracs):
                            worst = min(cur_pracs, key=lambda p: float(p.get("progress") or 0.0) - p["incumbent_at_t"])
                            raise ValueError(
                                f"refused regressed final-step submit: source {cur_id[:10]} scored below time-matched incumbent "
                                f"across practiced arenas with 0 new milestones (arena {worst['arena']} {worst['seconds']}s: "
                                f"{worst['progress']} vs incumbent {worst['incumbent_at_t']})"
                            )
                        if (
                            cur_id in single_arena_refused_ids
                            and missing_arenas
                            and all(
                                (p.get("incumbent_at_t") is not None or p.get("same_round_inc_prog") is not None)
                                and not p.get("unlocked")
                                and not p.get("beat_inc_at_t")
                                for p in cur_pracs
                            )
                        ):
                            raise ValueError(
                                f"refused single-arena final-step submit: source {cur_id[:10]} ignored prior single-arena "
                                f"refusal (still missing {missing_arenas}) with 0 new milestones and no gain over incumbent"
                            )
                    trace.write(json.dumps({"step": i+1, "result": "submitted for evaluation"})+"\n")
                    return files, {**summary, "practices": practices}
                else:
                    raise ValueError("unknown tool")
            except (CandidateError, ValueError, KeyError, TypeError) as error:
                if call_sig is None:
                    call_history.append(None)
                    shell_templates.append(None)
                    template_history.append(None)
                if tool == "shell" and not step_blocked:
                    shell_error_streak += 1
                    shell_no_edit_streak += 1
                    read_only_streak += 1
                    last_shell_output = None
                    same_shell_out_streak = 0
                result = {"error": str(error)[:3500]}
                print(f"  development feedback: {str(error)[:240]}", flush=True)
            if call_sig is not None and not step_blocked:
                template_history.append(call_tmpl)
            if step_blocked:
                blocked_repeat_streak += 1
            else:
                blocked_repeat_streak = 0
            steps_left = max_steps - i - 1
            payload = {"steps_left": steps_left}
            warnings = []
            if isinstance(result, str) and result.startswith("unchanged "):
                warnings.append("write made no change because the file already had identical content; "
                                "make a targeted edit or move on to practice/submit.")
            if tool == "practice" and isinstance(result, dict) and result.get("note"):
                warnings.append(result["note"])
            warnings.extend(practice_warnings)
            if repeat_info and repeat_info[0] == "warn" and not is_ro_dup:
                _, period, _ = repeat_info
                if period == 1:
                    warnings.append(f"Repeated identical {tool} call (2x in a row). "
                                    "Do not repeat unchanged calls; choose a different action.")
                else:
                    warnings.append(f"Repeated identical {period}-step tool-call loop (2 cycles in a row). "
                                    "Change your code or approach instead of repeating the same cycle.")
            if template_cycle and template_cycle[0] == "warn" and not step_blocked and not (repeat_info and repeat_info[0] == "warn"):
                _, t_period, t_count = template_cycle
                warnings.append(
                    f"Repeated nearly-identical {t_period}-step tool-call cycle ({t_count}x, differing only in numbers). "
                    "Stop tweaking constants in a loop—inspect logs, change your approach, test another arena, or submit."
                )
            if shell_template_streak == 4 and not step_blocked:
                warnings.append(
                    "4 consecutive nearly-identical shell commands (differing only in numbers); "
                    "combine your query into one script or move on to editing/practicing."
                )
            if tool == "shell" and not step_blocked and shell_no_edit_streak in (8, 12):
                warnings.append(
                    f"{shell_no_edit_streak} consecutive shell calls without modifying code or practicing; "
                    "combine log queries into one command and move on to edit/write or practice."
                )
            elif tool in READ_ONLY_TOOLS and not step_blocked and read_only_streak in (12, 16):
                warnings.append(
                    f"{read_only_streak} consecutive read-only calls (read/shell/game_spec) without modifying code or practicing; "
                    "use the edit/write tool to apply a targeted change and test it with practice."
                )
            if tool == "shell" and not step_blocked and shell_error_streak in (4, 5):
                warnings.append(
                    f"{shell_error_streak} consecutive shell commands failed; "
                    "fix the command syntax or switch to read/edit/write tools."
                )
            if 3 <= blocked_repeat_streak < 6:
                warnings.append(
                    f"Blocked {blocked_repeat_streak} times in a row; this session will abort at 6 consecutive blocks "
                    "unless you choose a genuinely different action."
                )
            if practice_failed and (failed_practice_streak >= 3 or (total_failed_practices >= 4 and last_good_files is None)):
                warnings.append("Multiple practice runs failed with player errors; stop running throwaway probes and edit "
                                "the real playable policy in /work (the initial champion source is in your first user message).")
            if steps_left in (16, 12) and last_good_files is None:
                warnings.append(f"No modified playable policy has passed practice yet ({steps_left} steps left): stop probing, "
                                "implement a targeted improvement to the incumbent's modules, and test it with practice.")
            if steps_left in (10, 6) and len(eval_arenas) > 1 and modified_practiced_arenas:
                missing_arenas = [a for a in eval_arenas if a not in modified_practiced_arenas]
                if missing_arenas:
                    warnings.append(
                        f"Modified code has only been practiced on {sorted(modified_practiced_arenas)} so far; "
                        f"reserve a step to practice on {missing_arenas} before submitting."
                    )
            if steps_left <= 6:
                warnings.append("Few steps left: ensure player.py is your improved playable policy (not a temporary probe you "
                                "wrote earlier this round), verify with practice, and call submit only with real changes over the champion.")
            if warnings:
                payload["warning"] = " ".join(warnings)
            trace_entry = {"step": i+1, "result": result}
            if warnings:
                trace_entry["warning"] = payload["warning"]
            trace.write(json.dumps(trace_entry, ensure_ascii=False)+"\n")
            trace.flush()
            payload["result"] = result
            feedback = {"role": "user", "content": json.dumps(payload, ensure_ascii=False)[:22000]}
            if native:
                feedback.update(role="tool", tool_call_id=native["id"])
            messages.append(feedback)
            if blocked_repeat_streak >= 6:
                stuck_abort = True
                print(f"  developer aborting stuck loop after {blocked_repeat_streak} consecutive blocked calls", flush=True)
                break
        if stuck_abort:
            fb_missing = []
            if last_good_files is not None:
                fb_id = source_id(last_good_files)
                fb_missing = _is_unpromising_single_arena(version_practices.get(fb_id) or [], eval_arenas)
            if last_good_files is None or fb_missing:
                extra = (
                    f" (only single-arena no-gain snapshot missing {fb_missing})"
                    if fb_missing
                    else " without a passing playable candidate"
                )
                raise CandidateError(
                    f"development aborted: stuck in repeated blocked tool-call loop ({blocked_repeat_streak}x){extra}"
                )
            check_general(last_good_files)
            with Worker(last_good_files) as clean:
                clean.build()
            return last_good_files, {
                "submission": "aborted stuck repeat loop; fell back to last passing practice snapshot",
                "practices": practices,
            }
        cur_id = None
        try:
            files = candidate_source(dev, parent_files)
            cur_id = source_id(files)
            if cur_id in failed_versions:
                raise CandidateError("working tree failed practice")
            if cur_id in zero_action_versions:
                raise CandidateError("working tree performed no game actions in practice")
            cur_pracs = version_practices.get(cur_id) or []
            if cur_pracs:
                if _unrecovered_regressions(cur_pracs) or all(
                    not p["unlocked"] and p["seconds"] >= 120
                    and (p.get("time_matched_prog_drop") or p.get("beat_by_inc_drop"))
                    for p in cur_pracs
                ):
                    raise CandidateError("working tree regressed in practice")
                if all(_is_early_inconclusive_practice(p) for p in cur_pracs):
                    raise CandidateError(
                        "working tree only has early inconclusive practice(s) below incumbent's main milestones"
                    )
                missing_end = _is_unpromising_single_arena(cur_pracs, eval_arenas)
                if missing_end:
                    if cur_id in single_arena_refused_ids:
                        raise CandidateError(
                            f"working tree remained unpracticed on {missing_end} after single-arena submit refusal with 0 gain"
                        )
                    raise CandidateError(
                        f"working tree remained unpracticed on {missing_end} with 0 new milestones and no gain over incumbent"
                    )
            elif last_good_files is not None:
                raise CandidateError("working tree unverified in practice")
            elif regression_streak >= 2:
                raise CandidateError("working tree unverified after repeated practice regressions")
            elif regression_streak >= 1:
                raise CandidateError("working tree unverified after practice regression")
            note = "step limit reached; evaluating the last buildable working tree"
        except (ValueError, CandidateError) as error:
            fallback_blocked = False
            fb_id = None
            fb_missing = []
            if last_good_files is not None:
                fb_id = source_id(last_good_files)
                fb_pracs = version_practices.get(fb_id) or []
                fb_missing = _is_unpromising_single_arena(fb_pracs, eval_arenas)
                if fb_missing:
                    fallback_blocked = True
            if str(error).startswith("source unchanged") or last_good_files is None or fallback_blocked:
                if fallback_blocked and fb_id != cur_id and not str(error).startswith("source unchanged"):
                    raise CandidateError(
                        f"development budget finished: {error}; fallback snapshot {fb_id[:10]} also remained "
                        f"unpracticed on {fb_missing} with 0 new milestones and no gain over incumbent"
                    ) from error
                raise CandidateError(f"development budget finished: {error}") from error
            check_general(last_good_files)
            with Worker(last_good_files) as clean:
                clean.build()
            files = last_good_files
            note = "step limit reached; fell back to last passing practice snapshot"
        draft = {"submission": note, "practices": practices}
        if pending_submit_summary and source_id(files) == pending_submit_summary[0]:
            draft = {**pending_submit_summary[1], **draft}
        return files, draft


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


def _arena_progress_stats(incumbent, candidate):
    inc_by_a, cand_by_a = {}, {}
    for old, new in zip(incumbent, candidate):
        inc_by_a.setdefault(old["arena"], []).append(float(old.get("progress", 0.0)))
        cand_by_a.setdefault(new["arena"], []).append(float(new.get("progress", 0.0)))
    stats = {}
    for arena in sorted(set(inc_by_a) & set(cand_by_a)):
        iv, cv = inc_by_a[arena], cand_by_a[arena]
        stats[arena] = {
            "inc_mean": sum(iv) / len(iv),
            "cand_mean": sum(cv) / len(cv),
            "inc_spread": max(iv) - min(iv),
            "cand_spread": max(cv) - min(cv),
        }
    return stats


def _needs_confirmation(incumbent, candidate, scores):
    """Return a reason string when a progress-only win is noisy/marginal and needs paired confirmation."""
    inc_s, cand_s = scores
    if cand_s["wins"] != inc_s["wins"] or cand_s["losses"] != inc_s["losses"]:
        return None
    margin = round(cand_s["mean_progress"] - inc_s["mean_progress"], 3)
    stats = _arena_progress_stats(incumbent, candidate)
    reasons = []
    if margin < 0.75:
        reasons.append(f"small margin {margin:+.3f}")
    for arena, st in stats.items():
        if st["cand_mean"] < st["inc_mean"] - 0.1:
            reasons.append(f"arena {arena} regressed {st['cand_mean']:.3f} vs {st['inc_mean']:.3f}")
        if st["inc_spread"] >= 1.5:
            reasons.append(f"incumbent {arena} spread {st['inc_spread']:.3f}")
        elif st["cand_spread"] >= 1.5:
            reasons.append(f"candidate {arena} spread {st['cand_spread']:.3f}")
    return "; ".join(reasons) if reasons else None


def _severe_arena_regression(incumbent, candidate, scores):
    """Return description if candidate traded away an arena (>=0.5 drop) without a breakthrough (>=2.0 net)."""
    inc_s, cand_s = scores
    if cand_s["wins"] != inc_s["wins"] or cand_s["losses"] != inc_s["losses"]:
        return None
    net = cand_s["mean_progress"] - inc_s["mean_progress"]
    if net >= 2.0:
        return None
    for arena, st in _arena_progress_stats(incumbent, candidate).items():
        if st["cand_mean"] < st["inc_mean"] - 0.5:
            return f"arena {arena} regressed ({st['cand_mean']:.3f} vs {st['inc_mean']:.3f}, net {net:+.3f})"
    return None


EVAL_INFRA_RETRIES = 1
EVAL_INFRA_RETRY_DELAY = 2.0


def _play_with_infra_retry(files, alias, seconds, purpose, model, version, *,
                           abort=None, print_lock=None, retries=None):
    """Run one match, retrying transient infrastructure errors without retrying CandidateError."""
    max_attempts = 1 + (EVAL_INFRA_RETRIES if retries is None else max(0, retries))
    for attempt in range(1, max_attempts + 1):
        if abort is not None and abort.is_set():
            return None
        try:
            if abort is None:
                return play(files, alias, seconds, purpose, model)
            return play(files, alias, seconds, purpose, model, abort=abort)
        except CandidateError:
            if abort is not None:
                abort.set()
            raise
        except (LabError, TimeoutError, EOFError, OSError, subprocess.SubprocessError) as exc:
            if abort is not None and abort.is_set():
                raise
            if attempt >= max_attempts:
                raise
            msg = (f"  retrying {purpose} {alias} {version[:10]} "
                   f"(attempt {attempt + 1}/{max_attempts}) after infra error: {exc}")
            if print_lock is not None:
                with print_lock:
                    print(msg, flush=True)
            else:
                print(msg, flush=True)
            if EVAL_INFRA_RETRY_DELAY > 0:
                if abort is not None:
                    if abort.wait(EVAL_INFRA_RETRY_DELAY):
                        return None
                else:
                    time.sleep(EVAL_INFRA_RETRY_DELAY)


def _run_paired_matches(store, model, number, versions, arenas, seconds, repeats, purpose, jobs=1, repeat_offset=0):
    sources = (store.files(versions[0]), store.files(versions[1]))
    schedule = []
    for repeat in range(repeats):
        for index, alias in enumerate(arenas):
            slot = repeat * len(arenas) + index
            order = (0, 1) if (number + repeat_offset + repeat + index) % 2 == 0 else (1, 0)
            for side in order:
                schedule.append((slot, alias, side))
    total_slots = repeats * len(arenas)
    reports = [[None] * total_slots, [None] * total_slots]
    if jobs <= 1:
        for slot, alias, side in schedule:
            report = _play_with_infra_retry(sources[side], alias, seconds, purpose, model, versions[side])
            reports[side][slot] = report
            print(f"  {purpose} {alias} {versions[side][:10]}: {report['outcome']} "
                  f"progress={report['progress']} match={report['id']}", flush=True)
    else:
        abort = threading.Event()
        print_lock = threading.Lock()
        def run_one(item):
            slot, alias, side = item
            report = _play_with_infra_retry(
                sources[side], alias, seconds, purpose, model, versions[side],
                abort=abort, print_lock=print_lock,
            )
            if report is None:
                return None
            with print_lock:
                print(f"  {purpose} {alias} {versions[side][:10]}: {report['outcome']} "
                      f"progress={report['progress']} match={report['id']}", flush=True)
            return slot, side, report
        first_candidate_err = None
        first_other_err = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(schedule))) as pool:
            futures = [pool.submit(run_one, item) for item in schedule]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    res = fut.result()
                    if res is not None:
                        slot, side, report = res
                        reports[side][slot] = report
                except CandidateError as exc:
                    if first_candidate_err is None:
                        first_candidate_err = exc
                    abort.set()
                except BaseException as exc:
                    if first_other_err is None:
                        first_other_err = exc
                    abort.set()
        if first_candidate_err is not None:
            raise first_candidate_err
        if first_other_err is not None:
            raise first_other_err
    return reports[0], reports[1]


def compare(store, model, number, versions, arenas, seconds, repeats, purpose, jobs=1):
    inc_reports, cand_reports = _run_paired_matches(
        store, model, number, versions, arenas, seconds, repeats, purpose, jobs=jobs
    )
    verdict, summaries = comparison(inc_reports, cand_reports)
    return verdict, {"incumbent": summaries[0], "candidate": summaries[1],
                     "matches": [[r["id"] for r in inc_reports], [r["id"] for r in cand_reports]]}


def round_once(store, model, profile, max_steps, jobs=1, *, submission=None):
    number, parent = store.begin(profile)
    detail = {}
    before = (model.calls, model.input_tokens, model.output_tokens)
    def finish(status):
        detail["model"] = model.model
        detail["llm"] = dict(zip(("calls", "input_tokens", "output_tokens"),
                                  (a-b for a,b in zip((model.calls,model.input_tokens,model.output_tokens), before))))
        store.finish(number, status, detail)
        prune_matches()
        print(f"round {number}: {status} | {detail.get('reason', '')}", flush=True)
        return status
    print(f"round {number} ({profile}), parent {parent}", flush=True)
    try:
        if submission is None:
            past = store.history(profile, 3)
            if not any(r["id"] != number and r["detail"].get("training") for r in past):
                # A fresh starting observation. The agent chooses subsequent practice and its own subgoals.
                report = play(store.files(parent), "A", 18, "initial-practice", model)
                detail["reference"] = report["id"]
                context = brief(report)
            else:
                context = "Use the previous results or request a fresh practice match."
            files, draft = develop(store, model, number, profile, parent, context, max_steps)
        else:
            files, draft = submission
            check_general(files)
            if not _has_meaningful_change(files, store.files(parent)):
                raise CandidateError("source unchanged")
        detail.update(draft)
        candidate = store.version(files)
        store.stage(number, candidate, detail)
        arenas, seconds, repeats = PROFILES[profile]
        inc_reports, cand_reports = _run_paired_matches(
            store, model, number, (parent, candidate), arenas, seconds, repeats, "comparison", jobs=jobs
        )
        improvement, scores = comparison(inc_reports, cand_reports)
        detail["training"] = {
            "incumbent": scores[0], "candidate": scores[1],
            "matches": [[r["id"] for r in inc_reports], [r["id"] for r in cand_reports]],
        }
        if improvement <= 0:
            detail["reason"] = "Candidate did not improve the matched comparison"
            return finish("rejected")
        if profile == "standard" and repeats >= 2:
            confirm_reason = _needs_confirmation(inc_reports, cand_reports, scores)
            if confirm_reason is not None:
                print(f"  confirming comparison ({confirm_reason}): running {repeats} extra paired repeats", flush=True)
                inc2, cand2 = _run_paired_matches(
                    store, model, number, (parent, candidate), arenas, seconds, repeats, "comparison",
                    jobs=jobs, repeat_offset=repeats,
                )
                verdict2, _ = comparison(inc2, cand2)
                all_inc = inc_reports + inc2
                all_cand = cand_reports + cand2
                improvement, scores = comparison(all_inc, all_cand)
                detail["training"] = {
                    "incumbent": scores[0], "candidate": scores[1],
                    "matches": [[r["id"] for r in all_inc], [r["id"] for r in all_cand]],
                    "confirmation_reason": confirm_reason,
                    "confirmed": verdict2 > 0 and improvement > 0,
                }
                if verdict2 <= 0 or improvement <= 0:
                    detail["reason"] = f"Candidate did not hold improvement in paired confirmation ({confirm_reason})"
                    return finish("rejected")
                inc_reports, cand_reports = all_inc, all_cand
            severe_reg = _severe_arena_regression(inc_reports, cand_reports, scores)
            if severe_reg is not None:
                detail["reason"] = f"Candidate regressed on an evaluation arena ({severe_reg})"
                return finish("rejected")
        if profile == "standard":
            validation, detail["validation"] = compare(store, model, number, (parent, candidate),
                                                        ("V",), seconds, repeats, "validation", jobs=jobs)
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
