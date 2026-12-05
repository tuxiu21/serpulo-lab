"""The controller owns the stock server console. The player receives only network observations."""
import contextlib
import json
import re
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone

from .common import ACTIONS, ARENA, DATA, JAR_SHA, MAPS, READS, CandidateError, LabError
from .sandbox import Channel, Worker, docker_name, isolation, remove, source_id

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class CandidateMatchError(CandidateError):
    def __init__(self, match_id, cause):
        super().__init__(str(cause))
        self.match_id = match_id


def json_line(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def bounded_record(request, reply, timestamp):
    entry = {"t": round(timestamp, 2), "request": request, "reply": reply}
    line = json_line(entry)
    if len(line) > 9000:
        line = json_line({"t": entry["t"], "op": request["op"][:64], "truncated": True, "prefix": line[:8000]})
    return line
# Read-only server instrumentation. The candidate never receives this console or its responses.
SAMPLE = """
(function(){
 var own=Vars.state.rules.defaultTeam, enemy=Vars.state.rules.waveTeam;
 function hp(t){var cores=t.cores(), value=0; for(var i=0;i<cores.size;i++) value+=cores.get(i).health; return Math.round(value);}
 function blocks(b){return own.data().getBuildings(b).size;}
 var units=0, heavy=0, admins=0;
 Groups.player.each(cons(p=>{if(p.admin) admins++;}));
 Groups.unit.each(cons(u=>{if(u.team==own && !u.spawnedByCore){units++; if(u.type==UnitTypes.mace||u.type==UnitTypes.horizon) heavy++;}}));
 return JSON.stringify({team:Number(own.id), players:Groups.player.size(), admins:admins,
 strict:Vars.netServer.admins.isStrict(), attack:Vars.state.rules.attackMode, wave:Vars.state.wave,
 own_hp:hp(own), enemy_hp:hp(enemy), copper:own.items().get(Items.copper), lead:own.items().get(Items.lead),
 silicon:own.items().get(Items.silicon), drills:blocks(Blocks.mechanicalDrill)+blocks(Blocks.pneumaticDrill),
 smelters:blocks(Blocks.siliconSmelter), factories:blocks(Blocks.groundFactory)+blocks(Blocks.airFactory),
 units:units, heavy:heavy});
})()
""".replace("\n", " ")


class Arena:
    def __init__(self, alias, directory):
        self.asset, self.title = MAPS[alias]
        self.directory = directory
        self.name = docker_name("arena")
        self.marker = "SERPULO_" + uuid.uuid4().hex[:12]
        self.winner = None
        self.stack = contextlib.ExitStack()

    def __enter__(self):
        try:
            log = self.stack.enter_context((self.directory / "server.log").open("w"))
            self.stack.callback(remove, self.name)
            self.server = Channel(["docker", "run", "-i", *isolation(self.name, "1280m", "2"),
                                   "--tmpfs", "/match:rw,exec,nosuid,nodev,size=192m,uid=10001,gid=10001,mode=0700",
                                   ARENA, self.asset], log)
            self.stack.callback(self.server.close)
            self.server.until(lambda s: "Server loaded" in s, 35)
            for setting in ("socketInput false", "strict true", "autoPause true", "roundExtraTime 600"):
                self.server.send("config " + setting)
            self.server.send(f'js Events.on(GameOverEvent,cons(e=>print("{self.marker}WIN "+e.winner.id))); "{self.marker}READY"')
            self.server.until(lambda s: self.marker+"READY" in s, 12)
            self.server.send(f"host {self.title} attack")
            self.server.until(lambda s: "Opened a server" in s, 20)
            log = self.stack.enter_context((self.directory / "client.log").open("w"))
            self.bridge = Channel(["docker", "exec", "-i", "-w", "/match/client", self.name,
                                   "java", "-Xms32m", "-Xmx320m", "-XX:ActiveProcessorCount=2",
                                   "-Duser.home=/match/client", "-cp", "/opt/serpulo/client:/opt/serpulo/server.jar",
                                   "lab.PlayerClient"], log)
            self.stack.callback(self.bridge.close)
            end = time.monotonic() + 30
            while time.monotonic() < end:
                status = self.call({"op": "status"})
                if status["disconnected"]:
                    raise LabError("network player disconnected during startup")
                if status["connected"] and not self.call({"op": "self"}).get("dead", True):
                    break
                time.sleep(.2)
            else:
                raise LabError("ordinary player did not spawn")
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def call(self, request):
        self.bridge.send(json.dumps(request, separators=(",", ":")))
        line = self.bridge.until(lambda s: s.startswith("PLAYER "), 10)
        return json.loads(line[len("PLAYER "):])

    def sample(self):
        self.server.send(f'js "{self.marker}DATA "+{SAMPLE}')
        end = time.monotonic() + 6
        while time.monotonic() < end:
            line = self.server.line(end - time.monotonic())
            if line is None:
                break
            line = ANSI.sub("", line)
            if self.marker+"WIN " in line:
                self.winner = int(line.split(self.marker+"WIN ", 1)[1].strip())
            if self.marker+"DATA " in line:
                return json.loads(line.split(self.marker+"DATA ", 1)[1])
            if "Exception" in line or "Error:" in line:
                raise LabError("server observation failed: " + line[-340:])
        raise LabError("server observation timed out")


def summarize(samples, outcome):
    initial, final = samples[0], samples[-1]
    def gain(name):
        return max(0, max(s[name] for s in samples) - initial[name])
    damage = max(0, initial["enemy_hp"] - min(s["enemy_hp"] for s in samples)) / max(1, initial["enemy_hp"])
    milestones = {k: gain(k) for k in ("drills", "smelters", "factories", "units", "heavy", "silicon", "lead", "copper")}
    # Score bounded milestones once. Repeatedly building or issuing orders cannot farm points.
    progress = round(100 * damage + 5 * (gain("heavy") > 0) + 3 * (gain("units") > 0)
                     + 2 * (gain("factories") > 0) + (gain("smelters") > 0)
                     + (gain("drills") > 0) + 0.5 * (gain("silicon") > 0), 3)
    return {"outcome": outcome, "enemy_core_damage": round(damage, 4), "progress": progress,
            "gains": milestones, "wave": final["wave"]}


def play(files, alias, seconds, purpose, model=None):
    match_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    directory = DATA / "matches" / match_id
    directory.mkdir(parents=True)
    live = DATA / "live.json"
    staging = DATA / "live.tmp"
    metadata = {"id": match_id, "arena": alias, "purpose": purpose, "seconds": seconds,
                "version": source_id(files), "server_sha256": JAR_SHA,
                "model": model.model if model else None, "source": "stock-server", "strict": True, "speed": 1}
    errors, calls = Counter(), Counter()
    samples = []
    observations = deque(maxlen=40)
    recent_actions = deque(maxlen=60)
    trace_size = 0
    overflow_actions = 0
    last_observed = {}
    latest_op = None
    latest_action = None
    def publish(phase):
        record = {**metadata, "phase": phase, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "latest_op": latest_op, "latest_action": latest_action, "requests": sum(calls.values())}
        if samples:
            record.update({key: samples[-1][key] for key in ("t", "players", "wave", "own_hp", "enemy_hp")})
        staging.write_text(json_line(record))
        staging.replace(live)

    try:
        publish("starting")
        with Worker(files) as worker, contextlib.ExitStack() as stack:
            worker.build()
            arena = stack.enter_context(Arena(alias, directory))
            initial = arena.sample()
            if initial["players"] != 1 or initial["own_hp"] <= 0 or initial["enemy_hp"] <= 0:
                raise LabError("arena must start with one player and two opposing live teams")
            if initial["admins"] != 0 or not initial["strict"] or not initial["attack"]:
                raise LabError("arena requires an ordinary player in a strict attack game")
            trace = stack.enter_context((directory / "trace.jsonl").open("w", buffering=1))
            stderr = stack.enter_context((directory / "player.log").open("wb"))
            player = Channel(worker.command(["python3", "-u", "player.py"]), stderr=stderr)
            stack.callback(player.close)
            start = time.monotonic()
            end = start + seconds
            next_sample = start + 2
            samples.append(dict(t=0.0, **initial))
            publish("playing")
            outcome = "timeout"
            last_request = start
            while True:
                now = time.monotonic()
                if now >= next_sample or now >= end:
                    snap = arena.sample()
                    samples.append(dict(t=round(time.monotonic()-start, 2), **snap))
                    publish("playing")
                    if arena.winner is not None:
                        outcome = "win" if arena.winner == initial["team"] else "loss"
                        break
                    if snap["players"] != 1:
                        raise LabError("ordinary player disconnected before a server verdict")
                    if now >= end:
                        break
                    next_sample = now + 2
                try:
                    line = player.line(max(0, min(next_sample, end) - time.monotonic()))
                    if line is None:
                        continue
                    q = json.loads(line)
                    if not isinstance(q, dict) or not isinstance(q.get("op"), str):
                        raise ValueError("expected an object with op")
                except (EOFError, ValueError) as exc:
                    raise CandidateError(f"player protocol failed: {exc}") from exc

                op = q["op"]
                latest_op = op[:64]
                calls[op[:64]] += 1
                if op == "reason" and model is not None:
                    # Text only. Neither credentials nor training tools enter the worker.
                    text = str(q.get("prompt", ""))[:18000]
                    if not text or calls[op] > 12 or end - time.monotonic() < 3:
                        reply = {"error": "no live inference budget left for this match"}
                    else:
                        try:
                            reply = {"text": model.chat([{"role": "user", "content": text}],
                                                        max_tokens=650, timeout=min(18, end-time.monotonic()))}
                        except LabError as error:
                            reply = {"error": str(error)[:300]}
                elif op in READS or op in ACTIONS:
                    reply = arena.call(q)
                else:
                    reply = {"error": "unavailable operation"}
                if isinstance(reply, dict) and "error" in reply:
                    errors[str(reply["error"])[:140]] += 1
                if op in ACTIONS:
                    latest_action = op
                    line = bounded_record(q, reply, time.monotonic()-start) + "\n"
                    if trace_size < 2_000_000:
                        trace.write(line)
                        trace_size += len(line.encode())
                    else:
                        overflow_actions += 1
                        recent_actions.append(line)
                if op in READS and now - last_observed.get(op, -10) >= .5:
                    observations.append(bounded_record(q, reply, now-start))
                    last_observed[op] = now
                try:
                    player.send(json.dumps(reply, separators=(",", ":"), allow_nan=False))
                except (EOFError, TimeoutError) as exc:
                    raise CandidateError("player stopped receiving observations") from exc
                # Limit the request stream to ordinary client update frequency.
                time.sleep(max(0, 0.03 - (time.monotonic() - last_request)))
                last_request = time.monotonic()
            if not (calls.keys() & (READS | ACTIONS)):
                raise CandidateError("player made no game observations or actions")
            report = {**metadata, **summarize(samples, outcome), "duration": samples[-1]["t"],
                      "requests": dict(calls), "action_errors": errors.most_common(5)}
    except (Exception, KeyboardInterrupt) as exc:
        report = {**metadata, "outcome": "invalid" if isinstance(exc, CandidateError) else "interrupted",
                  "error": str(exc)[:1600]}
        (directory / "result.json").write_text(json.dumps(report, indent=2))
        if isinstance(exc, CandidateError):
            raise CandidateMatchError(match_id, exc) from exc
        raise
    finally:
        live.unlink(missing_ok=True)
        staging.unlink(missing_ok=True)
        if recent_actions:
            with (directory / "trace.jsonl").open("a") as trace:
                trace.write(json_line({"omitted_actions": overflow_actions - len(recent_actions)}) + "\n")
                trace.writelines(recent_actions)
        (directory / "observations.jsonl").write_text("".join(line + "\n" for line in observations))
        (directory / "samples.json").write_text(json.dumps(samples, separators=(",", ":")))
    (directory / "result.json").write_text(json.dumps(report, indent=2))
    return report
