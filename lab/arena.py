"""The controller owns the stock server console. The player receives only network observations."""
import contextlib
import concurrent.futures
import json
import math
import re
import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone

from .common import ACTIONS, ARENA, DATA, JAR_SHA, MAPS, READS, CandidateError, LabError
from .events import Events, compact as json_line
from .sandbox import DEBUG_OWNER, OWNER, Channel, Worker, docker_name, isolation, publish_game, remove, source_id

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
KICK_RE = re.compile(r"Kicking connection .*?;\s*Reason:\s*(.+)")
VANILLA_TEAMS = frozenset({"derelict", "sharded", "crux", "malis", "green", "blue", "neoplastic"})
_TEAM_NUM_RE = re.compile(r"^team#(\d+)$")
_LIVE_LOCK = threading.Lock()
_ARENA_START_LOCK = threading.Lock()
_LIVE_MATCHES = {}
PRUNE_LOGS = ("events.jsonl", "trace.jsonl", "observations.jsonl", "client.log", "server.log", "player.log")


def _valid_team_filter(team):
    if not isinstance(team, str):
        return False
    if team in VANILLA_TEAMS:
        return True
    match = _TEAM_NUM_RE.match(team)
    return bool(match and 0 <= int(match.group(1)) <= 255)


class CandidateMatchError(CandidateError):
    def __init__(self, match_id, cause):
        super().__init__(str(cause))
        self.match_id = match_id


def bounded_record(request, reply, timestamp, limit=9000):
    entry = {"t": round(timestamp, 2), "request": request, "reply": reply}
    line = json_line(entry)
    if len(line) > limit:
        op = request["op"][:64]
        req_summary = {
            k: v for k, v in request.items()
            if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 64
        }
        req_summary["op"] = op
        prefix_len = max(1000, limit - 1000)
        line = json_line({"t": entry["t"], "op": op, "request": req_summary, "truncated": True, "prefix": line[:prefix_len]})
    return line


OBS_INTERVAL = {"self": 2.0}
OBS_MAX_RECENT = {"area": 3, "packets": 2, "world": 2, "self": 16, "building": 32, "units": 16}
OBS_CHECKPOINT_INTERVAL = {"self": 20.0, "units": 30.0, "buildings": 45.0, "building": 60.0}
OBS_MAX_CHECKPOINTS = {"building": 64}


class ObservationBuffer:
    """Per-op bounded observation log so frequent `self` polls cannot evict `area`/`building`/`units` reads."""
    def __init__(self):
        self._seq = 0
        self._first = {}
        self._checkpoints = {}
        self._last_checkpoint = {}
        self._recent = {}
        self._last_seen = {}
        self._seen_counts = {}

    @staticmethod
    def _throttle_key(q):
        op = q["op"]
        if op in ("building", "sense", "canBuild"):
            return (op, q.get("x"), q.get("y"), q.get("id"))
        if op == "block":
            return (op, q.get("name"))
        if op in ("units", "buildings"):
            return (op, q.get("team"), q.get("block"))
        return op

    def record(self, q, reply, now, elapsed, limit=96_000):
        op = q["op"]
        key = self._throttle_key(q)
        interval = OBS_INTERVAL.get(op, 0.5)
        if now - self._last_seen.get(key, -1e9) < interval:
            return False
        self._last_seen[key] = now
        seen_count = self._seen_counts.get(key, 0) + 1
        self._seen_counts[key] = seen_count
        self._seq += 1
        item = (self._seq, bounded_record(q, reply, elapsed, limit=limit))
        first_key = (op, q.get("team")) if op in ("units", "buildings") and len(self._first) < 64 else op
        self._first.setdefault(first_key, item)
        cp_interval = OBS_CHECKPOINT_INTERVAL.get(op)
        if cp_interval is not None and elapsed >= cp_interval and (op != "building" or seen_count >= 2):
            if op == "building":
                cp_key = key
            elif op in ("units", "buildings"):
                cp_key = (op, q.get("team"))
            else:
                cp_key = op
            if elapsed - self._last_checkpoint.get(cp_key, 0.0) >= cp_interval:
                self._last_checkpoint[cp_key] = elapsed
                cp_bucket = self._checkpoints.get(op)
                if cp_bucket is None:
                    max_cp = OBS_MAX_CHECKPOINTS.get(op)
                    cp_bucket = deque(maxlen=max_cp) if max_cp is not None else []
                    self._checkpoints[op] = cp_bucket
                cp_bucket.append(item)
        bucket = self._recent.get(op)
        if bucket is None:
            bucket = deque(maxlen=OBS_MAX_RECENT.get(op, 8))
            self._recent[op] = bucket
        bucket.append(item)
        return True

    def lines(self):
        merged = dict(self._first.values())
        for bucket in self._checkpoints.values():
            for seq, line in bucket:
                merged[seq] = line
        for bucket in self._recent.values():
            for seq, line in bucket:
                merged[seq] = line
        return [merged[seq] for seq in sorted(merged)]
# Read-only server instrumentation. The candidate never receives this console or its responses.
SAMPLE = """
(function(){
 var own=Vars.state.rules.defaultTeam, enemy=Vars.state.rules.waveTeam;
 function hp(t){var cores=t.cores(), value=0; for(var i=0;i<cores.size;i++) value+=cores.get(i).health; return Math.round(value);}
 var blds=own.data().buildings, drills=0, smelters=0, factories=0, reconstructors=0, powerGen=0, totalPowerGen=0;
 var initIds=(typeof __serpuloInitGenIds!=="undefined")?__serpuloInitGenIds:{};
 var initPos=(typeof __serpuloInitGenPos!=="undefined")?__serpuloInitGenPos:{};
 for(var i=0;i<blds.size;i++){
  var b=blds.get(i), blk=b.block;
  if(blk instanceof Packages.mindustry.world.blocks.production.Drill) drills++;
  if(blk==Blocks.siliconSmelter||blk==Blocks.siliconCrucible) smelters++;
  if(blk instanceof Packages.mindustry.world.blocks.units.UnitFactory) factories++;
  if(blk instanceof Packages.mindustry.world.blocks.units.Reconstructor){factories++; reconstructors++;}
  var prod=b.getPowerProduction()*60;
  if(prod>0){
   totalPowerGen+=prod;
   if(!initIds[b.id] && !initPos[b.pos()]) powerGen+=prod;
  }
 }
 var eb=enemy.data().buildings, enemyBaseHp=0;
 for(var i=0;i<eb.size;i++){
  var e=eb.get(i);
  if(!(e.block instanceof Packages.mindustry.world.blocks.storage.CoreBlock)) enemyBaseHp+=e.health;
 }
 var units=0, heavy=0, admins=0;
 Groups.player.each(cons(p=>{if(p.admin) admins++;}));
 Groups.unit.each(cons(u=>{
  if(u.team==own && !u.spawnedByCore){
   units++;
   if(u.type!=UnitTypes.dagger&&u.type!=UnitTypes.crawler&&u.type!=UnitTypes.nova&&u.type!=UnitTypes.flare&&u.type!=UnitTypes.mono&&u.type!=UnitTypes.risso) heavy++;
  }
 }));
 return JSON.stringify({team:Number(own.id), players:Groups.player.size(), admins:admins,
 strict:Vars.netServer.admins.isStrict(), attack:Vars.state.rules.attackMode, infinite:Vars.state.rules.infiniteResources, wave:Vars.state.wave,
 own_hp:hp(own), enemy_hp:hp(enemy), enemy_base_hp:Math.round(enemyBaseHp),
 copper:own.items().get(Items.copper), lead:own.items().get(Items.lead),
 graphite:own.items().get(Items.graphite), silicon:own.items().get(Items.silicon),
 titanium:own.items().get(Items.titanium), power_gen:powerGen>0?Math.max(1,Math.round(powerGen)):0,
 total_power_gen:Math.round(totalPowerGen),
 drills:drills, smelters:smelters, factories:factories, reconstructors:reconstructors,
 units:units, heavy:heavy});
})()
""".replace("\n", " ")


class Arena:
    def __init__(self, alias, directory, *, interactive_port=None, interactive_bind="127.0.0.1",
                 mode="attack"):
        if mode not in ("attack", "sandbox"):
            raise ValueError("unknown game mode")
        self.mode = mode
        self.asset, self.title = MAPS[alias]
        self.directory = directory
        self.name = docker_name("arena")
        self.marker = "SERPULO_" + uuid.uuid4().hex[:12]
        self.winner = None
        self.kick_reason = None
        self.stack = contextlib.ExitStack()
        self.port = interactive_port
        self.bind = interactive_bind
        self.bridge_lock = threading.RLock()
        self._sample_ready = False
        self._sample_seq = 0

    def __enter__(self):
        try:
            log = self.stack.enter_context((self.directory / "server.log").open("w"))
            self.stack.callback(remove, self.name)
            options = isolation(self.name, "1280m", "2", network="bridge" if self.port else "none",
                                owner=DEBUG_OWNER if self.port else OWNER)
            if self.port:
                options += publish_game(self.port, self.bind)
            self.server = Channel(["docker", "run", "-i", *options,
                                   "--tmpfs", "/match:rw,exec,nosuid,nodev,size=192m,uid=10001,gid=10001,mode=0700",
                                   ARENA, self.asset], log)
            self.stack.callback(self.server.close)
            self.server.until(lambda s: "Server loaded" in s, 60)
            for setting in ("socketInput false", "strict true", "autoPause true", "roundExtraTime 600"):
                self.server.send("config " + setting)
            if self.port:
                self.server.send("config name Serpulo Lab | Interactive")
            self.server.send(f'js Events.on(GameOverEvent,cons(e=>print("{self.marker}WIN "+e.winner.id))); "{self.marker}READY"')
            self.server.until(lambda s: self.marker+"READY" in s, 20)
            self.server.send(f"host {self.title} {self.mode}")
            self.server.until(lambda s: "Opened a server" in s, 30)
            self.server.send(
                'js __serpuloInitGenIds={}; __serpuloInitGenPos={}; '
                '(function(){var blds=Vars.state.rules.defaultTeam.data().buildings; '
                'for(var i=0;i<blds.size;i++){var b=blds.get(i); '
                'if(b.block instanceof Packages.mindustry.world.blocks.power.PowerGenerator||b.getPowerProduction()>0){'
                '__serpuloInitGenIds[b.id]=1; __serpuloInitGenPos[b.pos()]=1;}} '
                f'return "{self.marker}INIT";}})()'
            )
            self.server.until(lambda s: self.marker+"INIT" in s, 20)
            self.server.send(
                'js Vars.mods.getScripts().context.setOptimizationLevel(-1); '
                f'__serpuloSample=function(seq){{return "{self.marker}DATA#"+seq+" "+{SAMPLE};}}; '
                f'"{self.marker}SDEF"'
            )
            self.server.until(lambda s: self.marker+"SDEF" in s, 20)
            self._sample_ready = True
            self.client_stack = self.stack.enter_context(contextlib.ExitStack())
            self.join_player()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def join_player(self):
        """Attach an ordinary client to the running game, preserving the server and its players."""
        with self.bridge_lock:
            self.kick_reason = None
            self.client_stack.close()
            log = self.client_stack.enter_context((self.directory / "client.log").open("a"))
            self.bridge = Channel(["docker", "exec", "-i", "-w", "/match/client", self.name,
                                   "java", "-Xms32m", "-Xmx320m", "-XX:ActiveProcessorCount=2",
                                   "-Duser.home=/match/client", "-cp", "/opt/serpulo/client:/opt/serpulo/server.jar",
                                   "lab.PlayerClient"], log)
            self.client_stack.callback(self.bridge.close)
            end = time.monotonic() + 60
            while time.monotonic() < end:
                status = self.call({"op": "status"}, timeout=max(1.0, end - time.monotonic()))
                if status["disconnected"]:
                    raise LabError("network player disconnected during startup")
                if status["connected"]:
                    if not self.call({"op": "self"}, timeout=max(1.0, end - time.monotonic())).get("dead", True):
                        break
                time.sleep(.2)
            else:
                raise LabError("ordinary player did not spawn")

    def call(self, request, timeout=12):
        with self.bridge_lock:
            self.bridge.send(json.dumps(request, separators=(",", ":")), timeout=max(5, timeout))
            line = self.bridge.until(lambda s: s.startswith("PLAYER "), timeout)
        return json.loads(line[len("PLAYER "):])

    def _inspect_server_line(self, line):
        line = ANSI.sub("", line)
        if self.marker+"WIN " in line:
            self.winner = int(line.split(self.marker+"WIN ", 1)[1].strip())
        match = KICK_RE.search(line)
        if match:
            self.kick_reason = match.group(1).strip()
        return line

    def drain_kick(self, timeout=0.05):
        """Peek immediately available server console lines for a kick reason without blocking."""
        server = getattr(self, "server", None)
        if server is None:
            return self.kick_reason
        end = time.monotonic() + timeout
        for _ in range(32):
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            try:
                line = server.line(remaining)
            except (EOFError, OSError, ValueError):
                break
            if line is None:
                break
            self._inspect_server_line(line)
            if self.kick_reason:
                break
        return self.kick_reason

    def sample(self, timeout=20, retries=1):
        self._sample_seq += 1
        seq = self._sample_seq
        if self._sample_ready:
            tag = f"{self.marker}DATA#{seq} "
            cmd = f"js __serpuloSample({seq})"
            attempts = max(1, 1 + retries)
        else:
            tag = f"{self.marker}DATA "
            cmd = f'js "{self.marker}DATA "+{SAMPLE}'
            attempts = 1
        for _ in range(attempts):
            self.server.send(cmd)
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                line = self.server.line(end - time.monotonic())
                if line is None:
                    break
                line = self._inspect_server_line(line)
                if tag in line:
                    return json.loads(line.split(tag, 1)[1])
                if "Exception" in line or "Error:" in line:
                    raise LabError("server observation failed: " + line[-340:])
        raise LabError("server observation timed out")


def summarize(samples, outcome):
    initial, final = samples[0], samples[-1]
    def gain(name):
        base = initial.get(name, 0)
        return max(0, max(s.get(name, base) for s in samples) - base)
    damage = max(0, initial["enemy_hp"] - min(s["enemy_hp"] for s in samples)) / max(1, initial["enemy_hp"])
    base_init = initial.get("enemy_base_hp", 0)
    base_damage = (max(0, base_init - min(s.get("enemy_base_hp", base_init) for s in samples)) / base_init) if base_init > 0 else 0.0
    milestones = {k: gain(k) for k in ("drills", "smelters", "factories", "reconstructors", "power_gen",
                                       "units", "heavy", "silicon", "graphite", "titanium", "lead", "copper")}
    # Bounded, anti-gaming gradient: core damage (0..100) + enemy structure damage (0..25)
    # dominate army strength (0..14), which dominates real economy/power/infrastructure (0..4.5).
    unit_score = (3.0 if milestones["units"] > 0 else 0.0) + 3.0 * min(1.0, math.log1p(milestones["units"]) / math.log1p(12))
    heavy_score = (5.0 if milestones["heavy"] > 0 else 0.0) + 3.0 * min(1.0, math.log1p(milestones["heavy"]) / math.log1p(6))
    econ_score = (1.0 * (milestones["factories"] > 0) + 0.5 * (milestones["smelters"] > 0)
                  + 0.5 * (milestones["drills"] > 0) + 1.0 * (milestones["power_gen"] > 0)
                  + 1.0 * (milestones["silicon"] > 0) + 0.5 * (milestones["graphite"] > 0))
    progress = round(100.0 * damage + 25.0 * base_damage + unit_score + heavy_score + econ_score, 3)
    return {"outcome": outcome, "enemy_core_damage": round(damage, 4),
            "enemy_base_damage": round(base_damage, 4), "progress": progress,
            "gains": milestones, "wave": final["wave"]}


def prune_matches(keep=200):
    root = DATA / "matches"
    if not root.is_dir():
        return 0
    dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)
    pruned = 0
    for directory in dirs[keep:]:
        for name in PRUNE_LOGS:
            path = directory / name
            if path.is_file():
                try:
                    path.unlink()
                    pruned += 1
                except OSError:
                    pass
    return pruned


def _write_live(data_dir):
    live = data_dir / "live.json"
    active = [rec for (root, _), rec in _LIVE_MATCHES.items() if root == data_dir]
    if not active:
        live.unlink(missing_ok=True)
        return
    primary = dict(active[0])
    if len(active) > 1:
        primary["active_matches"] = [
            {k: m[k] for k in ("id", "arena", "purpose", "phase", "t", "seconds", "wave", "requests") if k in m}
            for m in active
        ]
    staging = data_dir / f"live.{threading.get_ident()}.tmp"
    staging.write_text(json_line(primary))
    staging.replace(live)


@contextlib.contextmanager
def built_player(files, owner=OWNER):
    with Worker(files, owner=owner) as worker:
        worker.build()
        yield worker


class PlayerBroker:
    """The same player permissions, inference budget and evidence for every policy run."""
    def __init__(self, arena, events, model=None):
        self.arena, self.events, self.model = arena, events, model
        self.calls, self.errors = Counter(), Counter()
        self.accepted_actions = 0
        self.latest_op = self.latest_action = None
        self.decision = None
        self.pending = None
        self.pool = None
        self.remaining_tokens = 8192
        self.remaining_chars = 216000

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)

    def _reason(self, q, deadline):
        if q["op"] == "reason_poll":
            if self.pending is None:
                return {"error": "no pending inference"}
            if not self.pending.done():
                return {"pending": True}
            pending, self.pending = self.pending, None
            return pending.result()
        prompt = q.get("prompt")
        remaining = deadline - time.monotonic()
        limit = q.get("max_tokens", 650)
        effort = q.get("effort", getattr(self.model, "player_effort", None))
        if effort not in (None, "none", "low", "high", "max"):
            return {"error": "invalid effort"}
        if not isinstance(prompt, str) or not 0 < len(prompt) <= 18000:
            return {"error": "prompt must contain 1..18000 characters"}
        if type(limit) is not int or not 64 <= limit <= 2048:
            return {"error": "max_tokens must be 64..2048"}
        if self.pending is not None:
            return {"error": "collect pending inference with reason_poll first"}
        if limit > self.remaining_tokens or len(prompt) > self.remaining_chars or remaining < 3:
            return {"error": "no live inference budget left for this match",
                    "remaining_tokens": self.remaining_tokens, "remaining_chars": self.remaining_chars}
        self.remaining_tokens -= limit
        self.remaining_chars -= len(prompt)
        self.events.add("player", "请求模型判断", tool=q["op"])

        def infer():
            try:
                options = {"reasoning_effort": effort} if effort else {}
                text = self.model.chat([{"role": "user", "content": prompt}], max_tokens=limit,
                                       timeout=min(18, remaining), **options)
                return {"text": text} if text else {"error": "empty model response"}
            except LabError as exc:
                return {"error": str(exc)[:300]}

        if q["op"] == "reason":
            return infer()
        if not self.pool:
            self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.pending = self.pool.submit(infer)
        return {"pending": True, "remaining_tokens": self.remaining_tokens}

    def request(self, q, deadline=float("inf")):
        op = q["op"]
        self.latest_op = op[:64]
        self.calls[self.latest_op] += 1
        if op == "decision":
            summary = q.get("summary")
            if isinstance(summary, str) and summary.strip():
                self.decision = summary.strip()[:600]
                reply = {"accepted": True}
            else:
                reply = {"error": "summary required"}
        elif op in ("reason", "reason_start", "reason_poll") and self.model:
            reply = self._reason(q, deadline)
        elif op in READS or op in ACTIONS:
            if op in ("units", "buildings") and "team" in q and q["team"] is not None:
                team = q["team"]
                if not isinstance(team, str) or (team == "" and op == "units") or (team != "" and not _valid_team_filter(team)):
                    reply = {
                        "error": (
                            f"invalid team filter {team!r}: use exact Mindustry team name "
                            "(e.g. self()['team']) or omit team and filter row['team'] != self()['team']"
                        )
                    }
                else:
                    reply = self.arena.call(q)
            else:
                reply = self.arena.call(q)
        else:
            reply = {"error": "unavailable operation"}
        if isinstance(reply, dict) and "error" in reply:
            self.errors[str(reply["error"])[:140]] += 1
        elif op in ACTIONS:
            self.accepted_actions += 1
        if op in ACTIONS:
            self.latest_action = op
        self.events.game(q, reply)
        return reply


class Policy:
    """Drive the sandbox entrypoint via its ordinary SDK stdin/stdout protocol."""
    def __init__(self, worker, broker, stderr):
        self.broker = broker
        self.channel = Channel(worker.command(["python3", "-u", "player.py"]), stderr=stderr)
        self.last_request = time.monotonic()

    def close(self):
        self.channel.close()

    def step(self, wait, deadline):
        try:
            line = self.channel.line(max(0, wait))
            if line is None:
                return None
            q = json.loads(line)
            if not isinstance(q, dict) or not isinstance(q.get("op"), str):
                raise ValueError("expected an object with op")
        except (EOFError, ValueError) as exc:
            raise CandidateError(f"player protocol failed: {exc}") from exc
        reply = self.broker.request(q, deadline)
        try:
            self.channel.send(json_line(reply))
        except (EOFError, TimeoutError) as exc:
            raise CandidateError("player stopped receiving observations") from exc
        time.sleep(max(0, 0.03 - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        return q, reply


def play(files, alias, seconds, purpose, model=None, abort=None):
    data_dir = DATA
    match_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    directory = data_dir / "matches" / match_id
    directory.mkdir(parents=True)
    metadata = {"id": match_id, "arena": alias, "purpose": purpose, "seconds": seconds,
                "version": source_id(files), "server_sha256": JAR_SHA,
                "model": model.model if model else None, "source": "stock-server", "strict": True, "speed": 1}
    broker = None
    arena = None
    samples = []
    observations = ObservationBuffer()
    recent_actions = deque(maxlen=60)
    trace_size = 0
    overflow_actions = 0
    def publish(phase):
        record = {**metadata, "phase": phase, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "latest_op": broker.latest_op if broker else None, "latest_action": broker.latest_action if broker else None,
                  "requests": sum(broker.calls.values()) if broker else 0}
        if arena:
            record["mirror_source"] = arena.name
        if broker and broker.decision:
            record["decision"] = broker.decision
        if samples:
            record.update({key: samples[-1][key] for key in ("t", "players", "wave", "own_hp", "enemy_hp")})
        with _LIVE_LOCK:
            _LIVE_MATCHES[(data_dir, match_id)] = record
            _write_live(data_dir)

    try:
        (directory / "meta.json").write_text(json_line(metadata))
        publish("starting")
        with Events(directory) as events, built_player(files) as worker, contextlib.ExitStack() as stack:
            if abort and abort.is_set():
                raise LabError("evaluation aborted")
            with _ARENA_START_LOCK:
                if abort and abort.is_set():
                    raise LabError("evaluation aborted")
                arena = stack.enter_context(Arena(alias, directory))
            if abort and abort.is_set():
                raise LabError("evaluation aborted")
            initial = arena.sample()
            if initial["players"] != 1 or initial["own_hp"] <= 0 or initial["enemy_hp"] <= 0:
                raise LabError("arena must start with one player and two opposing live teams")
            if initial["admins"] != 0 or not initial["strict"] or not initial["attack"] or initial.get("infinite"):
                raise LabError("arena requires an ordinary player in a strict attack game")
            trace = stack.enter_context((directory / "trace.jsonl").open("w", buffering=1))
            stderr = stack.enter_context((directory / "player.log").open("wb"))
            broker = PlayerBroker(arena, events, model)
            stack.callback(broker.close)
            player = Policy(worker, broker, stderr)
            stack.callback(player.close)
            start = time.monotonic()
            events.start = start
            end = start + seconds
            next_sample = start + 2
            samples.append(dict(t=0.0, **initial))
            publish("playing")
            outcome = "timeout"
            while True:
                if abort and abort.is_set():
                    raise LabError("evaluation aborted")
                now = time.monotonic()
                if now >= next_sample or now >= end:
                    snap = arena.sample()
                    samples.append(dict(t=round(time.monotonic()-start, 2), **snap))
                    publish("playing")
                    if arena.winner is not None:
                        outcome = "win" if arena.winner == initial["team"] else "loss"
                        break
                    if snap["players"] != 1:
                        reason = getattr(arena, "kick_reason", None)
                        if not reason and hasattr(arena, "drain_kick"):
                            reason = arena.drain_kick()
                        if reason:
                            raise CandidateError(f"ordinary player kicked by server: {reason}")
                        raise LabError("ordinary player disconnected before a server verdict")
                    if now >= end:
                        break
                    next_sample = now + 2
                try:
                    pair = player.step(min(next_sample, end) - time.monotonic(), end)
                except CandidateError as exc:
                    reason = getattr(arena, "kick_reason", None)
                    if not reason and hasattr(arena, "drain_kick"):
                        reason = arena.drain_kick()
                    if reason and reason not in str(exc):
                        raise CandidateError(f"{exc} (kicked by server: {reason})") from exc
                    raise
                if pair is None:
                    continue
                q, reply = pair
                op = q["op"]
                if op in ACTIONS:
                    line = bounded_record(q, reply, time.monotonic()-start) + "\n"
                    if trace_size < 2_000_000:
                        trace.write(line)
                        trace_size += len(line.encode())
                    else:
                        overflow_actions += 1
                        recent_actions.append(line)
                if op in READS:
                    observations.record(q, reply, now, now - start, limit=96_000)
            if not (broker.calls.keys() & (READS | ACTIONS)):
                raise CandidateError("player made no game observations or actions")
            report = {**metadata, **summarize(samples, outcome), "duration": samples[-1]["t"],
                      "requests": dict(broker.calls), "accepted_actions": broker.accepted_actions,
                      "action_errors": broker.errors.most_common(5)}
            if broker.decision:
                report["decision"] = broker.decision
    except (Exception, KeyboardInterrupt) as exc:
        report = {**metadata, "outcome": "invalid" if isinstance(exc, CandidateError) else "interrupted",
                  "error": str(exc)[:1600]}
        (directory / "result.json").write_text(json.dumps(report, indent=2))
        if isinstance(exc, CandidateError):
            raise CandidateMatchError(match_id, exc) from exc
        raise
    finally:
        with _LIVE_LOCK:
            _LIVE_MATCHES.pop((data_dir, match_id), None)
            _write_live(data_dir)
        if recent_actions:
            with (directory / "trace.jsonl").open("a") as trace:
                trace.write(json_line({"omitted_actions": overflow_actions - len(recent_actions)}) + "\n")
                trace.writelines(recent_actions)
        (directory / "observations.jsonl").write_text("".join(line + "\n" for line in observations.lines()))
        (directory / "samples.json").write_text(json.dumps(samples, separators=(",", ":")))
    (directory / "result.json").write_text(json.dumps(report, indent=2))
    return report
