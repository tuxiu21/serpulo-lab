import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import urllib.request

from .arena import play
from .common import ARENA, DATA, JAR_SHA, JAR_URL, ROOT, TRAINING, WORKER, LabError
from .model import Model
from .sandbox import OWNER, Worker, remove_owned
from .state import Store, controller_active, exclusive
from .training import round_once


def setup():
    subprocess.run(["docker", "info", "--format", "Docker {{.ServerVersion}}"], check=True)
    jar = ROOT / "runtime/server-release.jar"
    if not jar.is_file() or hashlib.sha256(jar.read_bytes()).hexdigest() != JAR_SHA:
        temp = jar.with_suffix(".partial")
        try:
            with urllib.request.urlopen(JAR_URL, timeout=90) as src, temp.open("wb") as dest:
                import shutil
                shutil.copyfileobj(src, dest)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != JAR_SHA:
                raise LabError("Official v160.8 artifact checksum mismatch")
            os.replace(temp, jar)
        finally:
            temp.unlink(missing_ok=True)
    for target, image in (("arena", ARENA), ("worker", WORKER)):
        subprocess.run(["docker", "build", "--target", target, "-t", image, "."], cwd=ROOT, check=True)


def cleanup():
    (DATA / "live.json").unlink(missing_ok=True)
    remove_owned(OWNER)


def show_status(store):
    rows = []
    active = controller_active()
    for profile in ("standard", "quick"):
        latest = store.history(profile, 1)
        state = f"round={latest[0]['id']} {latest[0]['status']}" if latest else "no rounds yet"
        if latest and latest[0]["status"] in ("developing", "evaluating") and not active:
            state += " (controller offline)"
        lead = DATA / "v2" / profile / "lead.json"
        if lead.is_file():
            record = json.loads(lead.read_text())
            state += f"; v2 session={record['sessions']} last={record['last']} at {record['updated']}"
        rows.append(f"{profile}: champion={store.champion(profile)}; {state}")
    try:
        snapshot = json.loads((DATA / "live.json").read_text()) if active else None
    except FileNotFoundError:
        snapshot = None
    if snapshot:
        extra = f" (+{len(snapshot['active_matches'])-1} parallel)" if len(snapshot.get("active_matches", [])) > 1 else ""
        rows.append(f"match={snapshot['id']}{extra} {snapshot['purpose']} {snapshot['phase']} "
                    f"{snapshot.get('t', 0):.0f}/{snapshot['seconds']}s; wave={snapshot.get('wave', '-')} "
                    f"players={snapshot.get('players', '-')} requests={snapshot['requests']} "
                    f"last={snapshot.get('latest_op') or '-'} action={snapshot.get('latest_action') or '-'}")
    else:
        rows.append("no live match")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="Autonomous Serpulo training laboratory")
    sub = parser.add_subparsers(dest="action", required=True)
    for cmd in ("setup", "doctor"):
        sub.add_parser(cmd)
    status = sub.add_parser("status")
    status.add_argument("--watch", action="store_true", help="follow live games and rounds")
    history = sub.add_parser("history")
    history.add_argument("--limit", type=int, default=5)
    show = sub.add_parser("show")
    show.add_argument("version")
    show.add_argument("--file", help="print a single source file")
    train = sub.add_parser("train")
    runs = train.add_mutually_exclusive_group()
    runs.add_argument("--rounds", type=int, default=1)
    runs.add_argument("--forever", action="store_true")
    train.add_argument("--steps", type=int, default=28, help="development tool calls per round")
    train.add_argument("--jobs", type=int, default=1, help="parallel evaluation matches (1-8)")
    v2 = sub.add_parser("v2", help="persistent autonomous research with optional delegated projects")
    lifetime = v2.add_mutually_exclusive_group()
    lifetime.add_argument("--sessions", type=int, default=1)
    lifetime.add_argument("--forever", action="store_true")
    v2.add_argument("--steps", type=int, default=24, help="lead turns per session")
    v2.add_argument("--worker-steps", type=int, default=16)
    v2.add_argument("--researchers", type=int, choices=range(3), default=2)
    v2.add_argument("--jobs", type=int, default=1)
    v2.add_argument("--hourly-tokens", type=int, default=1800000,
                    help="pause between sessions above this rolling hourly usage (0 disables pacing)")
    for role, default in (("lead", "max"), ("worker", "high"), ("player", "none")):
        v2.add_argument(f"--{role}-effort", choices=("default", "none", "low", "high", "max"), default=default)
    research = sub.add_parser("research", help="read V2 projects and reports")
    board = sub.add_parser("dashboard", help="serve only the read-only V2 research dashboard")
    board.add_argument("--bind", default="127.0.0.1")
    board.add_argument("--port", type=int, default=8766)
    board.add_argument("--debug-port", type=int, help="include a link to an existing debug window")
    src = sub.add_parser("import-source", help="index selected public v160.8 Java files")
    src.add_argument("repo")
    practice = sub.add_parser("practice")
    practice.add_argument("--arena", choices=TRAINING, default="A")
    practice.add_argument("--seconds", type=int, default=40)
    practice.add_argument("--version", help="defaults to the selected profile champion")
    audit = sub.add_parser("audit")
    audit.add_argument("--repeats", type=int, default=3)
    audit.add_argument("--jobs", type=int, default=1, help="parallel audit matches (1-8)")
    rollback = sub.add_parser("rollback")
    rollback.add_argument("--to", metavar="VERSION")
    debug = sub.add_parser("debug", help="open the local debug window and training broadcast")
    debug.add_argument("--bind", default="127.0.0.1", help="interface to bind web, watch, and interactive ports")
    debug.add_argument("--port", type=int, default=8765, help="local web window")
    debug.add_argument("--watch-port", type=int, default=6567, help="read-only game broadcast")
    debug.add_argument("--game-port", type=int, default=6568, help="personal interactive game")
    debug.add_argument("--interactive", action="store_true", help="start a personal game on launch")
    debug.add_argument("--arena", choices=TRAINING, default="A", help="initial personal game")
    for command in (history, train, practice, rollback, debug, v2, research, board):
        command.add_argument("--profile", choices=("standard", "quick"), default="standard")
    args = parser.parse_args()
    if args.action == "import-source":
        from .experiments import import_source
        with exclusive("source"):
            print("Java files:", import_source(args.repo))
        return
    if args.action == "research":
        from .research import overview
        print(json.dumps(overview(DATA / "v2" / args.profile), ensure_ascii=False, indent=2))
        return
    if args.action == "v2":
        if min(args.steps, args.worker_steps, args.sessions) < 1 or not 1 <= args.jobs <= 8 or args.hourly_tokens < 0:
            parser.error("positive sessions/steps and 1 to 8 evaluation jobs required")
        for role in ("lead", "worker", "player"):
            if getattr(args, role + "_effort") == "default":
                setattr(args, role + "_effort", None)
    if args.action == "dashboard":
        from .debugger import serve_board
        if not 1 <= args.port <= 65535 or (args.debug_port is not None and not 1 <= args.debug_port <= 65535):
            parser.error("choose a port between 1 and 65535")
        serve_board(args)
        return
    if args.action == "debug":
        from .debugger import serve
        ports = {args.port, args.watch_port, args.game_port}
        if len(ports) != 3 or not all(1 <= p <= 65535 for p in ports):
            parser.error("choose three different ports between 1 and 65535")
        with exclusive("debug"):
            serve(args)
        return
    if args.action == "train" and (args.rounds < 1 or args.steps < 1 or not 1 <= args.jobs <= 8):
        parser.error("rounds and steps must be positive, and jobs must be between 1 and 8")
    if args.action == "practice" and args.seconds < 1 or args.action == "audit" and (args.repeats < 1 or not 1 <= args.jobs <= 8):
        parser.error("seconds and repeats must be positive, and jobs must be between 1 and 8")
    if args.action == "setup":
        with exclusive():
            setup()
            Store()
        return
    store = Store(readonly=args.action in ("status", "history", "show"))
    if args.action == "status":
        previous = None
        while True:
            current = show_status(store)
            if current != previous:
                print(current, flush=True)
                previous = current
            if not args.watch:
                return
            time.sleep(2)
    if args.action == "history":
        print(json.dumps(store.history(args.profile, args.limit), ensure_ascii=False, indent=2))
        return
    if args.action == "show":
        files = store.files(args.version)
        if args.file and args.file not in files:
            raise LabError("Unknown file in this version")
        print(files[args.file] if args.file else "\n".join(sorted(files)))
        return
    with exclusive():
        if args.action == "rollback":
            print("champion:", store.rollback(args.profile, args.to))
            return
        store.recover()
        if args.action not in ("train", "v2"):
            cleanup()
        if args.action == "doctor":
            with Worker(store.files(store.seed)) as w:
                w.build()
                print(w.exec(["sh", "-c", "id && python3 -V && javac -version && cat /proc/net/dev"]).strip())
                info = json.loads(subprocess.check_output(["docker", "inspect", w.name]))[0]["HostConfig"]
                if info["NetworkMode"] != "none" or not info["ReadonlyRootfs"] or info.get("Binds"):
                    raise LabError("Worker isolation settings differ from the expected configuration")
            subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", ARENA], check=True)
            print("Container build and isolation check passed.")
            return
        if args.action == "practice":
            version = args.version or store.champion(args.profile)
            try:
                model = Model()
            except LabError:
                model = None
            result = play(store.files(version), args.arena, args.seconds, "manual-practice", model)
            print(json.dumps(result, indent=2))
            return
        model = Model()
        if args.action == "audit":
            version = store.champion("standard")
            files = store.files(version)
            if args.jobs <= 1:
                for _ in range(args.repeats):
                    print(json.dumps(play(files, "H", 900, "blind-audit", model), indent=2), flush=True)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.jobs, args.repeats)) as pool:
                    futures = [pool.submit(play, files, "H", 900, "blind-audit", model) for _ in range(args.repeats)]
                    for fut in concurrent.futures.as_completed(futures):
                        print(json.dumps(fut.result(), indent=2), flush=True)
            return
        count = 0
        consecutive_errors = 0
        if args.action == "v2":
            from .research import cycle, hourly_usage
            model.player_effort = args.player_effort
        while args.forever or count < (args.sessions if args.action == "v2" else args.rounds):
            if _STOP_AFTER_ROUND:
                print("Stopping cleanly after completed round (SIGUSR1).", flush=True)
                break
            if args.action == "v2" and args.hourly_tokens:
                spent = hourly_usage(DATA / "v2" / args.profile, time.time())
                if spent >= args.hourly_tokens:
                    print(f"v2 pacing: {spent} tokens in completed sessions this hour, checking in 60s", flush=True)
                    time.sleep(60)
                    continue
            count += 1
            try:
                cleanup()
                if args.action == "v2":
                    cycle(store, model, args)
                else:
                    round_once(store, model, args.profile, args.steps, jobs=args.jobs)
                consecutive_errors = 0
            except Exception as exc:
                if not args.forever:
                    raise
                consecutive_errors += 1
                wait = min(300, 30 * consecutive_errors)
                print(f"Controller problem ({type(exc).__name__}): {exc}. Retrying from the committed champion in {wait}s.", flush=True)
                traceback.print_exc(file=sys.stderr)
                if _STOP_AFTER_ROUND:
                    print("Stopping cleanly after round error (SIGUSR1).", flush=True)
                    break
                time.sleep(wait)


_STOP_AFTER_ROUND = False


def entrypoint():
    global _STOP_AFTER_ROUND
    _STOP_AFTER_ROUND = False
    def stop(signum, frame):
        raise KeyboardInterrupt()
    def drain(signum, frame):
        global _STOP_AFTER_ROUND
        _STOP_AFTER_ROUND = True
        print("Received SIGUSR1; will stop cleanly after the current round finishes.", flush=True)
    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, drain)
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. The committed champion is available for the next run.", file=sys.stderr)
        sys.exit(130)
    except (LabError, OSError, EOFError, subprocess.SubprocessError, ValueError) as exc:
        print("serpulo-lab:", str(exc), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    entrypoint()
