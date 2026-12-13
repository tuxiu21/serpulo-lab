"""Local web window for the observer and the private interactive match."""
import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .common import DATA, ROOT, TRAINING, LabError
from .dashboard import ASSETS as RESEARCH_ASSETS, Board
from .interactive import Interactive
from .mirror import Broadcast, live_game
from .records import records, timeline
from .sandbox import DEBUG_OWNER, remove_owned
from .state import Store

ASSETS = {**RESEARCH_ASSETS, "/": ("index.html", "text/html"), "/debug.js": ("debug.js", "text/javascript"),
          "/debug.css": ("debug.css", "text/css")}


class Window:
    assets = ASSETS

    def __init__(self, args):
        self.args = args
        self.board = Board(args)
        self.bind = getattr(args, "bind", "127.0.0.1")
        self.directory = DATA / "debug"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.broadcast = Broadcast(args.watch_port, self.directory, self.bind)
        self.session = None
        self.lock = threading.Lock()

    def start(self, arena):
        if arena not in TRAINING:
            raise ValueError("请选择训练场 A 或 B")
        with self.lock:
            if self.session and self.session.thread.is_alive():
                raise LabError("已有互动局正在运行")
            store = Store(readonly=True)
            try:
                files = store.files(store.champion(self.args.profile))
            finally:
                store.db.close()
            self.session = Interactive(self.directory / "matches", arena, self.args.game_port, files, self.bind)
            self.session.thread.start()
            return self.session.status()

    def active(self, scope):
        if scope == "interactive":
            return self.session.status() if self.session else {}
        return live_game() if scope == "training" else {}

    def api(self, path, query):
        if path in ("/api/research", "/api/research/thought"):
            return self.board.api(path, query)
        if path == "/api/state":
            return {"live": live_game(), "broadcast": self.broadcast.status, "interactive": self.active("interactive"),
                    "watchPort": self.args.watch_port, "gamePort": self.args.game_port, "research": "/research"}
        if path == "/api/history":
            scope = query.get("scope", ["training"])[0]
            return records(scope, query.get("before", [None])[0], self.active(scope))
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "records"]:
            scope, key = parts[2:]
            before = int(query["before"][0]) if "before" in query else None
            after = int(query["after"][0]) if "after" in query else None
            return timeline(scope, key, before, after, self.active(scope))
        raise FileNotFoundError(path)

    def interact(self, body):
        if not isinstance(body, dict):
            raise ValueError("请求应为 JSON 对象")
        if body.get("action") == "start":
            return self.start(body.get("arena", self.args.arena))
        with self.lock:
            session = self.session
            if not session or session.id != body.get("id"):
                raise LabError("所选互动局已结束，请刷新")
            if body.get("action") == "end":
                session.closing.set()
                session.cancel.set()
            elif body.get("action") == "message" and isinstance(body.get("text"), str):
                session.command(body["text"])
            else:
                raise ValueError("无效的互动请求")
            return session.status()

    def close(self):
        self.broadcast.close()
        if self.session:
            self.session.close()


class Handler(BaseHTTPRequestHandler):
    server_version = "SerpuloLab"
    def log_message(self, *args):
        pass

    def send_data(self, code, data, content_type="application/json"):
        if content_type == "application/json":
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def local_request(self):
        host = self.headers.get("Host") or ""
        bind = getattr(self.server.window, "bind", "127.0.0.1")
        if bind in ("127.0.0.1", "localhost"):
            return host in {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
        return bool(host) and "/" not in host and "\\" not in host

    def do_GET(self):
        if not self.local_request():
            return self.send_data(403, {"error": "请使用本机窗口地址"})
        url = urlsplit(self.path)
        try:
            assets = getattr(self.server.window, "assets", ASSETS)
            if url.path in assets:
                name, mime = assets[url.path]
                return self.send_data(200, (ROOT / "lab/web" / name).read_bytes(), mime)
            self.send_data(200, self.server.window.api(url.path, parse_qs(url.query)))
        except FileNotFoundError:
            self.send_data(404, {"error": "找不到这条记录"})
        except (ValueError, LabError) as exc:
            self.send_data(400, {"error": str(exc)})

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local_request() or origin and origin != "http://" + self.headers["Host"]:
            return self.send_data(403, {"error": "只接受本机窗口操作"})
        if self.path != "/api/interactive" or not hasattr(self.server.window, "interact"):
            return self.send_data(405, {"error": "此入口只读"})
        if self.headers.get_content_type() != "application/json":
            return self.send_data(415, {"error": "需要 JSON 请求"})
        try:
            amount = int(self.headers.get("Content-Length", "0"))
            if not 0 < amount <= 20000:
                raise ValueError("消息长度无效")
            self.send_data(200, self.server.window.interact(json.loads(self.rfile.read(amount))))
        except (ValueError, TypeError) as exc:
            self.send_data(400, {"error": str(exc)})
        except LabError as exc:
            self.send_data(409, {"error": str(exc)})


def serve_board(args):
    with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
        server.window = Board(args)
        print(f"V2 研究看板 http://{args.bind}:{args.port}/", flush=True)
        server.serve_forever()


def serve(args):
    if not (DATA / "lab.sqlite3").is_file():
        raise LabError("请先运行 ./labctl setup")
    bind = getattr(args, "bind", "127.0.0.1")
    with ThreadingHTTPServer((bind, args.port), Handler) as server:
        remove_owned(DEBUG_OWNER)
        window = server.window = Window(args)
        window.broadcast.thread.start()
        with contextlib.closing(window):
            if args.interactive:
                window.start(args.arena)
            display = "127.0.0.1" if bind == "0.0.0.0" else bind
            print(f"调试窗口 http://{display}:{args.port}/ (bind {bind})  |  训练转播 {display}:{args.watch_port}"
                  f"  |  互动局 {display}:{args.game_port}", flush=True)
            server.serve_forever()
