import hashlib
import json
import os
import selectors
import subprocess
import threading
import time
import uuid
from pathlib import PurePosixPath

from .common import CandidateError, ROOT, WORKER

OWNER = f"{os.getuid()}-{hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]}"
DEBUG_OWNER = OWNER + "-debug"


class Channel:
    """Bounded newline protocol, with deadlines for both sides of the pipe."""
    def __init__(self, command, log=None, stderr=None, stdin=subprocess.PIPE):
        self.p = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT if stderr is None else subprocess.PIPE, bufsize=0)
        self.stderr_thread = None
        if stderr is not None:
            def drain():
                budget = 256000
                for chunk in iter(lambda: self.p.stderr.read(16384), b""):
                    keep = min(len(chunk), budget)
                    if keep:
                        stderr.write(chunk[:keep])
                        stderr.flush()
                        budget -= keep
            self.stderr_thread = threading.Thread(target=drain, daemon=True)
            self.stderr_thread.start()
        os.set_blocking(self.p.stdout.fileno(), False)
        if self.p.stdin:
            os.set_blocking(self.p.stdin.fileno(), False)
        self.buffer = bytearray()
        self.log = log
        self.logged = 0

    def send(self, value, timeout=5):
        data = memoryview((value + "\n").encode())
        end = time.monotonic() + timeout
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(self.p.stdin, selectors.EVENT_WRITE)
                while data:
                    if not sel.select(max(0, end - time.monotonic())):
                        raise TimeoutError("stdin stopped reading")
                    data = data[os.write(self.p.stdin.fileno(), data):]
        except (BrokenPipeError, ValueError) as error:
            raise EOFError("process stdin closed") from error

    def line(self, timeout):
        end = time.monotonic() + timeout
        with selectors.DefaultSelector() as sel:
            sel.register(self.p.stdout, selectors.EVENT_READ)
            while True:
                pos = self.buffer.find(b"\n")
                if pos >= 0:
                    line = bytes(self.buffer[:pos]).decode("utf-8", "replace").rstrip("\r")
                    del self.buffer[:pos+1]
                    if self.log and self.logged < 2_000_000:
                        self.log.write(line + "\n")
                        self.log.flush()
                        self.logged += pos + 1
                    return line
                if len(self.buffer) > 1_000_000:
                    raise ValueError("line exceeds protocol size")
                if not sel.select(max(0, end - time.monotonic())):
                    return None
                chunk = os.read(self.p.stdout.fileno(), 65536)
                if not chunk:
                    raise EOFError(f"process closed stdout, exit={self.p.poll()}")
                self.buffer.extend(chunk)

    def until(self, predicate, timeout):
        end = time.monotonic() + timeout
        last = ""
        while time.monotonic() < end:
            line = self.line(end - time.monotonic())
            if line is None:
                break
            last = line
            if predicate(line):
                return line
        raise TimeoutError(f"process response timed out ({last[-240:]})")

    def close(self):
        if self.p.stdin:
            self.p.stdin.close()
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.p.stdout.close()
        self.p.wait()
        if self.stderr_thread is not None:
            self.stderr_thread.join(timeout=3)
            self.p.stderr.close()


def docker_name(role):
    return f"serpulo-{role}-{uuid.uuid4().hex[:12]}"


def isolation(name, memory, cpus, *, network="none", owner=OWNER):
    return ["--name", name, "--label", f"serpulo-lab.owner={owner}",
            "--network", network, "--read-only", "--user", "10001:10001",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--init",
            "--memory", memory, "--memory-swap", memory, "--cpus", cpus, "--pids-limit", "180",
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=96m,mode=1777",
            "--log-driver", "none"]


def publish_game(port, bind="127.0.0.1"):
    return [arg for proto in ("tcp", "udp") for arg in ("-p", f"{bind}:{port}:6567/{proto}")]


def remove_owned(owner):
    found = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=serpulo-lab.owner={owner}"],
                           capture_output=True, text=True, timeout=15, check=True)
    for cid in found.stdout.split():
        remove(cid)


def remove(name):
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=15, check=False)


def source_path(name):
    if not isinstance(name, str) or not name or len(name) > 240:
        raise ValueError("invalid source path")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name or name == ".":
        raise ValueError("source path must be relative to /work")
    return name


def check_sources(files):
    if not isinstance(files, dict) or len(files) > 128:
        raise ValueError("source snapshot exceeds 128 files")
    for name, value in files.items():
        source_path(name)
        if not isinstance(value, str) or len(value.encode()) > 160_000:
            raise ValueError(f"invalid text file {name}")
    if sum(len(v.encode()) for v in files.values()) > 512_000:
        raise ValueError("source snapshot exceeds 512 kB")
    if not {"player.py", "build.sh"} <= files.keys():
        raise ValueError("player.py and build.sh are required")


def source_id(files):
    source = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(source.encode()).hexdigest()[:20]


# All generated code and build commands run inside the disposable container.
RESTORE = """
import json, sys
from pathlib import Path
for name, text in json.load(sys.stdin).items():
    path = Path('/work') / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
"""
EXPORT = """
import json, os
from pathlib import Path
files, size = {}, 0
for root, dirs, names in os.walk('/work'):
    dirs[:] = [n for n in dirs if n not in {'.git', '__pycache__', 'build', '.pytest_cache'}]
    for n in names:
        p = Path(root) / n
        if p.suffix in {'.pyc', '.class'}: continue
        if p.is_symlink() or not p.is_file(): raise ValueError('only regular source files: '+str(p))
        size += p.stat().st_size
        if size > 512000 or p.stat().st_size > 160000 or len(files) >= 128: raise ValueError('source limits exceeded')
        files[str(p.relative_to('/work'))] = p.read_text(encoding='utf-8')
print(json.dumps(files, ensure_ascii=False))
"""


IMPORT_CHECK = """
import ast, importlib.util
from pathlib import Path
src = Path('player.py').read_text(encoding='utf-8')
tree = ast.parse(src, 'player.py')
if 'sys.path' in src:
    raise SystemExit(0)
missing = set()
for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split('.')[0]
            if importlib.util.find_spec(top) is None:
                missing.add(alias.name)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        top = node.module.split('.')[0]
        if importlib.util.find_spec(top) is None:
            missing.add(node.module)
if missing:
    raise SystemExit('missing top-level imports in player.py: ' + ', '.join(sorted(missing)))
"""


class Worker:
    def __init__(self, files, *, owner=OWNER):
        check_sources(files)
        self.files = files
        self.name = docker_name("worker")
        self.owner = owner

    def __enter__(self):
        try:
            subprocess.run(["docker", "run", "-d", *isolation(self.name, "512m", "1", owner=self.owner),
                            "--tmpfs", "/work:rw,exec,nosuid,nodev,size=96m,uid=10001,gid=10001,mode=0700",
                            WORKER], check=True, capture_output=True, timeout=30)
            self.exec(["python3", "-IS", "-c", RESTORE], json.dumps(self.files))
        except BaseException:
            remove(self.name)
            raise
        return self

    def __exit__(self, *exc):
        remove(self.name)

    def command(self, command):
        return ["docker", "exec", "-i", "-w", "/work", self.name, *command]

    def exec(self, command, data="", timeout=20, limit=16_384):
        # Bound output inside the host controller, including stderr. Kill the container's
        # command on timeout using the image's timeout utility, not only the Docker CLI.
        args = self.command(["timeout", "-k", "1", str(timeout), *command])
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, bufsize=0) as proc:
            def feed():
                try:
                    pending = memoryview(data.encode())
                    while pending:
                        pending = pending[proc.stdin.write(pending):]
                except BrokenPipeError:
                    pass
                finally:
                    proc.stdin.close()
            threading.Thread(target=feed, daemon=True).start()
            out = bytearray()
            total = 0
            deadline = time.monotonic() + timeout + 5
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not sel.select(remaining):
                            raise CandidateError("sandbox command timed out")
                        chunk = os.read(proc.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        out.extend(chunk[:max(0, limit - len(out))])
                code = proc.wait(timeout=2)
            finally:
                if proc.poll() is None:
                    proc.kill()
            text = out.decode(errors="replace")
            if total > len(out):
                text += "\n[output truncated]"
            if code:
                raise CandidateError(f"exit {code}: {text[-4000:]}")
            return text

    def snapshot(self):
        files = json.loads(self.exec(["python3", "-IS", "-c", EXPORT], limit=2_000_000))
        check_sources(files)
        return files

    def build(self):
        self.exec(["sh", "build.sh"], timeout=45)
        self.exec(["python3", "-m", "py_compile", "player.py"])
        self.exec(["python3", "-c", IMPORT_CHECK], timeout=15)
