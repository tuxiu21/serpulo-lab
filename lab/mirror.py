"""The only connection from a training arena to a viewer is the player's write-only FIFO."""
import contextlib
import json
import re
import subprocess
import threading
import time

from .common import ARENA, DATA
from .sandbox import DEBUG_OWNER, Channel, docker_name, isolation, publish_game, remove
from .state import controller_active


@contextlib.contextmanager
def relay(source, port, log, bind="127.0.0.1"):
    if not re.fullmatch(r"serpulo-arena-[a-f0-9]{12}", source):
        raise ValueError("invalid broadcast source")
    name = docker_name("mirror")
    with contextlib.ExitStack() as stack:
        # Closing stdin also ends cat inside the arena, so the window can attach again mid-match.
        reader = subprocess.Popen(["docker", "exec", "-i", source, "sh", "-c",
                                   'cat /match/client/watch.fifo & p=$!; read -r line; kill "$p" 2>/dev/null; wait "$p"'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        def detach():
            reader.stdin.close()
            try:
                reader.wait(timeout=3)
            except subprocess.TimeoutExpired:
                reader.kill()
                reader.wait()
        stack.callback(detach)
        stack.callback(remove, name)
        try:
            channel = Channel(["docker", "run", "--rm", "-i", *isolation(name, "448m", "1", network="bridge",
                                                                         owner=DEBUG_OWNER),
                               *publish_game(port, bind), "-w", "/tmp", "--entrypoint", "/opt/java/openjdk/bin/java", ARENA,
                               "-Xmx256m", "-XX:ActiveProcessorCount=2", "-cp", "/opt/serpulo/client:/opt/serpulo/server.jar",
                               "lab.MirrorRelay"], stdin=reader.stdout, log=log)
        finally:
            reader.stdout.close()
        stack.callback(channel.close)
        yield channel


def live_game():
    try:
        return json.loads((DATA / "live.json").read_text()) if controller_active() else {}
    except (FileNotFoundError, ValueError):
        return {}


class Broadcast:
    def __init__(self, port, directory, bind="127.0.0.1"):
        self.port, self.directory, self.bind = port, directory, bind
        self.stop = threading.Event()
        self.status = {"phase": "waiting"}
        self.thread = threading.Thread(target=self.follow, name="training-broadcast")

    def follow(self):
        while not self.stop.is_set():
            match = live_game()
            source = match.get("mirror_source")
            if not source:
                self.status = {"phase": "waiting"}
                self.stop.wait(.4)
                continue
            meta = {"id": match["id"], "port": self.port}
            self.status = {**meta, "phase": "starting"}
            try:
                with (self.directory / "mirror.log").open("w") as log, relay(source, self.port, log, self.bind) as channel:
                    start = time.monotonic()
                    while not self.stop.is_set() and live_game().get("mirror_source") == source:
                        if channel.line(.3) == "MIRROR_READY":
                            self.status = {**meta, "phase": "live"}
                        if self.status["phase"] == "starting" and time.monotonic() - start > 20:
                            raise TimeoutError("转播未收到世界快照，请检查镜像和 mirror.log")
            except Exception as error:
                self.status = {**meta, "phase": "error", "error": str(error)[:400]}
                self.stop.wait(2)

    def close(self):
        self.stop.set()
        self.thread.join()
