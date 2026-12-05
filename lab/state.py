import contextlib
import fcntl
import json
import sqlite3
from datetime import datetime, timezone

from .common import DATA, ROOT, LabError
from .sandbox import check_sources, source_id


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextlib.contextmanager
def exclusive():
    DATA.mkdir(mode=0o700, exist_ok=True)
    with (DATA / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise LabError("Another controller has the project lock. 'labctl status' is read-only.") from error
        yield


def controller_active():
    try:
        with (DATA / "controller.lock").open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


class Store:
    def __init__(self, readonly=False):
        DATA.mkdir(mode=0o700, exist_ok=True)
        database = DATA / "lab.sqlite3"
        readonly = readonly and database.is_file()
        target = database.as_uri() + "?mode=ro" if readonly else database
        self.db = sqlite3.connect(target, uri=readonly, timeout=10)
        self.db.row_factory = sqlite3.Row
        seed = {p.name: p.read_text() for p in (ROOT / "seed").iterdir() if p.is_file()}
        if readonly:
            self.seed = source_id(seed)
            return
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS versions (
                id TEXT PRIMARY KEY, files TEXT NOT NULL, created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS profiles (
                name TEXT PRIMARY KEY, champion TEXT NOT NULL REFERENCES versions(id));
            CREATE TABLE IF NOT EXISTS rounds (
                id INTEGER PRIMARY KEY, profile TEXT NOT NULL, parent TEXT NOT NULL,
                candidate TEXT, status TEXT NOT NULL, created TEXT NOT NULL,
                finished TEXT, detail TEXT NOT NULL DEFAULT '{}');
            CREATE TABLE IF NOT EXISTS rollbacks (
                id INTEGER PRIMARY KEY, profile TEXT NOT NULL, previous TEXT NOT NULL,
                target TEXT NOT NULL, created TEXT NOT NULL);
        """)
        self.seed = self.version(seed)
        with self.db:
            for profile in ("quick", "standard"):
                self.db.execute("INSERT OR IGNORE INTO profiles VALUES (?,?)", (profile, self.seed))

    def version(self, files):
        check_sources(files)
        source = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        version = source_id(files)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO versions VALUES (?,?,?)", (version, source, timestamp()))
        return version

    def files(self, version):
        row = self.db.execute("SELECT files FROM versions WHERE id=?", (version,)).fetchone()
        if not row:
            raise LabError("Unknown version " + version)
        return json.loads(row["files"])

    def has_version(self, version):
        return self.db.execute("SELECT 1 FROM versions WHERE id=?", (version,)).fetchone() is not None

    def champion(self, profile):
        return self.db.execute("SELECT champion FROM profiles WHERE name=?", (profile,)).fetchone()[0]

    def begin(self, profile):
        parent = self.champion(profile)
        with self.db:
            result = self.db.execute("INSERT INTO rounds(profile,parent,status,created) VALUES(?,?,?,?)",
                                     (profile, parent, "developing", timestamp()))
        return result.lastrowid, parent

    def stage(self, number, candidate, details):
        with self.db:
            self.db.execute("UPDATE rounds SET status='evaluating',candidate=?,detail=? WHERE id=?",
                            (candidate, json.dumps(details, ensure_ascii=False), number))

    def finish(self, number, status, details):
        with self.db:
            row = self.db.execute("SELECT * FROM rounds WHERE id=?", (number,)).fetchone()
            if status == "promoted":
                changed = self.db.execute("UPDATE profiles SET champion=? WHERE name=? AND champion=?",
                                          (row["candidate"], row["profile"], row["parent"]))
                if changed.rowcount != 1:
                    raise LabError("Champion changed during evaluation")
            self.db.execute("UPDATE rounds SET status=?,detail=?,finished=? WHERE id=?",
                            (status, json.dumps(details, ensure_ascii=False), timestamp(), number))

    def recover(self):
        with self.db:
            self.db.execute("UPDATE rounds SET status='interrupted',finished=? WHERE status IN ('developing','evaluating')",
                            (timestamp(),))

    def history(self, profile, limit=8):
        rows = self.db.execute("SELECT * FROM rounds WHERE profile=? ORDER BY id DESC LIMIT ?", (profile, limit))
        return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]

    def rollback(self, profile, target):
        current = self.champion(profile)
        if not target:
            row = self.db.execute("SELECT parent FROM rounds WHERE profile=? AND candidate=? AND status='promoted' ORDER BY id DESC LIMIT 1",
                                  (profile, current)).fetchone()
            if not row:
                raise LabError("This champion has no promoted predecessor")
            target = row[0]
        self.files(target)
        if target != self.seed and not self.db.execute(
            "SELECT 1 FROM rounds WHERE profile=? AND status='promoted' AND (candidate=? OR parent=?)",
            (profile, target, target)
        ).fetchone():
            raise LabError("Rollback target must be a previous champion of this profile or the seed")
        with self.db:
            self.db.execute("UPDATE profiles SET champion=? WHERE name=?", (target, profile))
            self.db.execute("INSERT INTO rollbacks(profile,previous,target,created) VALUES(?,?,?,?)",
                            (profile, current, target, timestamp()))
        return target
