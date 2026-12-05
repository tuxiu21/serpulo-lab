from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / ".lab"
WORKER = "serpulo-lab-worker:v1"
ARENA = "serpulo-lab-arena:v1"
JAR_SHA = "faeaf247a8b622de940181a96cb21cb20692d3c3da4e8ac3f79cb4af5059aa6c"
JAR_URL = "https://github.com/Anuken/Mindustry/releases/download/v160.8/server-release.jar"

# Only the controller can resolve these aliases. Training and the final audit use disjoint maps.
MAPS = {
    "A": ("fungalPass", "Fungal_Pass"),
    "B": ("infestedCanyons", "Infested_Canyons"),
    "V": ("saltFlats", "Salt_Flats"),
    "H": ("extractionOutpost", "Extraction_Outpost"),
}
TRAINING = ("A", "B")
READS = {"self", "units", "buildings", "area", "building", "block", "catalog", "sense", "packets", "world", "canBuild"}
ACTIONS = {"move", "stop", "mine", "aim", "build", "break", "command", "config", "rotate", "withdraw", "deposit"}


class LabError(Exception):
    pass


class CandidateError(LabError):
    """A candidate failed, as distinct from an infrastructure or provider error."""
