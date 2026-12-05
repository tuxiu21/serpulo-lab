"""The game RPC. stdout is reserved for the protocol; use stderr for diagnostics."""
import json
import sys


def game(op, **arguments):
    print(json.dumps({"op": op, **arguments}, separators=(",", ":"), allow_nan=False), flush=True)
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    value = json.loads(line)
    if isinstance(value, dict) and "error" in value:
        raise ValueError(value["error"])
    return value
