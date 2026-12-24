"""Ask an open Unity editor that has Assets/_KK2VRC/Editor/DevBridge.cs to do something.

Requests are files in <project>/Library/KK2VRC/requests; answers appear in .../results.
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path


class UnityDevError(Exception):
    pass


def request(project: str | Path, command: str, timeout: float = 300.0, **params) -> dict:
    base = Path(project) / "Library" / "KK2VRC"
    requests, results = base / "requests", base / "results"
    requests.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    name = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.json"
    pending = requests / (name + ".tmp")
    pending.write_text(json.dumps({"command": command, **params}, ensure_ascii=False), encoding="utf-8")
    pending.rename(requests / name)
    deadline = time.time() + timeout
    answer = results / name
    while time.time() < deadline:
        if answer.exists():
            time.sleep(0.1)
            data = json.loads(answer.read_text(encoding="utf-8"))
            answer.unlink()
            if not data.get("ok"):
                raise UnityDevError(data.get("error", "failed"))
            return data
        time.sleep(0.3)
    if (requests / name).exists():
        (requests / name).unlink()
        raise UnityDevError(f"Unity did not pick up '{command}' in {timeout:.0f} s (is the editor open, with the bridge script compiled?)")
    raise UnityDevError(f"Unity took '{command}' but did not answer in {timeout:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    project, command = sys.argv[1], sys.argv[2]
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    print(json.dumps(request(project, command, **params), ensure_ascii=False, indent=1))
