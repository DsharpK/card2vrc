"""Paths and pinned versions, read from config/settings.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSIDE = ("unity_builder_project", "kkbp_source", "work_dir")       # paths that live inside this folder


def load() -> dict:
    data = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    data["root"] = str(ROOT)
    for key in INSIDE:      # written relative to this folder, so the folder can be moved or renamed as a whole
        if isinstance(data.get(key), str) and not Path(data[key]).is_absolute():
            data[key] = (ROOT / data[key]).as_posix()
    return data


def work_dir(settings: dict, card_key: str) -> Path:
    path = Path(settings["work_dir"]) / card_key
    path.mkdir(parents=True, exist_ok=True)
    return path
