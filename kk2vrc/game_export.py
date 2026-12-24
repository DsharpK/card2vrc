"""Run the game once to export a card with the KKBP exporter's file-triggered auto-export.

The plugin reads BepInEx/config/kkbp-autoexport.json at startup, opens the maker, loads the card,
exports and quits, leaving kkbp-autoexport.result.json. Its waits have no timeout, so this module
watches the game and stops it if no result arrives.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

from .card import Card


class ExportError(Exception):
    pass


def game_running(exe_name: str) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe_name}", "/NH"],
                         capture_output=True, text=True, errors="replace").stdout
    return exe_name.lower() in out.lower()


def stop_game(exe_name: str) -> None:
    subprocess.run(["taskkill", "/IM", exe_name, "/F"], capture_output=True)


def plugin_installed(game_dir: Path) -> bool:
    return (game_dir / "BepInEx" / "plugins" / "KKBP" / "KKBP.Exporter.KK.dll").exists()


def find_bundle(export_dir: Path) -> Path | None:
    """The newest folder under export_dir that holds a manifest.json."""
    if not export_dir.exists():
        return None
    bundles = [p.parent for p in export_dir.glob("*/manifest.json")]
    return max(bundles, key=lambda p: p.stat().st_mtime) if bundles else None


def export_card(card: Card, settings: dict, export_dir: Path, all_outfits: bool = True,
                log: Callable[[str], None] = print, force: bool = False) -> Path:
    """Export the card into export_dir and return the bundle folder. Reuses an earlier export."""
    game_dir = Path(settings["game_dir"])
    exe = settings["game_exe"]
    config = game_dir / "BepInEx" / "config"
    request_path = config / "kkbp-autoexport.json"
    result_path = config / "kkbp-autoexport.result.json"
    game_log = game_dir / "BepInEx" / "LogOutput.log"

    if not force:
        bundle = find_bundle(export_dir)
        if bundle is not None:
            log(f"Using the export made earlier: {bundle}")
            return bundle
    if not plugin_installed(game_dir):
        raise ExportError("The KKBP exporter plugin is not in the game's BepInEx/plugins/KKBP folder. "
                          "Run scripts/build_exporter.py --deploy first.")
    if game_running(exe):
        raise ExportError(f"{exe} is already running. Close the game and try again.")

    if force and export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    request = {
        # Forward slashes: the plugin's JSON reader mishandles some backslash pairs in Windows paths.
        "card": card.path.resolve().as_posix(),
        "output": export_dir.resolve().as_posix(),
        "options": {"all_outfits": all_outfits, "all_variations": False, "physics": True,
                    "enabled_shape_keys": False, "current_pose": False},
    }
    timeout = int(settings.get("export_timeout_sec", 900))

    last_error = None
    for attempt in (1, 2):
        if result_path.exists():
            result_path.unlink()
        request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Starting the game to export {card.path.name} (attempt {attempt}; it opens full screen and closes by itself)")
        started = time.time()
        subprocess.Popen([str(game_dir / exe)], cwd=str(game_dir))
        seen = 0
        result = None
        while time.time() - started < timeout:
            time.sleep(2)
            if game_log.exists() and game_log.stat().st_mtime >= started - 5:
                try:
                    lines = game_log.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    lines = []
                for line in lines[seen:]:
                    if "KKBP" in line or "Auto-export" in line:
                        log("  game: " + line.strip())
                seen = len(lines)
            if result_path.exists():
                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    break
                except (OSError, json.JSONDecodeError):
                    pass
            if time.time() - started > 60 and not game_running(exe):
                break
        # The plugin quits the game after writing the result; give it a moment, then make sure.
        deadline = time.time() + 30
        while game_running(exe) and time.time() < deadline:
            time.sleep(1)
        if game_running(exe):
            log("The game is still running; stopping it.")
            stop_game(exe)
            time.sleep(2)
        if request_path.exists():
            request_path.unlink()  # never leave a request behind: the next normal launch would act on it

        if result is None:
            last_error = f"No result after {int(time.time() - started)} s (the game hung or closed early)"
            log(last_error)
            continue
        if result.get("state") != "succeeded":
            raise ExportError(f"The exporter reported: {result.get('error')}")
        for warning in result.get("warnings") or []:
            log("  warning: " + str(warning))
        bundle = Path(result["bundle"]) if result.get("bundle") else find_bundle(export_dir)
        if bundle is None or not (bundle / "manifest.json").exists():
            raise ExportError("The exporter reported success but no manifest.json was found")
        (export_dir / "export_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Exported in {int(time.time() - started)} s: {bundle}")
        return bundle
    raise ExportError(last_error or "The export failed")
