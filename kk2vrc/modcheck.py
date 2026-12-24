"""Check that the mods a card uses are installed in the game's mods folder.

Each .zipmod has a manifest.xml with a <guid>. The index of every installed mod is cached and
rebuilt when the folder's file list changes.
"""
from __future__ import annotations

import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .card import Card, ModUse

_GUID = re.compile(rb"<guid>\s*([^<]+?)\s*</guid>", re.I)


def _listing(mods_dir: Path) -> list[tuple[str, int, int]]:
    out = []
    for root, _dirs, files in os.walk(mods_dir):
        for f in files:
            if f.lower().endswith((".zipmod", ".zip")):
                p = Path(root) / f
                st = p.stat()
                out.append((str(p.relative_to(mods_dir)), st.st_size, int(st.st_mtime)))
    out.sort()
    return out


def installed_mods(mods_dir: Path, cache_file: Path) -> dict[str, list[str]]:
    """Mod id -> the archives that provide it, as paths relative to the mods folder."""
    listing = _listing(mods_dir)
    stamp = [len(listing), sum(s for _, s, _ in listing), max((m for _, _, m in listing), default=0)]
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("stamp") == stamp and cached.get("mods_dir") == str(mods_dir):
            return cached["mods"]
    mods: dict[str, list[str]] = {}
    for rel, _size, _mtime in listing:
        try:
            with zipfile.ZipFile(mods_dir / rel) as z:
                m = _GUID.search(z.read("manifest.xml"))
        except (zipfile.BadZipFile, KeyError, OSError):
            continue
        if m:
            mods.setdefault(m.group(1).decode("utf-8", "replace"), []).append(rel)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({"mods_dir": str(mods_dir), "stamp": stamp, "mods": mods}, ensure_ascii=False),
                          encoding="utf-8")
    return mods


@dataclass
class MissingMod:
    use: ModUse

    def describe(self) -> str:
        where = []
        if self.use.character_wide:
            where.append("face/body")
        where += [f"outfit {i}" for i in sorted(self.use.outfits)]
        items = sorted({p.split(".")[-1] if not p.startswith("outfit") else p.split(".", 1)[1] for p in self.use.properties})
        label = self.use.name or self.use.mod_id
        return f"{label} ({self.use.mod_id}) by {self.use.author or 'unknown'}: used by {', '.join(where)} [{', '.join(items)}]"


def missing_mods(card: Card, installed: dict[str, list[str]]) -> list[MissingMod]:
    return [MissingMod(use) for use in card.mods if use.mod_id not in installed]
