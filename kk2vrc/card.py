"""Read a Koikatsu character card (.png) without the game.

A card is a PNG picture followed by the game's own data: a header, then MessagePack blocks
(Custom, Coordinate, Parameter, Status) and KKEx, where plugins keep their data. This module reads
what kk2vrc needs: the outfits, their clothes and accessories, and the mods each one uses.
"""
from __future__ import annotations

import hashlib
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

CARD_MARK = "【KoiKatuChara】"
CLOTHES_SLOTS = ["top", "bottom", "bra", "shorts", "gloves", "panst", "socks", "shoes_inner", "shoes_outer"]
OUTFIT_NAMES = ["School", "Going home", "Gym", "Swimsuit", "Club", "Casual", "Sleepwear"]
ACCESSORY_NONE = 120
# Accessory type ids (ChaListDefine.CategoryNo ao_*): 121 hair, 122 head, 123 face, 124 neck, 125 body,
# 126 waist, 127 leg, 128 arm, 129 hand, 130 crotch.
ACCESSORY_TYPES = {121: "hair", 122: "head", 123: "face", 124: "neck", 125: "body", 126: "waist",
                   127: "leg", 128: "arm", 129: "hand", 130: "crotch"}
HEAD_PARENTS = ("a_n_hair", "a_n_head", "a_n_megane", "a_n_earrings", "a_n_nose", "a_n_mouth")


class CardError(Exception):
    pass


# ---- MessagePack (decode only) -------------------------------------------------------------------

def unpack(b: bytes, i: int = 0):
    t = b[i]
    if t <= 0x7F:
        return t, i + 1
    if t >= 0xE0:
        return t - 256, i + 1
    if 0x80 <= t <= 0x8F:
        return _map(b, i + 1, t & 15)
    if 0x90 <= t <= 0x9F:
        return _array(b, i + 1, t & 15)
    if 0xA0 <= t <= 0xBF:
        n = t & 31
        return b[i + 1:i + 1 + n].decode("utf-8", "replace"), i + 1 + n
    if t == 0xC0:
        return None, i + 1
    if t == 0xC2:
        return False, i + 1
    if t == 0xC3:
        return True, i + 1
    if t in (0xC4, 0xC5, 0xC6):
        w = {0xC4: 1, 0xC5: 2, 0xC6: 4}[t]
        n = int.from_bytes(b[i + 1:i + 1 + w], "big")
        s = i + 1 + w
        return bytes(b[s:s + n]), s + n
    if t in (0xC7, 0xC8, 0xC9):
        w = {0xC7: 1, 0xC8: 2, 0xC9: 4}[t]
        n = int.from_bytes(b[i + 1:i + 1 + w], "big")
        s = i + 1 + w + 1
        return ("ext", b[i + 1 + w], bytes(b[s:s + n])), s + n
    if t == 0xCA:
        return struct.unpack(">f", b[i + 1:i + 5])[0], i + 5
    if t == 0xCB:
        return struct.unpack(">d", b[i + 1:i + 9])[0], i + 9
    if t in (0xCC, 0xCD, 0xCE, 0xCF):
        w = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}[t]
        return int.from_bytes(b[i + 1:i + 1 + w], "big"), i + 1 + w
    if t in (0xD0, 0xD1, 0xD2, 0xD3):
        w = {0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8}[t]
        return int.from_bytes(b[i + 1:i + 1 + w], "big", signed=True), i + 1 + w
    if t in (0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
        n = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}[t]
        return ("ext", b[i + 1], bytes(b[i + 2:i + 2 + n])), i + 2 + n
    if t in (0xD9, 0xDA, 0xDB):
        w = {0xD9: 1, 0xDA: 2, 0xDB: 4}[t]
        n = int.from_bytes(b[i + 1:i + 1 + w], "big")
        s = i + 1 + w
        return b[s:s + n].decode("utf-8", "replace"), s + n
    if t in (0xDC, 0xDD):
        w = {0xDC: 2, 0xDD: 4}[t]
        return _array(b, i + 1 + w, int.from_bytes(b[i + 1:i + 1 + w], "big"))
    if t in (0xDE, 0xDF):
        w = {0xDE: 2, 0xDF: 4}[t]
        return _map(b, i + 1 + w, int.from_bytes(b[i + 1:i + 1 + w], "big"))
    raise CardError(f"Unknown MessagePack type 0x{t:02x} at byte {i}")


def _array(b, i, n):
    out = []
    for _ in range(n):
        v, i = unpack(b, i)
        out.append(v)
    return out, i


def _map(b, i, n):
    out = {}
    for _ in range(n):
        k, i = unpack(b, i)
        v, i = unpack(b, i)
        try:
            out[k] = v
        except TypeError:
            out[repr(k)] = v
    return out, i


# ---- Card model ----------------------------------------------------------------------------------

@dataclass
class Accessory:
    slot: int
    type: int
    id: int
    parent: str
    mod: str | None = None

    @property
    def type_name(self) -> str:
        return ACCESSORY_TYPES.get(self.type, str(self.type))

    @property
    def on_head(self) -> bool:
        return self.parent.startswith(HEAD_PARENTS)


@dataclass
class Outfit:
    index: int
    name: str
    clothes: dict[str, int]
    sub_parts: list[int]
    accessories: list[Accessory]
    mods: dict[str, str] = field(default_factory=dict)  # card property -> mod id


@dataclass
class ModUse:
    mod_id: str
    name: str
    author: str
    properties: list[str]

    @property
    def outfits(self) -> set[int]:
        used = set()
        for p in self.properties:
            if p.startswith("outfit") and "." in p:
                used.add(int(p[len("outfit"):p.index(".")]))
        return used

    @property
    def character_wide(self) -> bool:
        return any(not p.startswith("outfit") for p in self.properties)


@dataclass
class Card:
    path: Path
    key: str  # short content hash, names the card's work folder
    first_name: str
    last_name: str
    profile_text: str
    authors: list[str]
    outfits: list[Outfit]
    mods: list[ModUse]
    picture: bytes
    material_editor_textures: int
    plugin_data_sizes: dict[str, int]

    @property
    def display_name(self) -> str:
        return " ".join(p for p in (self.last_name, self.first_name) if p) or self.path.stem


def _read_string(data: bytes, i: int):
    n = 0
    shift = 0
    while True:
        c = data[i]
        i += 1
        n |= (c & 0x7F) << shift
        shift += 7
        if not c & 0x80:
            break
    return data[i:i + n].decode("utf-8", "replace"), i + n


def _size(o) -> int:
    if isinstance(o, (bytes, str)):
        return len(o)
    if isinstance(o, dict):
        return sum(_size(k) + _size(v) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return sum(_size(v) for v in o)
    return 8


def load_card(path: str | Path) -> Card:
    path = Path(path)
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise CardError(f"{path.name} is not a PNG file")
    end = data.find(b"IEND")
    if end < 0:
        raise CardError(f"{path.name} has no PNG end chunk")
    pos = end + 8
    picture = data[:pos]
    if len(data) < pos + 16:
        raise CardError(f"{path.name} is a plain picture, not a character card")
    pos += 4  # product number
    mark, pos = _read_string(data, pos)
    if mark != CARD_MARK:
        raise CardError(f"{path.name} is not a Koikatsu character card (found {mark!r})")
    _, pos = _read_string(data, pos)  # version
    face_len = struct.unpack_from("<i", data, pos)[0]
    pos += 4 + face_len
    header_len = struct.unpack_from("<i", data, pos)[0]
    pos += 4
    header, _ = unpack(data[pos:pos + header_len])
    pos += header_len + 8
    blocks = {b["name"]: data[pos + b["pos"]:pos + b["pos"] + b["size"]] for b in header["lstInfo"]}

    parameter, _ = unpack(blocks["Parameter"])
    extended = unpack(blocks["KKEx"])[0] if "KKEx" in blocks else {}

    def plugin(name):
        entry = extended.get(name)
        return entry[1] if isinstance(entry, list) and len(entry) > 1 and isinstance(entry[1], dict) else {}

    # Mods the card's items come from (the Sideloader's resolve info).
    uses: dict[str, ModUse] = {}
    by_property: dict[str, str] = {}
    for raw in plugin("com.bepis.sideloader.universalautoresolver").get("info") or []:
        info = unpack(raw)[0] if isinstance(raw, bytes) else raw
        mod_id = info.get("ModID") or info.get("GUID")
        if not mod_id:
            continue
        prop = str(info.get("Property"))
        use = uses.setdefault(mod_id, ModUse(mod_id, str(info.get("Name") or ""), str(info.get("Author") or ""), []))
        use.properties.append(prop)
        by_property[prop] = mod_id

    outfit_names = dict(enumerate(OUTFIT_NAMES))
    more = plugin("com.deathweasel.bepinex.moreoutfits").get("CoordinateNames")
    if isinstance(more, bytes):
        for k, v in unpack(more)[0].items():
            outfit_names[int(k)] = str(v)

    outfits = []
    coordinates, _ = unpack(blocks["Coordinate"])
    for index, raw in enumerate(coordinates):
        n = struct.unpack_from("<i", raw, 0)[0]
        clothes, _ = unpack(raw[4:4 + n])
        offset = 4 + n
        n2 = struct.unpack_from("<i", raw, offset)[0]
        accessory, _ = unpack(raw[offset + 4:offset + 4 + n2])
        prefix = f"outfit{index}."
        accessories = []
        for slot, part in enumerate(accessory["parts"]):
            if part.get("type", ACCESSORY_NONE) == ACCESSORY_NONE:
                continue
            mod = by_property.get(f"{prefix}accessory{slot}.ChaFileAccessory.PartsInfo.id")
            accessories.append(Accessory(slot, part["type"], part["id"], part.get("parentKey") or "", mod))
        outfits.append(Outfit(
            index=index,
            name=outfit_names.get(index, f"Outfit {index}"),
            clothes=dict(zip(CLOTHES_SLOTS, [p.get("id") for p in clothes["parts"]])),
            sub_parts=list(clothes.get("subPartsId") or []),
            accessories=accessories,
            mods={p[len(prefix):]: m for p, m in by_property.items() if p.startswith(prefix)},
        ))

    authors = plugin("marco.authordata").get("Authors")
    authors = [str(a) for a in unpack(authors)[0]] if isinstance(authors, bytes) else []
    textures = plugin("com.deathweasel.bepinex.materialeditor").get("TextureDictionary")
    texture_count = len(unpack(textures)[0]) if isinstance(textures, bytes) else 0

    return Card(
        path=path,
        key=hashlib.sha1(data).hexdigest()[:12],
        first_name=str(parameter.get("firstname") or ""),
        last_name=str(parameter.get("lastname") or ""),
        profile_text=str(plugin("KK_Profile").get("ProfileText") or ""),
        authors=authors,
        outfits=outfits,
        mods=sorted(uses.values(), key=lambda u: u.mod_id.lower()),
        picture=picture,
        material_editor_textures=texture_count,
        plugin_data_sizes={k: _size(v) for k, v in extended.items()},
    )


def describe(card: Card) -> str:
    lines = [f"{card.display_name}  ({card.path.name}, key {card.key})"]
    if card.authors:
        lines.append("  authors: " + ", ".join(card.authors))
    if card.profile_text.strip():
        lines.append("  profile: " + " / ".join(s for s in card.profile_text.splitlines() if s.strip()))
    lines.append(f"  MaterialEditor textures: {card.material_editor_textures}, mods referenced: {len(card.mods)}")
    for o in card.outfits:
        worn = {k: v for k, v in o.clothes.items() if v}
        head = sum(1 for a in o.accessories if a.on_head)
        lines.append(f"  [{o.index}] {o.name}: clothes {worn} sub {o.sub_parts}; "
                     f"{len(o.accessories)} accessories ({head} on the head)")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(describe(load_card(sys.argv[1])))
