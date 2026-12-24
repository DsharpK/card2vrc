"""Card in, .unitypackage out. The one function the command line and the window both call."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

from . import assemble, cover, game_export, heel, modcheck, recipe, report, sway, unity_build, verify
from .bundle import Bundle
from .card import load_card
from .fit import Fitter
from .profile import Profile
from .settings import ROOT, load as load_settings, work_dir

DEFAULT_OVERRIDES = {
    "_help": "Change a value, save, and run the tool again on the same card. The game is not started again.",
    "outfits": None,
    "look": "avatar",
    "texture_max": 2048,
    "margin_mm": 1.5,
    "heel": "auto",
    "floor": "auto",
    "pose_check": True,
    "shrink": "ask",
    "sway_check": True,
    "skip_meshes": [],
    "kinds": {},
    "sway": {},
}


def safe_name(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z가-힣ぁ-んァ-ヶ一-龥_-]+", "_", text).strip("_")
    return cleaned or "character"


def convert(card_path: str | Path, out_dir: str | Path, *, profile_name: str | None = None,
            outfits: list[int] | None = None, force_export: bool = False, previews: bool = True,
            shrink: str | None = None, ask_shrink: Callable[[list[dict]], bool] | None = None,
            heel_state: str | None = None, sway_check: bool = True, log: Callable[[str], None] = print) -> dict:
    """Convert a card. Returns {"package", "report", "folder", "warnings"}.

    shrink: "ask" | "yes" | "no" - whether the avatar's own body may be shrunk where its skin still comes
    through after the pose check (default: what overrides.json says, "ask"). ask_shrink is called with the
    proposals when the answer is "ask"; without it the answer is no.
    heel_state: "auto" | "flat" | "low" | "high" | "keep" for every outfit of this run (default: overrides.json)."""
    started = time.time()
    settings = load_settings()
    card = load_card(card_path)
    work = work_dir(settings, card.key)
    log(f"Card: {card.display_name} — {len(card.outfits)} outfits")

    installed = modcheck.installed_mods(Path(settings["game_dir"]) / "mods", Path(settings["work_dir"]) / "mods_index.json")
    missing = modcheck.missing_mods(card, installed)
    for item in missing:
        log("Missing mod: " + item.describe())

    bundle_dir = game_export.export_card(card, settings, work / "export", all_outfits=True, log=log, force=force_export)
    bundle = Bundle(bundle_dir)
    name = safe_name(bundle.name or card.display_name)
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)

    overrides_path = folder / "overrides.json"
    if overrides_path.exists():
        overrides = {**DEFAULT_OVERRIDES, **json.loads(overrides_path.read_text(encoding="utf-8"))}
        log(f"Using your settings from {overrides_path}")
    else:
        overrides = dict(DEFAULT_OVERRIDES)
        overrides_path.write_text(json.dumps(overrides, ensure_ascii=False, indent=2), encoding="utf-8")

    profile = Profile(ROOT / "profiles" / (profile_name or settings["default_profile"]))
    fitters: dict[str, Fitter] = {}

    def fitter_for(shapes: dict) -> Fitter:
        # One fitter per body state: the avatar's foot at another heel height is another body to fit to.
        key = json.dumps(shapes, sort_keys=True)
        if key not in fitters:
            state = Profile(profile.folder, shapes) if shapes else profile
            fitters[key] = Fitter(bundle, state, log if not fitters else (lambda text: None))
        return fitters[key]

    fitter_for({})
    count = len(bundle.manifest.get("outfits", [])) or len(list((bundle_dir / "outfits").iterdir()))
    wanted = outfits if outfits is not None else overrides.get("outfits")
    indices = [i for i in (wanted if wanted is not None else range(count)) if 0 <= i < count]

    entries, fitted_outfits, prepared, proposals = [], [], [], []
    for index in indices:
        # "heel": one word for every outfit, or {"0": "high", "2": "keep"} per outfit.
        heel_wanted = heel_state or overrides.get("heel", "auto")
        if isinstance(heel_wanted, dict):
            heel_wanted = heel_wanted.get(str(index), heel_wanted.get("default", "auto"))
        foot = heel.choose(fitter_for({}), index, heel_wanted)
        fitted = fitter_for(foot["shapes"]).fit_outfit(index, margin=overrides["margin_mm"] / 1000.0,
                                                      skip=set(overrides["skip_meshes"]), kinds=overrides["kinds"])
        if not fitted.meshes:
            log(f"Outfit {index}: nothing to convert, skipped.")
            continue
        log(f"Outfit {index}: {len(fitted.meshes)} parts fitted.")
        groups = assemble.groups(fitted)
        heel.mark(fitted, groups, foot)
        ground = heel.floor(fitted, foot)
        foot["floor"] = ground
        # The avatar is lowered (or raised) so that the shoes stand on the ground: a Modular Avatar Floor Adjuster.
        foot["adjust_floor"] = bool(ground and overrides.get("floor", "auto") == "auto" and abs(ground["y"]) >= 0.003)
        if foot["note"]:
            log(f"  feet: {foot['note']}" + (f"; soles {ground['y'] * 1000:+.0f} mm from the floor" if ground else ""))
        checked = None
        if overrides.get("pose_check", True):
            checked = verify.run(fitted, log)
            for proposal in cover.plan(fitted, groups, checked.through):
                proposals.append(dict(proposal, outfit=index))
        entries.append({"name": f"{name}_{index:02d}", "label": f"{name} {index}", "index": index, "foot": foot,
                        "recipe": str(work / "fit" / f"outfit_{index:02d}")})
        fitted_outfits.append(fitted)
        prepared.append((groups, checked))
    if not entries:
        raise RuntimeError("No outfit of this card produced anything to convert.")

    # Last resort, and only with a yes: shrink the avatar's own body where skin still comes through.
    decision = shrink or overrides.get("shrink", "ask")
    use_shrink = False
    if proposals:
        if decision == "ask":
            use_shrink = bool(ask_shrink(proposals)) if ask_shrink else False
            if not ask_shrink:
                log("Skin still comes through in places that shrinking the avatar's body would hide; not used "
                    "because nobody could be asked (see the report, or run with --shrink yes).")
        else:
            use_shrink = decision == "yes"
        log(f"Body shrink shapes: {'used' if use_shrink else 'not used'} ({len(proposals)} proposed).")
    for entry, fitted, (groups, checked) in zip(entries, fitted_outfits, prepared):
        if use_shrink:
            cover.apply(groups)
        recipe_dir = Path(entry["recipe"])
        if recipe_dir.exists():
            shutil.rmtree(recipe_dir)
        recipe.write(fitted, recipe_dir, overrides, groups=groups, checked=checked.summary() if checked else None,
                     foot=entry["foot"])

    preview_dir = folder / "preview"
    if previews:
        for entry in entries:
            target = preview_dir / f"{entry['index']:02d}"
            command = [settings["blender_exe"], "-b", "--factory-startup", "--python", str(ROOT / "blender" / "preview_fit.py"),
                       "--", entry["recipe"], str(profile.folder), str(target), "900", "clothes,hair,accessory", "brief"]
            try:
                subprocess.run(command, capture_output=True, timeout=600, check=False)
            except (OSError, subprocess.TimeoutExpired) as error:
                log(f"Preview of outfit {entry['index']} was not rendered: {error}")
        log("Preview pictures rendered.")

    package = folder / f"{name}.unitypackage"
    job = {
        "package_root": f"{settings.get('package_root', 'Assets/_KK2VRC')}/{name}",
        "output": str(package),
        "texture_max": int(overrides["texture_max"]), "look": overrides["look"],
        "outfits": [{k: v for k, v in e.items() if k in ("name", "label", "recipe")} for e in entries],
        "reference": {"cloth": unity_build.reference_look(profile, "cloth"), "hair": unity_build.reference_look(profile, "hair")},
    }
    result = unity_build.run_builder(settings, job, work / "unity", log)
    swayed = None
    if overrides.get("sway_check", True) and sway_check:
        def rebuild() -> None:
            nonlocal result
            result = unity_build.run_builder(settings, job, work / "unity", log)

        swayed = sway.for_package(settings, result, {e["name"]: e["recipe"] for e in entries}, work / "sway", rebuild, log,
                                  folder, profile_name)
    unity_build.stable_guids(package, name)
    report_path = report.write(folder, card, bundle, profile, entries, fitted_outfits, result, missing, overrides,
                               time.time() - started, shrink={"proposals": proposals, "used": use_shrink}, swayed=swayed)
    log(f"Done in {time.time() - started:.0f} s: {package}")
    return {"package": package, "report": report_path, "folder": folder, "warnings": result.get("warnings", []),
            "shrink": {"proposals": proposals, "used": use_shrink}, "sway": swayed}
