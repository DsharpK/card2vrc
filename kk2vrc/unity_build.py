"""Turn fitted outfits into a .unitypackage by running Unity in batch mode on the builder project."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
BUILDER_PACKAGES = ["com.vrchat.base", "com.vrchat.avatars", "nadena.dev.ndmf", "nadena.dev.modular-avatar", "jp.lilxyzw.liltoon"]
SKIP_SETTINGS = {"McpUnitySettings.json", "Packages", "AvatarOptimizerSettings.asset"}
ASMDEF = {
    "name": "KK2VRC.Builder.Editor",
    "references": ["lilToon.Editor", "nadena.dev.modular-avatar.core"],
    "includePlatforms": ["Editor"],
    "autoReferenced": False,
}
# What of the avatar's reference material carries over: how light, shadow, rim and outline behave.
LOOK_PREFIXES = ("_UseShadow", "_Shadow", "_UseRim", "_Rim", "_Outline", "_LightMinLimit", "_LightMaxLimit",
                 "_MonochromeLighting", "_AsUnlit", "_VertexLightStrength", "_LightDirectionOverride",
                 "_BackfaceForceShadow", "_UseBacklight", "_Backlight")
LOOK_EXCLUDE = re.compile(r"Stencil|Blend|ZWrite|ZTest|ZClip|Cull|ColorMask|AlphaToMask|Offset|Tex|Mask|_ST$|ScrollRotate|HSVG")


def reference_look(profile, kind: str) -> dict | None:
    """Numbers copied from the avatar's own material so the outfit is lit and outlined the same way."""
    key = profile.config.get("reference_materials", {}).get(kind)
    material = profile.data["materials"].get(key) if key else None
    if material is None:
        return None
    look = {"floats": {}, "colors": {}, "vectors": {}, "outline": "Outline" in material.get("shader", "")}
    for name, prop in material["properties"].items():
        if not name.startswith(LOOK_PREFIXES) or LOOK_EXCLUDE.search(name):
            continue
        if prop["type"] == "float":
            look["floats"][name] = prop["value"]
        elif prop["type"] == "color":
            look["colors"][name] = prop["value"]
        elif prop["type"] == "vector":
            look["vectors"][name] = prop["value"]
    return look


def ensure_builder(settings: dict, log: Callable[[str], None] = print) -> Path:
    """Create the builder project on first use, from packages already installed in the avatar project."""
    project = Path(settings["unity_builder_project"])
    marker = project / "ProjectSettings" / "ProjectVersion.txt"
    if not marker.exists():
        source = Path(settings["avatar_project"])
        log(f"Creating the builder project from the packages in {source} (first run only).")
        (project / "Assets").mkdir(parents=True, exist_ok=True)
        for name in BUILDER_PACKAGES:
            if not (source / "Packages" / name).is_dir():
                raise FileNotFoundError(f"The avatar project has no package '{name}'; the builder needs it.")
            target = project / "Packages" / name
            if not target.exists():
                shutil.copytree(source / "Packages" / name, target)
        lock = json.loads((source / "Packages" / "packages-lock.json").read_text(encoding="utf-8"))["dependencies"]
        wanted: dict[str, str] = {}
        for name in BUILDER_PACKAGES:
            package = json.loads((project / "Packages" / name / "package.json").read_text(encoding="utf-8-sig"))
            for dependency in package.get("dependencies", {}):
                wanted[dependency] = lock.get(dependency, {}).get("version", package["dependencies"][dependency])
        for name, entry in lock.items():
            if entry.get("source") == "builtin":
                wanted[name] = entry["version"]
        (project / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": dict(sorted(wanted.items()))}, indent=2), encoding="utf-8")
        (project / "ProjectSettings").mkdir(exist_ok=True)
        for item in (source / "ProjectSettings").iterdir():
            if item.name not in SKIP_SETTINGS and item.is_file():
                shutil.copy2(item, project / "ProjectSettings" / item.name)
    scripts = project / "Assets" / "KK2VRCBuilder" / "Editor"
    scripts.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "unity_scripts" / "builder").glob("*.cs"):
        target = scripts / source.name
        if not target.exists() or target.read_bytes() != source.read_bytes():
            shutil.copy2(source, target)
    asmdef = scripts / "KK2VRC.Builder.Editor.asmdef"
    text = json.dumps(ASMDEF, indent=2)
    if not asmdef.exists() or asmdef.read_text(encoding="utf-8") != text:
        asmdef.write_text(text, encoding="utf-8")
    return project


def run_builder(settings: dict, job: dict, work: Path, log: Callable[[str], None] = print, timeout: int = 2400) -> dict:
    project = ensure_builder(settings, log)
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    job = dict(job, output=str(Path(job["output"]).resolve()),
               outfits=[dict(o, recipe=str(Path(o["recipe"]).resolve())) for o in job["outfits"]])
    job_path, result_path, log_path = work / "build_job.json", work / "build_result.json", work / "unity_build.log"
    job = dict(job, result=str(result_path))
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    result_path.unlink(missing_ok=True)
    lock = project / "Temp" / "UnityLockfile"
    command = [settings["unity_editor"], "-batchmode", "-projectPath", str(project),
               "-executeMethod", "KK2VRC.Builder.PackageBuilder.Run", "-kk2vrcJob", str(job_path),
               "-logFile", str(log_path), "-quit"]
    log("Building the package in Unity (the first run imports the SDK and takes a few minutes).")
    started = time.time()
    process = subprocess.Popen(command)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError(f"Unity did not finish within {timeout // 60} minutes. See {log_path}")
    if not result_path.exists():
        tail = ""
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            errors = [line for line in lines if "error CS" in line or "KK2VRC" in line or "Exception" in line]
            tail = "\n".join((errors or lines)[-15:])
        raise RuntimeError(f"Unity exited with code {process.returncode} without a result. Lock file: {lock.exists()}.\n{tail}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("state") != "succeeded":
        raise RuntimeError("The Unity build failed:\n" + result.get("error", "unknown error"))
    log(f"Unity build finished in {time.time() - started:.0f} s.")
    return result


def stable_guids(package: Path, salt: str) -> int:
    """Give every asset in the package an id that depends only on its path.

    Unity makes new random ids on every build; with those, importing a rebuilt package would add
    second copies instead of replacing the first ones."""
    with tarfile.open(package, "r:gz") as tar:
        members = {m.name: (m, tar.extractfile(m).read() if m.isfile() else None) for m in tar.getmembers()}
    mapping: dict[bytes, bytes] = {}
    for name, (member, data) in members.items():
        if name.endswith("/pathname"):
            old = name.split("/")[-2]
            path = data.decode("utf-8").splitlines()[0]
            mapping[old.encode()] = hashlib.md5(f"{salt}|{path}".encode("utf-8")).hexdigest().encode()
    pattern = re.compile(rb"\b(" + b"|".join(re.escape(k) for k in mapping) + rb")\b") if mapping else None
    # Files must carry the time of this build: Unity decides by time and size whether an asset it already
    # has was changed, so with a fixed time a re-imported mesh would keep its old shape until a restart.
    stamp = int(time.time())
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as zipped, tarfile.open(fileobj=zipped, mode="w") as out:
        for name, (member, data) in sorted(members.items()):
            parts = name.split("/")
            index = next((i for i, part in enumerate(parts) if part.encode() in mapping), None)
            if index is None:
                continue
            parts[index] = mapping[parts[index].encode()].decode()
            info = tarfile.TarInfo("/".join(parts))
            info.type, info.mode, info.mtime = member.type, member.mode, stamp
            if data is None:
                out.addfile(info)
                continue
            is_text = name.endswith("/asset.meta") or (name.endswith("/asset") and data[:5] == b"%YAML")
            if is_text and pattern is not None:
                data = pattern.sub(lambda m: mapping[m.group(1)], data)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
    package.write_bytes(buffer.getvalue())
    return len(mapping)
