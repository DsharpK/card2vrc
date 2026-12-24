"""Build the KKBP game exporter plugin from the reviewed source checkout.

Uses the C# compiler that ships inside the Unity editor, and references the
assemblies of the local game install. Nothing is downloaded.

    python scripts/build_exporter.py            build only
    python scripts/build_exporter.py --deploy   build, then copy into the game's BepInEx/plugins/KKBP
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_settings():
    data = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    for key in ("unity_builder_project", "kkbp_source", "work_dir"):     # relative = inside this folder
        if isinstance(data.get(key), str) and not Path(data[key]).is_absolute():
            data[key] = (ROOT / data[key]).as_posix()
    return data


def game_running(exe_name: str) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe_name}", "/NH"],
                         capture_output=True, text=True).stdout
    return exe_name.lower() in out.lower()


def build(settings) -> Path:
    src = Path(settings["kkbp_source"])
    game = Path(settings["game_dir"])
    unity_data = Path(settings["unity_editor"]).parent / "Data"
    dotnet = unity_data / "NetCoreRuntime" / "dotnet.exe"
    csc = unity_data / "DotNetSdkRoslyn" / "csc.dll"
    managed = game / "Koikatu_Data" / "Managed"

    out_dir = ROOT / "build" / "kkbp_exporter"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dll = out_dir / "KKBP.Exporter.KK.dll"

    version = (src / "VERSION").read_text(encoding="utf-8").strip()
    if version != settings["kkbp_version"]:
        raise SystemExit(f"KKBP source is {version}, settings pin {settings['kkbp_version']}. "
                         "Review the new source before changing the pin.")
    plugin_version = ".".join(str(int(p)) for p in version.split("."))
    version_cs = out_dir / "ExporterVersion.g.cs"
    version_cs.write_text(
        'namespace KKBP.Exporter { internal static class ExporterVersion { '
        f'public const string Value = "{version}"; public const string Plugin = "{plugin_version}"; }} }}\n',
        encoding="utf-8")

    sources = sorted((src / "exporters" / "kk" / "src").glob("*.cs"))
    sources += sorted((src / "exporters" / "core" / "src").rglob("*.cs"))
    sources.append(version_cs)

    refs = [
        managed / "mscorlib.dll", managed / "System.dll", managed / "System.Core.dll",
        managed / "UnityEngine.dll", managed / "UnityEngine.UI.dll",
        managed / "Assembly-CSharp.dll", managed / "Assembly-CSharp-firstpass.dll",
        game / "BepInEx" / "core" / "BepInEx.dll", game / "BepInEx" / "core" / "0Harmony.dll",
        game / "BepInEx" / "plugins" / "KKAPI.dll",
    ]
    for r in refs:
        if not r.exists():
            raise SystemExit(f"Missing reference assembly: {r}")

    resources = [
        (src / "contract" / "expressions" / "kk.json", "KKBP.Expressions.json"),
        (src / "exporters" / "kk" / "shader-properties.json", "KKBP.ShaderProperties.json"),
    ]

    rsp = out_dir / "build.rsp"
    lines = ["-noconfig", "-nostdlib+", "-target:library", "-optimize+", "-debug:embedded",
             "-langversion:latest", "-nullable:disable", "-define:KK;NET35;TRACE",
             "-nowarn:1701,1702", f'-out:"{out_dll}"']
    lines += [f'-r:"{r}"' for r in refs]
    lines += [f'-resource:"{p}",{name}' for p, name in resources]
    lines += [f'"{s}"' for s in sources]
    rsp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    proc = subprocess.run([str(dotnet), "exec", str(csc), f"@{rsp}"], capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0 or not out_dll.exists():
        raise SystemExit(f"Compiler failed with exit code {proc.returncode}")
    digest = hashlib.sha256(out_dll.read_bytes()).hexdigest()
    print(f"Built {out_dll} ({out_dll.stat().st_size} bytes, sha256 {digest}) from {len(sources)} source files")
    return out_dll


def deploy(settings, dll: Path):
    if game_running(settings["game_exe"]):
        raise SystemExit("The game is running. Close it before deploying the plugin.")
    target = Path(settings["game_dir"]) / "BepInEx" / "plugins" / "KKBP"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dll, target / dll.name)
    print(f"Deployed to {target / dll.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", action="store_true")
    args = ap.parse_args()
    settings = load_settings()
    dll = build(settings)
    if args.deploy:
        deploy(settings, dll)


if __name__ == "__main__":
    main()
