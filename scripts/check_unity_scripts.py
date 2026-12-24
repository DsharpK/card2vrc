"""Compile Unity editor scripts offline to catch errors before they reach a Unity project.

    python scripts/check_unity_scripts.py <folder with .cs files> [project whose Library/ScriptAssemblies to reference]

Nothing is written into the Unity project; the output assembly goes to build/unity_check.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    folder = Path(sys.argv[1])
    project = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    data = Path(settings["unity_editor"]).parent / "Data"
    refs = [data / "NetStandard" / "ref" / "2.1.0" / "netstandard.dll"]
    refs += sorted((data / "Managed" / "UnityEngine").glob("*.dll"))
    # Assemblies built against the old framework name their types by "mscorlib"; these forward them.
    refs += sorted((data / "NetStandard" / "compat" / "2.1.0" / "shims" / "netfx").glob("*.dll"))
    refs += [data / "Managed" / "Newtonsoft.Json.dll"]
    if project:
        seen = {r.name.lower() for r in refs}
        for dll in sorted((project / "Library" / "ScriptAssemblies").glob("*.dll")):
            if dll.name.lower() not in seen and not dll.name.startswith("KK2VRC"):
                refs.append(dll)
        # The VRChat SDK ships as prebuilt assemblies inside its packages.
        wanted = ("VRCSDK3A.dll", "VRCSDKBase.dll", "VRC.Dynamics.dll", "VRC.SDK3.Dynamics.PhysBone.dll",
                  "VRC.SDK3.Dynamics.Contact.dll", "VRC.Utility.dll", "VRCCore-Standalone.dll")
        for dll in sorted((project / "Packages").glob("com.vrchat.*/**/*.dll")):
            if dll.name in wanted and dll.name.lower() not in seen:
                seen.add(dll.name.lower())
                refs.append(dll)
    out = ROOT / "build" / "unity_check"
    out.mkdir(parents=True, exist_ok=True)
    rsp = out / "check.rsp"
    lines = ["-noconfig", "-nostdlib+", "-target:library", "-langversion:9.0", "-nullable:disable",
             "-define:UNITY_EDITOR;UNITY_2022_3_OR_NEWER;UNITY_2022_3", "-nowarn:1701,1702,0618,0649",
             f'-out:"{out / "check.dll"}"']
    lines += [f'-r:"{r}"' for r in refs]
    lines += [f'"{s}"' for s in sorted(folder.rglob("*.cs"))]
    rsp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run([str(data / "NetCoreRuntime" / "dotnet.exe"), "exec", str(data / "DotNetSdkRoslyn" / "csc.dll"),
                           "-preferreduilang:en-US", f"@{rsp}"], capture_output=True, text=True, errors="replace")
    text = (proc.stdout + proc.stderr).strip()
    problems = [line for line in text.splitlines() if ": error " in line or ": warning " in line]
    print("\n".join(problems) if problems else "no errors or warnings")
    sys.exit(1 if any(": error " in p for p in problems) else 0)


if __name__ == "__main__":
    main()
