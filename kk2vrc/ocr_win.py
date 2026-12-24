"""Reading text in a picture with the OCR that comes with Windows (Windows.Media.Ocr), without extra packages.

Python has no direct door to WinRT without a package, but Windows PowerShell 5.1 (powershell.exe, part of
every Windows 10/11) can load WinRT types. So one hidden PowerShell process is started per call: it gets a
small request file (which pictures, which languages), runs the recognizer and writes the words with their
boxes into a text file that is read back here. Everything stays on this PC.

Nothing here raises when OCR cannot be used (no powershell.exe, language not installed, a script policy):
`recognize` then returns `available = False` and a sentence saying why, and the caller goes on without text.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MAX_SIDE = 8000    # Windows refuses pictures over OcrEngine.MaxImageDimension (10000); stay well below

# The script is passed as -EncodedCommand, so no file has to be allowed by the execution policy.
# Output: one line per record, tab separated, so that no JSON has to be built in PowerShell (slow in 5.1):
#   J <job index> <language> <status>      status: ok | missing (language not installed) | error:<text>
#   L                                      a new line of text starts
#   W <x> <y> <width> <height> <text>      one word of that line (for Japanese: usually one character)
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($operation, [Type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    $task.Wait(-1) | Out-Null
    $task.Result
}
$request = [System.IO.File]::ReadAllText($env:KK2VRC_OCR_REQUEST, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
$text = New-Object System.Text.StringBuilder
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$index = 0
foreach ($job in $request.jobs) {
    try {
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($job.file)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    } catch {
        foreach ($language in $job.languages) { [void]$text.AppendLine("J`t$index`t$language`terror:" + ($_.Exception.GetBaseException().Message -replace '\s+', ' ')) }
        $index += 1
        continue
    }
    foreach ($language in $job.languages) {
        try {
            $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($language))
            if ($null -eq $engine) { [void]$text.AppendLine("J`t$index`t$language`tmissing"); continue }
            $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            [void]$text.AppendLine("J`t$index`t$language`tok")
            foreach ($line in $result.Lines) {
                [void]$text.AppendLine('L')
                foreach ($word in $line.Words) {
                    $box = $word.BoundingRect
                    [void]$text.AppendLine([string]::Format($culture, "W`t{0:0.#}`t{1:0.#}`t{2:0.#}`t{3:0.#}`t{4}", $box.X, $box.Y, $box.Width, $box.Height, ($word.Text -replace '\s+', ' ')))
                }
            }
        } catch {
            [void]$text.AppendLine("J`t$index`t$language`terror:" + ($_.Exception.GetBaseException().Message -replace '\s+', ' '))
        }
    }
    $index += 1
}
[System.IO.File]::WriteAllText($request.output, $text.ToString(), (New-Object System.Text.UTF8Encoding($false)))
"""


def _powershell() -> str | None:
    """Windows PowerShell 5.1: PowerShell 7 (pwsh) cannot load WinRT types this way."""
    root = os.environ.get("SystemRoot", r"C:\Windows")
    for candidate in (Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe",
                      Path(root) / "Sysnative" / "WindowsPowerShell" / "v1.0" / "powershell.exe"):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("powershell.exe") or shutil.which("powershell")


def recognize(pictures, languages=("ja", "ko"), timeout: float = 180.0) -> dict:
    """The words Windows reads in each picture, per language.

    `pictures` are PIL images (or paths). Returns
        {"available": bool, "reason": str, "languages": [those that worked], "missing": [those not installed],
         "results": [ {language: [ [ {"text": str, "box": (x0, y0, x1, y1)}, ... one line ], ... ]} per picture ]}
    Boxes are in the pixels of the picture given. A picture larger than Windows accepts is the caller's
    problem (see MAX_SIDE): it is reported as an error for that picture, not silently shrunk.
    """
    answer = {"available": False, "reason": "", "languages": [], "missing": [], "results": [{} for _ in pictures]}
    if os.name != "nt":
        answer["reason"] = "Windows가 아니어서 Windows OCR을 쓸 수 없습니다"
        return answer
    shell = _powershell()
    if not shell:
        answer["reason"] = "powershell.exe를 찾지 못했습니다"
        return answer
    folder = Path(tempfile.mkdtemp(prefix="kk2vrc_ocr_"))
    try:
        jobs = []
        for index, picture in enumerate(pictures):
            if isinstance(picture, (str, Path)):
                path = Path(picture).resolve()
            else:
                path = folder / f"{index}.png"
                picture.convert("RGB").save(path, compress_level=1)
            jobs.append({"file": str(path), "languages": list(languages)})
        request, output = folder / "request.json", folder / "words.txt"
        request.write_text(json.dumps({"jobs": jobs, "output": str(output)}, ensure_ascii=False), encoding="utf-8")
        encoded = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode("ascii")
        environment = dict(os.environ, KK2VRC_OCR_REQUEST=str(request))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            done = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
                                  capture_output=True, timeout=timeout, env=environment, creationflags=flags)
        except subprocess.TimeoutExpired:
            # not str(error): it holds the whole command line, 8,000 characters of encoded script
            answer["reason"] = f"Windows OCR이 {timeout:g}초 안에 끝나지 않았습니다"
            return answer
        except OSError as error:
            answer["reason"] = f"PowerShell을 실행하지 못했습니다: {error}"
            return answer
        if not output.is_file():
            message = (done.stderr or b"").decode("utf-8", "replace").strip() or (done.stdout or b"").decode("utf-8", "replace").strip()
            answer["reason"] = "Windows OCR 호출이 실패했습니다: " + " ".join(message.split())[:300]
            return answer
        current, line, problems = None, None, []
        for record in output.read_text(encoding="utf-8").splitlines():
            fields = record.split("\t")
            if fields[0] == "J" and len(fields) >= 4:
                current = None
                if fields[3] == "ok":
                    current = answer["results"][int(fields[1])].setdefault(fields[2], [])
                    if fields[2] not in answer["languages"]:
                        answer["languages"].append(fields[2])
                else:
                    if fields[3] == "missing" and fields[2] not in answer["missing"]:
                        answer["missing"].append(fields[2])
                    problems.append(f"{fields[2]}: {'언어 팩이 설치되어 있지 않음' if fields[3] == 'missing' else fields[3][:200]}")
            elif fields[0] == "L" and current is not None:
                line = []
                current.append(line)
            elif fields[0] == "W" and current is not None and line is not None and len(fields) >= 6:
                x, y, w, h = (float(v) for v in fields[1:5])
                line.append({"text": fields[5], "box": (x, y, x + w, y + h)})
        answer["available"] = bool(answer["languages"])
        answer["reason"] = "; ".join(dict.fromkeys(problems))
        if not answer["available"] and not answer["reason"]:
            answer["reason"] = "Windows OCR이 아무 언어로도 동작하지 않았습니다"
        return answer
    finally:
        shutil.rmtree(folder, ignore_errors=True)
