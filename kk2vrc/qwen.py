r"""Questions about a picture answered by Qwen2.5-VL 7B on this PC (the text encoder file of Qwen-Image:
ComfyUI\models\text_encoders\qwen_2.5_vl_7b_fp8_scaled.safetensors, 9.4 GB).

WHY NOT ComfyUI'S "TextGenerate" NODE. In ComfyUI 0.18.1 that node cannot use this model (tried; work\parts_v3\NOTES.md):
  1. Qwen25_7BVLI_Config has no stop_tokens -> AttributeError before the first word;
  2. the node hands the picture over as `image=`, this model's tokenizer takes `images=[...]` -> the picture is dropped;
  3. the model class has no output layer of its own and falls back to the input embedding, which in this file is
     a different matrix (lm_head.weight is there, but never loaded) -> nonsense words;
  4. while generating, the picture's 2-D positions (M-RoPE) are not used.
So the model is run by a small worker process that imports ComfyUI's own code (loader, tokenizer, vision tower,
transformer, KV cache) and does those four things right from outside. Nothing of ComfyUI is edited, no custom node.

    with qwen.Describer(options, log=print) as model:          # loads once (20-60 s), unloads at the end
        text = model.ask(picture, "Describe only the gloves ...", max_tokens=96)

`options` is settings["sheet_generator"]: "comfy_dir" (the ComfyUI folder), optional "describer_model" (file name in
models\text_encoders), "comfy_python" (the Python ComfyUI runs with; default: this one), "url" (the running ComfyUI:
it is asked to give its video memory back first, because two programs cannot both keep 8 GB models in 12 GB).
Answers are greedy (no sampling): the same picture and question give the same answer.
"""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
MARK = "@@kk2vrc-qwen@@"
SYSTEM = "You are a helpful assistant."
PICTURE = "<|vision_start|><|image_pad|><|vision_end|>"      # where a picture stands in the question (one per picture)


def model_path(options: dict | None) -> Path | None:
    """The model file, or None when it (or the ComfyUI folder) is not there."""
    options = options or {}
    folder = options.get("comfy_dir")
    if not folder:
        return None
    path = Path(folder) / "models" / "text_encoders" / options.get("describer_model", MODEL)
    return path if path.is_file() and (Path(folder) / "comfy" / "sd.py").is_file() else None


def available(options: dict | None) -> bool:
    return model_path(options) is not None


def chat(question: str, pictures: int = 1, system: str | None = None) -> str:
    """The model's chat form around a question; the pictures stand before the question (several: "Picture 1: ...")."""
    if pictures == 1:
        shown = PICTURE
    else:
        shown = "".join(f"Picture {index + 1}: {PICTURE}" for index in range(pictures))
    return (f"<|im_start|>system\n{system or SYSTEM}<|im_end|>\n<|im_start|>user\n{shown}{question}<|im_end|>\n<|im_start|>assistant\n")


def fit(picture, longest: int = 1008, least: int = 448):
    """A picture as the model is shown it: RGB on white, the longer side at most `longest` pixels (a picture costs
    one token per 28x28 pixels: 1008x1008 is 1296 tokens) and at least `least` (small close-ups are enlarged, the
    model reads small pictures badly)."""
    from PIL import Image

    if picture.mode in ("RGBA", "LA", "P"):
        picture = picture.convert("RGBA")
        under = Image.new("RGBA", picture.size, (255, 255, 255, 255))
        under.alpha_composite(picture)
        picture = under
    picture = picture.convert("RGB")
    side = max(picture.size)
    scale = longest / side if side > longest else least / side if side < least else 1.0
    if scale != 1.0:
        picture = picture.resize((max(int(round(picture.width * scale)), 28), max(int(round(picture.height * scale)), 28)), Image.LANCZOS)
    return picture


class Describer:
    """The worker process and the questions put to it. Use as a context manager, or start() / close()."""

    def __init__(self, options: dict | None = None, log=print, log_file=None):
        self.options = dict(options or {})
        self.log = log
        self.process = None
        self.answers: queue.Queue = queue.Queue()
        self.log_file = Path(log_file) if log_file else Path(tempfile.gettempdir()) / "kk2vrc_qwen_worker.log"
        self.loaded_in = None
        self.info: dict = {}
        self._count = 0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *error):
        self.close()

    def start(self, timeout: float = 600.0) -> "Describer":
        path = model_path(self.options)
        if path is None:
            raise RuntimeError(f"설명 모델({self.options.get('describer_model', MODEL)})이 ComfyUI\\models\\text_encoders 에 없습니다 (settings: sheet_generator.comfy_dir).")
        self._free_comfy()
        started = time.time()
        root = Path(__file__).resolve().parent.parent
        environment = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
        self._errors = open(self.log_file, "w", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen([self.options.get("comfy_python") or sys.executable, "-m", "kk2vrc.qwen", "--worker", str(self.options["comfy_dir"]), str(path)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errors, cwd=str(root), env=environment,
                                        text=True, encoding="utf-8", errors="replace",
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()
        self.info = self._wait("ready", timeout)
        self.loaded_in = round(time.time() - started, 1)
        self.log(f"설명 모델(Qwen2.5-VL)을 불러왔습니다: {self.loaded_in:.0f}초")
        return self

    def _free_comfy(self) -> None:
        """The running ComfyUI gives its models back (they are loaded again by its next job)."""
        url = str(self.options.get("url", "http://127.0.0.1:8188")).rstrip("/")
        try:
            request = urllib.request.Request(url + "/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            urllib.request.urlopen(request, timeout=5).read()
            time.sleep(2.0)
        except (urllib.error.URLError, OSError):
            pass

    def _read(self) -> None:
        for line in self.process.stdout:
            if line.startswith(MARK):
                try:
                    self.answers.put(json.loads(line[len(MARK):]))
                except json.JSONDecodeError:
                    pass
        self.answers.put({"kind": "end"})

    def _wait(self, kind: str, timeout: float) -> dict:
        try:
            answer = self.answers.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise RuntimeError(f"설명 모델이 {timeout:.0f}초 안에 답하지 않았습니다. 기록: {self.log_file}") from None
        if answer.get("kind") != kind:
            self.close()
            tail = ""
            try:
                tail = self.log_file.read_text(encoding="utf-8", errors="replace")[-600:]
            except OSError:
                pass
            raise RuntimeError(f"설명 모델이 멈췄습니다: {answer.get('error') or answer.get('kind')}. 기록 {self.log_file}: ...{tail}")
        return answer

    def ask(self, pictures, question: str, *, max_tokens: int = 128, system: str | None = None, timeout: float = 600.0, raw: bool = False) -> str:
        """The model's answer to `question` about one picture or a list of pictures (PIL; shown as they are - see fit).
        `raw`: `question` is already the whole chat text (see chat)."""
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("설명 모델이 실행 중이 아닙니다.")
        pictures = pictures if isinstance(pictures, (list, tuple)) else [pictures]
        encoded = []
        for picture in pictures:
            buffer = io.BytesIO()
            picture.convert("RGB").save(buffer, "PNG")
            encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        self._count += 1
        job = {"id": self._count, "images": encoded, "text": question if raw else chat(question, len(encoded), system), "max_tokens": int(max_tokens)}
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        answer = self._wait("answer", timeout)
        self.last = answer
        return str(answer.get("text", "")).strip()

    def close(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.stdin.write(json.dumps({"quit": True}) + "\n")
                process.stdin.flush()
                process.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            process.kill()
        finally:
            try:
                self._errors.close()
            except (OSError, AttributeError):
                pass


# ---- the worker (runs with ComfyUI's Python, imports ComfyUI's code) -----------------------------------------------

def _say(message: dict) -> None:
    sys.__stdout__.write(MARK + json.dumps(message) + "\n")
    sys.__stdout__.flush()


def _positions(length: int, embeds_info: list, device):
    """Position ids (3, length) of a sequence with pictures in it, as comfy\\text_encoders\\llama.py Qwen25_7BVLI.forward
    builds them (a picture's tokens share one position on the first axis and count rows and columns on the two others;
    the text behind it goes on from the picture's larger side), or (1, length) plain counting without a picture."""
    import math

    import torch

    position_ids, offset = None, 0
    for entry in embeds_info:
        if entry.get("type") != "image":
            continue
        grid, start = entry.get("extra"), entry.get("index")
        if position_ids is None:
            position_ids = torch.ones((3, length), device=device, dtype=torch.long)
            position_ids[:, :start] = torch.arange(0, start, device=device)
        end = entry.get("size") + start
        len_max = int(grid.max()) // 2
        start_next = len_max + start
        position_ids[:, end:] = torch.arange(start_next + offset, start_next + (length - end) + offset, device=device)
        position_ids[0, start:end] = start + offset
        max_d = int(grid[0][1]) // 2
        position_ids[1, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(1).repeat(1, math.ceil((end - start) / max_d)).flatten(0)[:end - start]
        max_d = int(grid[0][2]) // 2
        position_ids[2, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(0).repeat(math.ceil((end - start) / max_d), 1).flatten(0)[:end - start]
        offset += len_max - (end - start)
    if position_ids is None:
        position_ids = torch.arange(0, length, device=device).unsqueeze(0)
    return position_ids


def _worker(comfy_dir: str, model_file: str) -> None:
    sys.stdout = sys.stderr                      # whatever ComfyUI prints goes to the log; answers go out through _say
    sys.path.insert(0, comfy_dir)
    try:
        import logging

        logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
        import numpy as np
        import torch
        from PIL import Image
        from safetensors import safe_open

        import comfy.model_management
        import comfy.sd

        started = time.time()
        clip = comfy.sd.load_clip(ckpt_paths=[model_file], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        inner = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)          # the SDClipModel around the transformer
        transformer = inner.transformer
        name = clip.cond_stage_model.clip_name
        with safe_open(model_file, "pt") as file:
            if "lm_head.weight" not in file.keys():
                raise RuntimeError("the model file has no lm_head.weight (a text-encoder-only file cannot write answers)")
            head = file.get_tensor("lm_head.weight")
        stop = {151645, 151643}                  # <|im_end|>, <|endoftext|>
        device = clip.patcher.load_device
        dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32
        # The output layer stays in main memory (2.2 GB as float32, about 30 ms per word): on the card it would take the
        # last free gigabyte of 12, and ComfyUI's loader then moves weights out and in again (one answer took 82 s).
        head = head.to(dtype=torch.float32)
        clip.cond_stage_model.reset_clip_options()
        clip.load_model()                        # once: the whole model onto the card (8 GB)
        clip.cond_stage_model.set_clip_options({"layer": None})
        clip.cond_stage_model.set_clip_options({"execution_device": device})
        _say({"kind": "ready", "seconds": round(time.time() - started, 1), "device": str(device), "dtype": str(dtype)})
    except Exception as error:      # noqa: BLE001 - whatever went wrong, the caller must hear of it
        import traceback

        traceback.print_exc()
        _say({"kind": "failed", "error": f"{type(error).__name__}: {error}"[:500]})
        return

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        if job.get("quit"):
            break
        try:
            started = time.time()
            images = []
            for data in job.get("images", []):
                picture = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
                images.append(torch.from_numpy(np.asarray(picture).astype(np.float32) / 255.0).unsqueeze(0))
            with torch.inference_mode():
                tokens = clip.tokenize(job["text"], images=images)
                ids = [[token[0] for token in row] for row in tokens[name]]
                embeds, _, _, embeds_info = inner.process_tokens(ids, device=device)
                embeds = embeds.to(dtype)
                length = embeds.shape[1]
                limit = int(job.get("max_tokens", 128))
                cache = transformer.init_kv_cache(1, length + limit, device, dtype)
                positions = _positions(length, embeds_info, device)
                following = int(positions[0, -1]) + 1
                written = []
                for step in range(limit):
                    x, _, cache = transformer.model.forward(None, embeds=embeds, attention_mask=None, past_key_values=cache, position_ids=positions)
                    token = int(torch.argmax(torch.nn.functional.linear(x[:, -1].float().cpu(), head), dim=-1)[0])
                    if token in stop:
                        break
                    written.append(token)
                    embeds = transformer.model.embed_tokens(torch.tensor([[token]], device=device), out_dtype=dtype)
                    positions = torch.full((3, 1), following + step, device=device, dtype=torch.long)
                text = clip.decode(written, skip_special_tokens=True)
                logging.info("job %s: done %d MB allocated, peak %d MB, %.1f s", job.get("id"), torch.cuda.memory_allocated() / 2 ** 20, torch.cuda.max_memory_allocated() / 2 ** 20, time.time() - started)
            _say({"kind": "answer", "id": job.get("id"), "text": text, "seconds": round(time.time() - started, 2), "prompt_tokens": int(length),
                  "tokens": len(written), "vram_peak_mb": int(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0})
        except Exception as error:      # noqa: BLE001
            import traceback

            traceback.print_exc()
            _say({"kind": "failed", "id": job.get("id"), "error": f"{type(error).__name__}: {error}"[:500]})
            return


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], sys.argv[3])
