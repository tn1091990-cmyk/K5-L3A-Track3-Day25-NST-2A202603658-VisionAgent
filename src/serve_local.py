"""Run Qwen3-VL on llama.cpp and expose the Lab 25 OpenAI endpoint on localhost."""
from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from lab25.io_utils import smart_resize

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
LLAMA_URL = "http://127.0.0.1:8081"
IMAGE_TOKENS = re.compile(rb"decoding image batch \d+/\d+, n_tokens_batch = (\d+)")


def prepare_images(payload, max_pixels):
    size = None
    for message in payload["messages"]:
        content = message["content"]
        if not isinstance(content, list):
            continue
        for item in content:
            if item["type"] != "image_url":
                continue
            url = item["image_url"]["url"]
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                h, w = smart_resize(image.height, image.width,
                                    min_pixels=min(64 * 1024, max_pixels), max_pixels=max_pixels)
                buffer = io.BytesIO()
                image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC).save(buffer, "PNG")
            item["image_url"]["url"] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            size = [w, h]
    return size


def sample_peak_vram(pid, stop, samples):
    """Sample Windows dedicated GPU bytes attributable to the llama.cpp process."""
    if os.name != "nt":
        return

    class CounterValue(ctypes.Structure):
        _fields_ = [("status", ctypes.c_uint32), ("value", ctypes.c_int64)]

    pdh = ctypes.windll.pdh
    query = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return
    try:
        pattern = rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage"
        size = ctypes.c_uint32()
        pdh.PdhExpandWildCardPathW(None, pattern, None, ctypes.byref(size), 0)
        if not size.value:
            return
        buffer = ctypes.create_unicode_buffer(size.value)
        if pdh.PdhExpandWildCardPathW(None, pattern, buffer, ctypes.byref(size), 0) != 0:
            return
        counters = []
        for path in filter(None, buffer[:].split("\0")):
            counter = ctypes.c_void_p()
            if pdh.PdhAddCounterW(query, path, 0, ctypes.byref(counter)) == 0:
                counters.append(counter)
        while counters:
            if pdh.PdhCollectQueryData(query) == 0:
                readings = []
                for counter in counters:
                    value = CounterValue()
                    status = pdh.PdhGetFormattedCounterValue(counter, 0x400, None, ctypes.byref(value))
                    if status == 0 and value.status in (0, 1):
                        readings.append(value.value)
                if readings:
                    samples.append(sum(readings))
            if stop.wait(0.05):
                break
    finally:
        pdh.PdhCloseQuery(query)


class LabEndpoint(BaseHTTPRequestHandler):
    def send_json(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "Unknown path"}})
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sweep = "max_pixels" in payload
            max_pixels = payload.pop("max_pixels", 401408)
            size = prepare_images(payload, max_pixels)
            payload["cache_prompt"] = False
            with self.server.log_path.open("rb") as log:
                log.seek(0, os.SEEK_END)
                request = Request(LLAMA_URL + self.path, data=json.dumps(payload).encode("utf-8"),
                                  headers={"Content-Type": "application/json"})
                samples = []
                stop = Event()
                sampler = Thread(target=sample_peak_vram, args=(self.server.llama_pid, stop, samples))
                if sweep:
                    sampler.start()
                started = time.perf_counter()
                try:
                    with urlopen(request, timeout=600) as response:
                        result = json.load(response)
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                finally:
                    if sweep:
                        stop.set()
                        sampler.join()
                batches = IMAGE_TOKENS.findall(log.read())
            result["lab25_metrics"] = {
                "latency_ms": elapsed_ms,
                "processed_image_wh": size,
                "visual_tokens": sum(map(int, batches)) if batches else None,
                "peak_memory_mb": round(max(samples) / 2**20, 2) if samples else None,
            }
            self.send_json(200, result)
        except HTTPError as error:
            self.send_json(error.code, {"error": {"message": error.read().decode("utf-8")}})
        except (ValueError, KeyError, TypeError) as error:
            self.send_json(400, {"error": {"message": str(error)}})
        except (URLError, OSError) as error:
            self.send_json(502, {"error": {"message": str(error)}})


def main():
    default_dir = Path(os.environ.get("LOCALAPPDATA", ".")) / "Lab25-llama"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=default_dir)
    parser.add_argument("--server", type=Path, help="Path to llama-server executable")
    parser.add_argument("--gpu-layers", default="99")
    args = parser.parse_args()
    directory = args.model_dir.resolve()
    executable = args.server or directory / "llama-server.exe"
    model = directory / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    projector = directory / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
    for path in (executable, model, projector):
        if not path.is_file():
            parser.error(f"Missing {path}")
    command = [str(executable.resolve()), "-m", str(model), "--mmproj", str(projector),
               "--alias", MODEL, "--host", "127.0.0.1", "--port", "8081", "-c", "4096",
               "-np", "1", "-ngl", args.gpu_layers, "--no-cache-prompt",
               "--image-min-tokens", "1", "--image-max-tokens", "1024", "--log-verbosity", "5"]
    with HTTPServer(("127.0.0.1", 8080), LabEndpoint) as endpoint:
        endpoint.log_path = directory / "llama-server.log"
        with endpoint.log_path.open("wb") as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as server:
            try:
                for _ in range(150):
                    if server.poll() is not None:
                        raise SystemExit(f"llama-server exited. See {endpoint.log_path}")
                    try:
                        with urlopen(LLAMA_URL + "/health", timeout=1):
                            break
                    except (URLError, TimeoutError):
                        time.sleep(1)
                else:
                    raise SystemExit(f"llama-server never became ready. See {endpoint.log_path}")
                endpoint.llama_pid = server.pid
                print("Lab 25 endpoint ready at http://127.0.0.1:8080/v1", flush=True)
                endpoint.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                if server.poll() is None:
                    server.terminate()


if __name__ == "__main__":
    main()
