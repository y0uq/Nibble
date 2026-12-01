"""Run one sampled OCR request and check CPU image admission on loopback."""

import base64
from io import BytesIO
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

binary, model, projector, destination = sys.argv[1:]
out = Path(destination)
out.mkdir(parents=True)


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2) + "\n")


def image_part(mime, data):
    uri = f"data:{mime};base64," + base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(f"http://127.0.0.1:{port}{path}", data=data,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def chat(name, parts, expected_status, max_tokens=1):
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Read the large title and the value next to Beta."}, *parts]}],
        "seed": 42, "reasoning_effort": "high", "max_tokens": max_tokens}
    try:
        response = request("/v1/chat/completions", body)
        status = 200
    except HTTPError as error:
        response = json.load(error)
        status = error.code
    save(name + ".json", {"status": status, "response": response})
    assert status == expected_status, (name, status, response)
    return response


profile = subprocess.check_output(["powerprofilesctl", "get"], text=True).strip()
busy = int(Path("/sys/class/drm/card1/device/gpu_busy_percent").read_text())
assert profile == "power-saver"
assert not any(Path("/sys/class/kfd/kfd/proc").iterdir())
save("preflight.json", {"profile": profile, "gpu_busy_percent": busy, "kfd_pids": []})
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

command = [binary, "serve", "-m", model, "--mmproj", projector,
           "--vision-backend", "cpu", "--vision-threads", "8", "--vision-max-tokens", "1024",
           "-c", "262144", "--max-slot-ctx", "1024", "--slots", "1", "--ubatch", "512",
           "--no-cpu-embd", "--sparse-pages", "0", "--kv-type-global", "q4_1", "--kv-type-swa", "q8_0",
           "--embedded-chat-template", "--default-temp", "1.0", "--default-top-k", "64",
           "--default-top-p", "1.0", "--default-min-p", "0.0", "--host", "127.0.0.1", "--port", str(port)]
save("command.json", command)
card_path = Path("tests/test_vision_card.png")
card = image_part("image/png", card_path.read_bytes())
webp = BytesIO()
with Image.open(card_path) as im:
    im.save(webp, "WEBP", lossless=True)
card_webp = image_part("image/webp", webp.getvalue())

log_path = out / "server.log"
with log_path.open("w") as log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as server:
    try:
        deadline = time.monotonic() + 60
        while True:
            assert server.poll() is None and time.monotonic() < deadline
            try:
                health = request("/health")
                break
            except OSError:
                time.sleep(0.25)
        assert health["max_ctx"] == 262144 and health["request_max_ctx"] == 1024
        assert health["gpu_arch"] == "gfx1200" and health["max_slots"] == 1
        assert health["vision_backend"] == "cpu" and health["chat_renderer"] == "embedded"
        assert health["kv_type_global"] == "q4_1" and health["kv_type_swa"] == "q8_0"
        assert not health["cpu_embd"] and not health["mtp"] and health["default_temperature"] == 1.0
        save("health-before.json", health)

        refused = chat("over-context", [card, card_webp, card], 400)
        assert refused["error"]["code"] == "context_length_exceeded", refused
        bad_mime = {"type": "image_url", "image_url": card["image_url"]["url"].replace("data:image/", "https://example.invalid/")}
        assert "base64 data URI" in chat("invalid-uri", [bad_mime], 400)["error"]["message"]
        corrupt = image_part("image/png", b"not an image")
        assert "Invalid image header" in chat("invalid-header", [corrupt], 400)["error"]["message"]

        result = chat("sampled-ocr", [card], 200, max_tokens=512)
        message = result["choices"][0]["message"]
        assert message.get("reasoning_content"), message
        assert "INKLING-2-MINI VISION TEST CARD" in message["content"].upper(), message
        assert re.search(r"\b42\b", message["content"]), message
        assert 338 < result["usage"]["prompt_tokens"] < 1024
        save("health-after.json", request("/health"))
        print(f"Sampled OCR passed at {result['usage']['prompt_tokens']} prompt tokens")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

assert log_path.read_text().count("338 image tokens | preproc=") == 1
