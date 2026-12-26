"""Un processus ComfyUI local par lot. Les entrées, sorties et LoRA restent en session."""
import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

WORKFLOWS = Path(__file__).parent / "workflows"


def graph(name, prompt="", vertical=False, seed=None):
    if name not in ("flux_dataset", "flux_lora", "wan22_i2v", "latentsync"):
        raise ValueError(name)
    nodes = json.loads((WORKFLOWS / f"{name}.json").read_text())
    seed = secrets.randbits(31) if seed is None else seed
    if name.startswith("flux"):
        nodes["5"]["inputs"]["seed"] = seed
        if prompt:
            nodes["2"]["inputs"]["text"] = prompt
        if name == "flux_lora":
            w, h = (720, 1280) if vertical else (1280, 720)
            nodes["4"]["inputs"].update(width=w, height=h)
    elif name == "wan22_i2v":
        if prompt:
            nodes["4"]["inputs"]["text"] = prompt
        if vertical:
            nodes["6"]["inputs"].update(width=576, height=1024)
        for i in ("11", "12"):
            nodes[i]["inputs"]["noise_seed"] = seed
    else:
        nodes["1"]["inputs"]["seed"] = seed
    return nodes


class Comfy:
    report = None

    def __init__(self, base, output):
        self.base = base
        self.output = output

    def request(self, route, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(self.base + route, body, {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"ComfyUI {exc.code}: {exc.read(2048).decode(errors='replace')}") from exc

    def execute(self, nodes, timeout=2400):
        # Un échec du canal de suivi ne doit jamais provoquer un second rendu.
        with contextlib.ExitStack() as stack:
            request = {"prompt": nodes}
            channel = None
            if self.report:
                try:
                    from websockets.sync.client import connect
                    client_id = secrets.token_hex(16)
                    channel = stack.enter_context(connect(
                        self.base.replace("http://", "ws://") + "/ws?clientId=" + client_id,
                        proxy=None, open_timeout=3, close_timeout=1, max_size=8 << 20))
                    request["client_id"] = client_id
                except Exception:
                    channel = None
            prompt_id = self.request("/prompt", request)["prompt_id"]
            return self.wait(prompt_id, nodes, timeout, channel)

    def wait(self, prompt_id, nodes, timeout, channel):
        deadline = time.monotonic() + timeout
        samplers = sorted((key for key, n in nodes.items() if n["class_type"] == "KSamplerAdvanced"),
                          key=lambda key: nodes[key]["inputs"].get("start_at_step", 0))
        last, last_node = 0, None
        while time.monotonic() < deadline:
            if channel:
                until = time.monotonic() + 1
                while time.monotonic() < until:
                    try:
                        raw = channel.recv(timeout=max(0, until-time.monotonic()))
                    except TimeoutError:
                        break
                    except Exception:
                        channel = None
                        break
                    if not isinstance(raw, str):
                        continue
                    message = json.loads(raw)
                    details = message.get("data") or {}
                    if details.get("prompt_id") != prompt_id:
                        continue
                    key = str(details.get("node"))
                    node = nodes.get(key)
                    if not node or message.get("type") not in ("executing", "progress"):
                        continue
                    now = time.monotonic()
                    if key != last_node or now - last >= 1:
                        last, last_node = now, key
                        event = dict(stage="comfy", node=node["class_type"],
                                     sample=details.get("value"), samples=details.get("max"))
                        if key in samplers and len(samplers) > 1:
                            event.update(passIndex=samplers.index(key)+1, passCount=len(samplers))
                        self.report(event)
            history = self.request(f"/history/{prompt_id}").get(prompt_id)
            if not history:
                if not channel:
                    time.sleep(0.75)
                continue
            if history["status"]["status_str"] != "success":
                for kind, details in history["status"]["messages"]:
                    if kind == "execution_error":
                        raise RuntimeError(f"{details['node_type']}: {details['exception_message']}")
                raise RuntimeError("Exécution ComfyUI interrompue")
            for output in history["outputs"].values():
                for kind in ("images", "videos", "gifs"):
                    for item in output.get(kind, []):
                        path = (self.output / item["subfolder"] / item["filename"]).resolve()
                        if self.output in path.parents and path.is_file() and item["type"] == "output":
                            return path
            raise RuntimeError("Aucune sortie ComfyUI")
        self.request("/interrupt", {})
        raise TimeoutError("Délai ComfyUI dépassé")


@contextlib.contextmanager
def server(session):
    session = Path(session).resolve()
    for folder in ("input", "output", "temp", "user", "loras"):
        (session / folder).mkdir(parents=True, exist_ok=True)
    extra = session / "paths.yaml"
    extra.write_text(json.dumps({"session": {"loras": str(session / "loras")}}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(port),
               "--disable-auto-launch", "--disable-metadata", "--disable-api-nodes",
               "--database-url", "sqlite:///:memory:",
               "--extra-model-paths-config", str(extra)]
    for folder in ("input", "output", "temp", "user"):
        command.extend(["--" + folder + "-directory", str(session / folder)])
    process = subprocess.Popen(command, cwd="/opt/ComfyUI", env=dict(os.environ, TMPDIR=str(session)))
    client = Comfy(f"http://127.0.0.1:{port}", session / "output")
    try:
        for _ in range(240):
            if process.poll() is not None:
                raise RuntimeError(f"ComfyUI arrêté au démarrage ({process.returncode})")
            try:
                client.request("/system_stats")
                break
            except URLError:
                time.sleep(0.5)
        else:
            raise TimeoutError("Démarrage de ComfyUI")
        yield client
    finally:
        process.terminate()
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
