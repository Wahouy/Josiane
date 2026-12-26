"""Conversation locale indépendante de la session de rendu et de ses identifiants."""
import atexit
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import Request, build_opener, ProxyHandler, urlopen
from urllib.error import HTTPError
import zipfile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "studio_data/runtime/chat"
MODEL = "dolphin.gguf"
MODEL_URL = "https://huggingface.co/bartowski/dolphin-2.9.4-llama3.1-8b-GGUF/resolve/5b87172485ce9959013f79b1243b8f62e2f81b0e/dolphin-2.9.4-llama3.1-8b-Q4_K_M.gguf"
MODEL_DIGEST = "601e951c801c1d9140a89bf4f1acfc1ab34991e4ab18d9aaac8f09e3bab4001d"
BINARY = "llama-b13722-bin-win-vulkan-x64.zip"
BINARY_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13722/" + BINARY
BINARY_DIGEST = "03eadf1a6bc1f74342bed0d1d02b91332917dd6b9ce863d899d167d8ce8aa264"
LOCAL = build_opener(ProxyHandler({}))
PAGES = {"/chat": ("chat.html", "text/html"), "/chat.css": ("chat.css", "text/css"),
         "/chat.js": ("chat.js", "text/javascript")}
VERIFIED = {}


def ensure_file(path, url, expected, size, emit):
    if path.is_file() and not path.is_symlink() and path.stat().st_size == size:
        stamp = (path.stat().st_mtime_ns, size, expected)
        if VERIFIED.get(path) == stamp:
            return
        emit({"status": "Vérification des fichiers locaux"})
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == expected:
                VERIFIED[path] = stamp
                return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / "download"
        digest = hashlib.sha256()
        emit({"status": "Téléchargement du moteur local" if size < 100_000_000 else "Téléchargement de Dolphin · 4,92 Go"})
        with urlopen(url, timeout=150) as response, target.open("wb") as file:
            last = -1
            while block := response.read(4 << 20):
                digest.update(block)
                file.write(block)
                percent = file.tell()*100//size
                if percent != last:
                    emit({"status": f"Installation locale · {percent} %"})
                    last = percent
        if digest.hexdigest() != expected or target.stat().st_size != size:
            raise ValueError("Échec du contrôle SHA-256 du moteur local")
        target.replace(path)
        VERIFIED[path] = (path.stat().st_mtime_ns, size, expected)


def install(emit):
    if os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64"):
        archive = CACHE / BINARY
        ensure_file(archive, BINARY_URL, BINARY_DIGEST, 31191856, emit)
        folder = CACHE / "b13722"
        exe = folder / "llama-server.exe"
        if not exe.is_file():
            with zipfile.ZipFile(archive) as source:
                source.extractall(folder)
        if not exe.is_file():
            raise ValueError("Binaire llama-server introuvable")
    else:
        import shutil
        exe = shutil.which("llama-server")
        if not exe:
            raise ValueError("Installez llama-server de llama.cpp pour ce système.")
    ensure_file(CACHE / MODEL, MODEL_URL, MODEL_DIGEST, 4920746784, emit)
    return str(exe)


def conversation(data):
    items = data.get("messages")
    if not isinstance(items, list) or not items or len(items) > 31 or len(items) % 2 != 1:
        raise ValueError("Conversation incorrecte")
    for pos, msg in enumerate(items):
        if (not isinstance(msg, dict) or set(msg) != {"role", "content"}
                or msg["role"] != ("assistant" if pos%2 else "user")
                or not isinstance(msg["content"], str) or not msg["content"].strip()):
            raise ValueError("Message incorrect")
    if len(items[-1]["content"]) > 6000:
        raise ValueError("Message trop long pour le contexte local")
    return items


class LocalChat:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = self.timer = None
        self.cancel = threading.Event()

    def stop(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        p, self.process = self.process, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def release(self):
        self.cancel.set()
        with self.lock:
            self.stop()

    def open(self, path, body=None, timeout=180):
        req = Request(self.base + path, None if body is None else json.dumps(body).encode(),
                      {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        return LOCAL.open(req, timeout=timeout)

    def start(self, emit):
        if self.process is not None and self.process.poll() is None:
            return
        executable = install(emit)
        emit({"status": "Chargement de Dolphin sur ce PC"})
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.key = secrets.token_hex(24)
        env = {k:v for k,v in os.environ.items() if k.upper() in {
            "PATH","SYSTEMROOT","WINDIR","TEMP","TMP","HOME","APPDATA","LOCALAPPDATA","USERPROFILE","COMSPEC",
            "PROGRAMFILES","PROGRAMDATA","SYSTEMDRIVE","NUMBER_OF_PROCESSORS","PROCESSOR_ARCHITECTURE"}}
        env["LLAMA_API_KEY"] = self.key
        args = [executable, "-m", str(CACHE / MODEL), "--host", "127.0.0.1", "--port", str(port),
                "-ngl", "99", "-c", "4096", "-t", "3", "-b", "256", "-ub", "128",
                "--parallel", "1", "--no-webui", "--no-warmup"]
        self.process = subprocess.Popen(args, cwd=CACHE, env=env, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(260):
            if self.process.poll() is not None or self.cancel.is_set():
                break
            try:
                with self.open("/health", timeout=2) as res:
                    if json.load(res).get("status") == "ok":
                        return
            except OSError:
                time.sleep(.5)
        self.stop()
        raise ValueError("Chargement de Dolphin interrompu. Vérifiez la mémoire libre.")

    def ask(self, data, emit):
        messages = conversation(data)
        if not self.lock.acquire(False):
            raise ValueError("Une réponse locale est déjà en cours.")
        try:
            self.cancel.clear()
            if self.timer:
                self.timer.cancel()
            self.start(emit)
            emit({"status":"Réflexion locale"})
            system = {"role":"system","content":(
                "Tu es Dolphin, assistant local de Josianne Studio. Réponds dans la langue du message, en français par défaut. "
                "Pour le code, vérifie la logique sur des exemples et les cas limites. Utilise des blocs Markdown "
                "avec le langage, sauf demande contraire. Tu ne peux ni lire les fichiers du PC ni exécuter le code.")}
            while True:
                prompt = [system, *messages]
                with self.open("/apply-template", {"messages":prompt,"add_generation_prompt":True}) as res:
                    content = json.load(res)["prompt"]
                with self.open("/tokenize", {"content":content,"add_special":True,"parse_special":True}) as res:
                    count = len(json.load(res)["tokens"])
                if count <= 3328:
                    break
                if len(messages) == 1:
                    raise ValueError("Ce message dépasse le contexte. Raccourcissez-le.")
                messages = messages[2:]
            body = dict(messages=prompt, max_tokens=740, temperature=.7, stream=True)
            sent = False
            with self.open("/v1/chat/completions", body) as response:
                for line in response:
                    if self.cancel.is_set():
                        raise ValueError("Réponse interrompue")
                    if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                        continue
                    choices = json.loads(line[6:]).get("choices", [])
                    if not choices:
                        continue
                    value = choices[0].get("delta", {}).get("content")
                    if value:
                        emit({"text":value})
                        sent = True
                    if choices[0].get("finish_reason"):
                        if not sent:
                            raise ValueError("Dolphin a produit une réponse vide.")
                        emit({"done":True, "truncated":choices[0]["finish_reason"]=="length",
                              "context":len(messages)})
                        return
            raise ValueError("Réponse locale incomplète")
        finally:
            self.timer = threading.Timer(300, self.expire)
            self.timer.daemon = True
            self.timer.start()
            self.lock.release()

    def expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self.stop()


chat = LocalChat()
atexit.register(chat.stop)


def serve_page(handler):
    name, mime = PAGES[handler.path]
    body = (HERE / name).read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", mime + "; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'self'; object-src 'none'; base-uri 'none'")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def serve_request(handler, origin):
    if handler.headers.get("Origin") != origin or handler.headers.get_content_type() != "application/json":
        return handler.send_error(403)
    length = handler.headers.get("Content-Length", "")
    if not length.isdecimal() or len(length)>6 or not 1 <= int(length) <= 256000:
        return handler.send_error(413)
    handler.send_response(200)
    handler.send_header("Content-Type","application/x-ndjson; charset=utf-8")
    handler.send_header("Cache-Control","no-store")
    handler.end_headers()

    def send(item):
        handler.wfile.write(json.dumps(item, ensure_ascii=False).encode() + b"\n")
        handler.wfile.flush()
    try:
        data = json.loads(handler.rfile.read(int(length)))
        if not isinstance(data, dict):
            raise ValueError("Commande invalide")
        if handler.path == "/chat/release":
            chat.release()
            send({"done":True})
        else:
            chat.ask(data, send)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        return
    except HTTPError as exc:
        send({"error": f"Moteur ou téléchargement indisponible · HTTP {exc.code}"})
    except ValueError as exc:
        send({"error":str(exc)[:180]})
    except (OSError, KeyError, TypeError, IndexError):
        send({"error":"Le moteur local ne répond pas. Vérifiez le disque et la mémoire."})


class ChatWindow(BaseHTTPRequestHandler):
    """Fenêtre indépendante pour utiliser le chat sans redémarrer un serveur de rendu occupé."""
    def allowed(self):
        return self.headers.get("Host") == "127.0.0.1:8766"

    def do_GET(self):
        if not self.allowed() or self.path not in PAGES:
            return self.send_error(404)
        serve_page(self)

    def do_POST(self):
        if not self.allowed() or self.path not in ("/chat/message", "/chat/release"):
            return self.send_error(403)
        serve_request(self, "http://127.0.0.1:8766")


def follow_studio(server):
    """Relais de mise à jour, jusqu'à la fermeture ou au remplacement de l'ancien Studio."""
    missing = 0
    while True:
        time.sleep(10)
        try:
            with LOCAL.open(Request("http://127.0.0.1:8765/chat", method="HEAD"), timeout=3) as res:
                if res.status == 200:
                    break
        except HTTPError:
            missing = 0
        except OSError:
            missing += 1
            if missing >= 3:
                break
    server.shutdown()
    chat.release()


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8766), ChatWindow) as server:
        if "--follow-studio" in sys.argv:
            threading.Thread(target=follow_studio, args=(server,), daemon=True).start()
        server.serve_forever()
