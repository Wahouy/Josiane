"""Passerelle HTTP locale de Josianne Studio."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from urllib.error import HTTPError
import webbrowser

import chat
from cloud import endpoint_name
from library import media
from session import Session
from stock_and_dedup import Stock

PUBLIC = Path(__file__).parent
ORIGIN = "http://127.0.0.1:8765"


class Studio(BaseHTTPRequestHandler):
    session = Session()

    def authorized(self):
        return (self.headers.get("Host") == ORIGIN.split("//")[1] and
                self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none"))

    def headers_for(self, mime, size=None, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; form-action 'none'; object-src 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        if size is not None:
            self.send_header("Content-Length", str(size))

    def do_HEAD(self):
        self.do_GET()

    def send_media(self):
        path = media(self.session.root, self.path)
        size = path.stat().st_size
        start, end = 0, size - 1
        span = self.headers.get("Range")
        if span:
            parts = re.fullmatch(r"bytes=(\d*)-(\d*)", span)
            if parts and parts[1]:
                start = int(parts[1])
                end = min(end, int(parts[2])) if parts[2] else end
            elif parts and parts[2]:
                start = max(0, size-int(parts[2]))
            else:
                start = size
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        count = end - start + 1
        mime = {".png": "image/png", ".mp4": "video/mp4", ".wav": "audio/wav"}[path.suffix]
        with path.open("rb") as stream:
            self.headers_for(mime, count, 206 if span else 200)
            self.send_header("Accept-Ranges", "bytes")
            if span:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            stream.seek(start)
            while count > 0 and (chunk := stream.read(min(count, 256*1024))):
                self.wfile.write(chunk)
                count -= len(chunk)

    def do_GET(self):
        routes = {"/": ("index.html", "text/html"), "/studio.css": ("studio.css", "text/css"),
                  "/studio.js": ("studio.js", "text/javascript")}
        if not self.authorized():
            return self.send_error(403)
        try:
            if self.path in chat.PAGES:
                return chat.serve_page(self)
            if self.path.startswith("/media/"):
                return self.send_media()
            if self.path == "/monitor":
                mime = "application/json"
                body = json.dumps(self.session.monitor.snapshot()).encode()
            elif self.path == "/state":
                mime = "application/json"
                body = json.dumps(self.session.snapshot()).encode()
            elif self.path in routes:
                path, mime = routes[self.path]
                body = (PUBLIC / path).read_bytes()
            else:
                return self.send_error(404)
            self.headers_for(mime + "; charset=utf-8", len(body))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except (OSError, ValueError):
            self.send_error(404)

    def emit(self, event):
        try:
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()
        except OSError:
            # La fermeture d'un onglet ne doit pas interrompre un arrêt ni un rapatriement.
            pass

    def do_POST(self):
        if self.authorized() and self.path in ("/chat/message", "/chat/release"):
            return chat.serve_request(self, ORIGIN)
        if (not self.authorized() or self.path != "/job" or self.headers.get("Origin") != ORIGIN
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_error(400)
        if not 0 < length < (50 << 20):
            return self.send_error(413)
        self.headers_for("application/x-ndjson; charset=utf-8")
        self.end_headers()
        try:
            data = json.loads(self.rfile.read(length))["input"]
            if length >= 65536 and data["action"] != "create_character":
                raise ValueError("Requête trop volumineuse")
            if data["action"] not in ("start", "stop") and ("key" in data or "repo" in data):
                raise ValueError("Paramètres de connexion inattendus")
            self.emit({"output": self.session.execute(data, self.emit)})
        except HTTPError as exc:
            self.emit({"error": getattr(exc, "studio_message", f"Requête refusée · HTTP {exc.code}")})
        except ValueError as exc:
            self.emit({"error": str(exc)[:480]})
        except OSError as exc:
            self.emit({"error": "Accès au disque ou au réseau interrompu · " + type(exc).__name__})
        except (TypeError, KeyError, AttributeError, IndexError, RecursionError):
            self.emit({"error": "Commande ou réponse de service invalide."})


def main():
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", 8765), Studio)
    except OSError:
        from urllib.request import urlopen
        with urlopen(ORIGIN + "/state", timeout=2) as res:
            if "characters" not in json.load(res):
                raise
        webbrowser.open(ORIGIN)
        return
    with httpd:
        stocks = Stock(Studio.session.root)
        try:
            stocks.initialize()
        except (ValueError, OSError):
            print("Registre indisponible. Création de médias suspendue.", flush=True)
        stop = threading.Event()
        threading.Thread(target=stocks.watch, args=(stop,), daemon=True).start()
        print("Josianne Studio", ORIGIN, flush=True)
        threading.Timer(.3, webbrowser.open, args=(ORIGIN,)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            if Studio.session.remote:
                Studio.session.execute({"action": "stop"}, lambda e: print(e, flush=True))
        finally:
            stop.set()


if __name__ == "__main__":
    main()
