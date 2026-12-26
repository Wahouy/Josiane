"""Journal d'exploitation local. N'enregistre ni prompt, ni argument de requête, ni média."""
import json
import threading
import time

MEASURES = ("percent", "bytes", "total", "index", "step", "steps", "saved", "shot", "attempt",
            "sample", "samples", "passIndex", "passCount", "count", "remaining", "reused", "files",
            "audioPercent", "audioBytes", "audioTotal")
SIGNALS = ("gpu", "vram", "pulse", "elapsed", "idle", "score")


class Monitor:
    def __init__(self, root):
        self.root = root
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.closed.set()
        self.latest = {}
        self.log = None
        self.marker = None

    def begin(self, cloud, info):
        with self.lock:
            self.closed.set()
            self.closed = threading.Event()
            self.marker = None
            self.log = self.root / "sessions" / (str(int(info["start"]*1000)) + ".jsonl")
            self.latest = dict(start=info["start"], balance=info["balance"], spent=0,
                               measured=time.time(), active=True)
            self.write("open")
            threading.Thread(target=self.measure, args=(cloud, info["balance"], self.closed), daemon=True).start()

    def measure(self, cloud, initial, stop):
        while not stop.wait(30):
            try:
                balance = cloud.balance()
            except (OSError, ValueError, KeyError, TypeError):
                continue
            with self.lock:
                if stop.is_set():
                    return
                self.latest.update(balance=balance, spent=round(initial-balance, 6), measured=time.time())
                self.write("balance")

    def write(self, kind):
        if not self.log:
            return
        try:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(dict(self.latest, time=time.time(), kind=kind), ensure_ascii=False) + "\n")
        except OSError:
            self.latest["disk_error"] = True

    def receive(self, event):
        with self.lock:
            if self.closed.is_set():
                return
            now = time.time()
            data = event.get("progress") or {}
            if not data and event.get("status") == "IN_PROGRESS" and self.marker:
                return
            stage = data.get("stage") or event.get("status", "waiting")
            numeric = {k:v for k,v in data.items() if k in MEASURES + SIGNALS and type(v) in (float,int)}
            if stage in ("training", "install") and data.get("label"):
                numeric["phase"] = data["label"][:100]
            if stage == "training" and data.get("trace"):
                numeric["trace"] = data["trace"][:240]
            if data.get("node"):
                numeric["node"] = data["node"][:80]
            if data.get("error_type"):
                numeric["error_type"] = data["error_type"][:64]
            marker = (stage, numeric.get("phase"), numeric.get("node"), data.get("file"),
                      *(numeric.get(k) for k in MEASURES))
            if marker != self.marker:
                self.latest["advanced"] = now
                self.marker = marker
            if stage != self.latest.get("stage"):
                self.latest["since"] = now
            if "gpu" in numeric:
                self.latest.update(gpu=numeric["gpu"], vram=numeric.get("vram"), sampled=now)
            if "pulse" in numeric:
                self.latest["signal"] = now
            self.latest.update(stage=stage, progress=numeric, received=now)
            self.write("progress")

    def close(self):
        with self.lock:
            self.closed.set()
            self.latest["active"] = False
            self.write("close")
            self.log = None

    def snapshot(self):
        with self.lock:
            return dict(self.latest, now=time.time())
