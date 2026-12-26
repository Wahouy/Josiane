"""Un seul travail à la fois. L'arrêt reste accessible pendant les calculs."""
from collections import deque
from contextlib import suppress
import threading
import time

import cloud
from library import Library, read, save
from stock_and_dedup import Stock
from telemetry import Monitor
from production_client import DATA, TrainingStalled, create_character, local_profile, run_production, stage_files, wait_for


def optional(fn, *args):
    with suppress(OSError, ValueError, KeyError, TypeError):
        return fn(*args)
    return None


class Session:
    def __init__(self, root=DATA):
        self.lib = Library(root)
        self.monitor = Monitor(root)
        self.root = root
        self.marker = root / "active.json"
        self.last = read(root / "last.json")
        self.info = read(self.marker)
        self.remote = None
        self.lock = threading.Lock()
        self.stopping = threading.Lock()
        self.cancel = threading.Event()
        self.events = deque(maxlen=150)
        self.writer = None
        self.staged = None
        self.ready = False
        self.touched = self.checked = self.queued = 0

    def snapshot(self):
        return dict(**self.lib.listing(), connected=self.remote is not None, ready=self.ready,
                    warm=self.ready and time.monotonic() - self.touched < 295,
                    recovery=bool(self.info and not self.remote), busy=self.lock.locked(),
                    stopping=self.stopping.locked(), session=self.info, last=self.last, logs=list(self.events.copy()))

    def emit(self, event):
        last = self.events.copy()
        if not last or last[-1]["event"] != event:
            self.monitor.receive(event)
            self.events.append(dict(time=time.time(), event=event))
            if self.writer:
                with suppress(OSError):
                    self.writer(event)

    def report(self, stage, **fields):
        self.emit({"progress": dict(stage=stage, **fields)})

    def account(self, job):
        self.touched = time.monotonic()
        self.info["jobMs"] += job.get("executionTime") or 0
        self.info["worker"] = job.get("workerId") or self.info.get("worker")
        save(self.marker, self.info)

    def track(self, job_id):
        self.info["job"] = job_id
        save(self.marker, self.info)

    def progress(self, event):
        r = self.remote
        if event.get("status") == "IN_QUEUE" and not event.get("progress"):
            if time.monotonic() - self.queued > 12:
                self.queued = time.monotonic()
                workers = optional(r.workers) or {}
                candidates = [w for w in workers.get("workers", [])
                              if w.get("status") in ("RUNNING", "INITIALIZING")]
                if candidates:
                    # Les machines de réserve préchargent parfois uniquement l'image Docker.
                    worker = max(candidates, key=lambda w: (w["status"] == "RUNNING", w.get("uptimeSeconds") or 0))
                    r.watch(worker["id"], self.cancel)
            if 0 < r.boot < 100:
                phase = ("Préparation du système" if r.boot < 30 else
                         "Qwen et dépendances en parallèle" if r.boot < 60 else
                         "Installation des moteurs" if r.boot < 90 else "Contrôle des graphes ComfyUI")
                return self.report("install", percent=r.boot, label=phase)
        self.emit(event)

    def call(self, payload):
        if self.cancel.is_set():
            raise ValueError("Arrêt demandé")
        r = self.remote
        try:
            return wait_for(cloud.api, r.key, r.jobs, payload, self.progress, self.cancel, self.account, self.track)
        except TrainingStalled:
            self.cancel.set()
            self.finish(skip_purge=True)
            raise

    def start(self, data):
        if self.remote or self.info:
            raise ValueError("Une session reste ouverte")
        r = self.credentials(data)
        self.events.clear()
        started = time.time()
        self.report("balance")
        balance = r.balance()
        self.report("search", label=r.name)
        existing = r.discover()
        baseline = [0, 0]
        if existing:
            r.id = cloud.identifier(existing["id"])
            self.reconcile(r)
            baseline = optional(r.billed, started, time.time())
        self.lib.update(repo="https://github.com/" + r.slug)
        self.remote = r
        self.info = dict(start=started, startUTC=cloud.utc(started), balance=balance, baseline=baseline,
                         endpoint=r.id, name=r.name, photo=0, video=0, jobMs=0)
        try:
            save(self.marker, self.info)
            self.monitor.begin(r, self.info)
            r.deploy(existing, self.report, self.cancel)
            self.info["endpoint"] = r.id
            save(self.marker, self.info)
            result = self.prepare()
            self.ready = True
            return result
        except Exception:
            self.report("rollback")
            if r.id is None:
                # Si le POST a expiré, rechercher l'endpoint avant de fermer la session.
                created = r.discover()
                if created:
                    r.id = cloud.identifier(created["id"])
                    self.info["endpoint"] = r.id
            if r.id:
                self.finish(skip_purge=self.cancel.is_set())
            else:
                self.clear()
            raise

    @staticmethod
    def credentials(data):
        key = data["key"].strip()
        if not key or not key.isascii() or not key.isprintable() or len(key) > 1024:
            raise ValueError("Clé Runpod invalide")
        return cloud.Cloud(data["repo"], key)

    def prepare(self):
        self.staged = None
        self.remote.boot = 0
        self.queued = 0
        self.report("wake")
        output = self.call({"action": "warmup"})
        if output.get("status") != "ready":
            raise ValueError("Préparation du GPU non confirmée")
        self.info["gpu"] = output["gpu"]
        self.checked = time.monotonic()
        self.stage_selected()
        self.report("ready", label=output["gpu"])
        return output

    def stage_selected(self):
        who = self.lib.prefs.get("selected")
        if who:
            _, files = local_profile(who, self.root)
            self.staged = (who, stage_files(self.call, files, self.emit), time.monotonic())

    def ensure_worker(self):
        now = time.monotonic()
        if now - self.checked > 30 or now - self.touched >= 295:
            workers = self.remote.workers()["workers"]
            same = any(w["status"] in ("RUNNING", "IDLE") and w["id"] == self.info.get("worker") for w in workers)
            if not same:
                self.prepare()
            self.checked = now
        if self.staged and now - self.staged[2] > 820:
            self.discard()

    def discard(self):
        if self.staged:
            _, token, _ = self.staged
            self.staged = None
            if time.monotonic() - self.touched < 295:
                if not optional(self.call, {"action": "discard", "transfer": token}):
                    self.report("purge_pending")

    def execute(self, data, writer):
        op = data["action"]
        if op == "stop":
            return self.stop(data, writer)
        if self.stopping.locked() or not self.lock.acquire(False):
            raise ValueError("Le studio est occupé")
        try:
            self.writer = writer
            if self.stopping.locked():
                raise ValueError("Arrêt en cours")
            self.cancel.clear()
            if op == "stock_idea":
                return {"prompt": Stock(self.root).idea(data["branch"], data["resource"])}
            if op == "preflight":
                Stock(self.root).check(data)
                return {"status": "unique"}
            if op == "start":
                return self.start(data)
            if op in ("rename", "select", "delete"):
                if self.staged and (op == "select" or op == "delete" and self.staged[0] == data["character_id"]):
                    self.discard()
                self.lib.edit(data)
                if op == "select" and self.ready:
                    self.ensure_worker()
                    if not self.staged:
                        self.stage_selected()
                return {"status": "saved"}
            if op not in ("generate_prompt", "create_character", "photo", "video") or not self.ready:
                raise ValueError("Sélectionnez une action valide et démarrez le studio")
            if op in ("photo", "video"):
                self.report("dedup")
                Stock(self.root).check(data)
            self.ensure_worker()
            if op == "generate_prompt":
                result = self.call(data)
                if result["prompt"].strip() == data.get("prompt", "").strip():
                    raise ValueError("Qwen a répété le texte. Le scénario initial reste dans le champ.")
                self.lib.script(data, result)
                return result
            if op == "create_character":
                self.discard()
                result = create_character(self.call, data, self.emit, self.root)
                self.lib.update(selected=result["id"])
            else:
                who = self.lib.prefs.get("selected")
                token = self.staged[1] if self.staged and self.staged[0] == who else None
                self.staged = None
                result = run_production(self.call, dict(data, character_id=who), self.emit,
                                        root=self.root, staged=token)
                self.info[op] += 1
                save(self.marker, self.info)
            if not result["purged"]:
                self.report("purge_pending")
            return result
        except Exception as error:
            if self.ready and not self.cancel.is_set():
                self.monitor.receive({"progress": {"stage": "failed", "error_type": type(error).__name__}})
            raise
        finally:
            if self.ready and not self.cancel.is_set() and op in ("generate_prompt", "create_character", "photo", "video"):
                if self.monitor.snapshot().get("stage") != "failed":
                    self.report("idle")
            self.writer = None
            self.lock.release()

    def stop(self, data, writer):
        if not self.stopping.acquire(False):
            raise ValueError("Arrêt déjà en cours")
        try:
            interrupted = self.lock.locked()
            self.cancel.set()
            with self.lock:
                self.writer = writer
                try:
                    if not self.info:
                        return self.last or {"status": "offline"}
                    if not self.remote:
                        r = self.credentials(data)
                        found = r.discover()
                        if r.name == self.info["name"] and not found and not self.info.get("endpoint"):
                            # Interruption avant que la création ne renvoie un identifiant.
                            self.remote = r
                            self.clear()
                            return {"status": "offline"}
                        if (not found or r.name != self.info["name"] or
                                self.info.get("endpoint") not in (None, found["id"])):
                            raise ValueError("Endpoint de la session précédente introuvable. Vérifiez le compte.")
                        r.id = cloud.identifier(found["id"])
                        self.info["endpoint"] = r.id
                        self.remote = r
                    if not self.remote.id:
                        found = self.remote.discover()
                        if found:
                            self.remote.id = cloud.identifier(found["id"])
                            self.info["endpoint"] = self.remote.id
                        else:
                            self.clear()
                            return {"status": "offline"}
                    return self.finish(skip_purge=interrupted)
                finally:
                    self.writer = None
        finally:
            self.stopping.release()

    def finish(self, skip_purge=False):
        self.ready = False
        r = self.remote
        info = self.info
        self.report("purge")
        if info.get("job"):
            job = cloud.identifier(info["job"])
            optional(cloud.api, r.key, r.jobs + "/cancel/" + job, {})
        workers = optional(r.workers)
        purge = "cold" if workers and not workers.get("workers", [None]) else "unconfirmed"
        if not skip_purge and workers and any(w.get("status") in ("IDLE", "RUNNING") for w in workers.get("workers", [])):
            result = optional(wait_for, cloud.api, r.key, r.jobs, {"action": "purge"}, self.emit, None, self.account)
            if result and result.get("status") == "released":
                purge = "released"
        try:
            r.shutdown(self.report)
        except Exception as exc:
            self.report("unconfirmed", label=r.id)
            raise ValueError(f"Arrêt de {r.id} non confirmé. Réessayez et vérifiez Runpod.") from exc
        end = time.time()
        self.report("billing")
        after = optional(r.balance)
        total = optional(r.billed, info["start"], end)
        delta = round(info["balance"] - after, 8) if after is not None else None
        billed = seconds = None
        if total is not None and info["baseline"] is not None:
            billed = round(total[0] - info["baseline"][0], 8)
            seconds = (total[1] - info["baseline"][1]) / 1000
        rates = [rate for name, rate in r.rates.items() if rate and name == info.get("gpu")]
        if not rates:
            rates = [rate for rate in r.rates.values() if rate]
        elapsed = round(end - info["start"], 3)
        method, amount = "pending", None
        if billed is not None and billed > 0:
            method, amount = "endpoint", billed
        elif delta is not None and delta > 0:
            method, amount = "account", delta
        elif rates:
            method, amount = "catalog", round(max(rates) * elapsed / 3600, 6)
        fx = cloud.exchange() if amount is not None else None
        summary = dict(**info, status="stopped", end=end, endUTC=cloud.utc(end), elapsed=elapsed,
                       finalBalance=after, delta=delta, billedUSD=billed, billedSeconds=seconds,
                       method=method, usd=amount, eur=round(amount*fx, 6) if fx else None, rate=fx, purge=purge)
        self.store_bill(summary)
        self.clear()
        self.report("stopped")
        return summary

    def store_bill(self, summary):
        filename = str(int(summary["start"]*1000)) + ".json"
        save(self.root / "sessions" / filename, summary)
        save(self.root / "last.json", summary)
        self.last = summary

    def reconcile(self, remote):
        # Relire avant tout nouveau job pour ne pas additionner deux sessions dans la même heure.
        prior = self.last
        if not prior or prior["endpoint"] != remote.id or prior["baseline"] is None:
            return
        total = optional(remote.billed, prior["start"], prior["end"])
        if total is None:
            return
        amount = round(total[0] - prior["baseline"][0], 8)
        seconds = (total[1] - prior["baseline"][1]) / 1000
        if amount <= 0 or seconds < 0:
            return
        fx = prior["rate"] or cloud.exchange()
        self.store_bill(dict(prior, billedUSD=amount, billedSeconds=seconds, usd=amount, rate=fx,
                             method="endpoint", eur=round(amount*fx, 6) if fx else None, checked=cloud.utc(time.time())))
        self.report("reconcile")

    def clear(self):
        self.monitor.close()
        self.cancel.set()
        self.remote.key = ""
        self.remote = self.info = self.staged = None
        self.ready = False
        self.marker.unlink(missing_ok=True)
