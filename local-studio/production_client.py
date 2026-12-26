"""Rapatriement local sans volume distant. Les chemins locaux ne transitent pas par Runpod."""
import base64
import hashlib
import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from stock_and_dedup import Stock, atomic

DATA = Path(__file__).resolve().parents[1] / "studio_data"
PROFILES = {"profile.json", "voice.wav", "reference.png", "character.safetensors"}
MEDIA = {"photo": {"photo.png"}, "video": {"video.mp4"}, "create_character": PROFILES}
CHUNK = 4 << 20
RESUME_TIMEOUT = 75


class TrainingStalled(ValueError):
    """Le dernier état d'entraînement est resté inchangé au-delà du garde-fou du worker."""


def create_character(call, data, event, root=DATA):
    request = dict(data)
    encoded = request.pop("files", {})
    if (not isinstance(encoded, dict) or "reference.png" not in encoded
            or not set(encoded) <= {"reference.png", "voice.wav"} or "character_id" in request):
        raise ValueError("Photo obligatoire, extrait vocal facultatif")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        sources = {}
        for name, value in encoded.items():
            contents = base64.b64decode(value, validate=True)
            maximum = (24 if name == "reference.png" else 12) << 20
            if not 0 < len(contents) <= maximum:
                raise ValueError(f"Taille de fichier non admise pour {name}")
            path = Path(temp) / name
            path.write_bytes(contents)
            sources[name] = path
        return run_production(call, request, event, sources, root)


def describe(path):
    with path.open("rb") as stream:
        return {"size": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def submit_job(api, key, url, request, event, cancel):
    """Après la réactivation, /run peut encore signaler ENDPOINT_PAUSED pendant quelques secondes."""
    warmup = request["input"]["action"] == "warmup"
    started = time.monotonic()
    delay = 2
    while True:
        if cancel is not None and cancel.is_set():
            raise ValueError("Arrêt demandé")
        try:
            return api(key, url, request)
        except HTTPError as exc:
            # Ne jamais rejouer un envoi ambigu ni une tâche déjà acceptée.
            if not (warmup and exc.code == 409 and getattr(exc, "runpod_code", None) == "ENDPOINT_PAUSED"):
                raise
            elapsed = time.monotonic() - started
            remaining = RESUME_TIMEOUT - elapsed
            if remaining <= 0:
                raise ValueError(f"La file Runpod reste en pause après {RESUME_TIMEOUT} s (409 ENDPOINT_PAUSED).") from exc
            wait = min(delay, remaining)
            event({"progress": {"stage": "resuming", "elapsed": int(elapsed), "limit": RESUME_TIMEOUT}})
            if cancel is None:
                time.sleep(wait)
            elif cancel.wait(wait):
                raise ValueError("Arrêt demandé") from exc
            delay = min(delay * 2, 6)


def wait_for(api, key, endpoint, payload, event, cancel=None, account=None, track=None):
    """Les petites commandes privilégient runsync. Une réponse en file conserve le même job."""
    quick = payload["action"] not in (*MEDIA, "warmup", "generate_prompt")
    timeout = {"warmup": 3600, "generate_prompt": 1800}.get(payload["action"], 120 if quick else 21600)
    purge = payload["action"] == "purge"
    route = "/runsync" if quick and not purge else "/run"
    ttl = 35 if purge else (timeout + 900)
    request = {"input": payload, "policy": {
        "executionTimeout": (20 if purge else timeout) * 1000, "ttl": ttl * 1000}}
    job = submit_job(api, key, endpoint+route, request, event, cancel)
    job_id = job["id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
        raise ValueError("Identifiant Runpod incorrect")
    deadline = time.monotonic() + ttl
    last_training = training_since = None
    try:
        if track and job["status"] in ("IN_QUEUE", "IN_PROGRESS"):
            track(job_id)
        while job["status"] in ("IN_QUEUE", "IN_PROGRESS"):
            if time.monotonic() >= deadline:
                raise TimeoutError("Délai Runpod dépassé")
            progress = job.get("progress")
            # Runpod peut placer progress_update dans output tant que la tâche tourne.
            if not progress and job["status"] == "IN_PROGRESS":
                progress = job.get("output")
            if isinstance(progress, str):
                try:
                    progress = json.loads(progress)
                except ValueError:
                    progress = None
            if not isinstance(progress, dict) or not isinstance(progress.get("stage"), str):
                progress = None
            if payload["action"] == "create_character" and progress:
                if progress["stage"] == "training":
                    marker = progress.get("label"), progress.get("step"), progress.get("saved")
                    if marker != last_training:
                        last_training, training_since = marker, time.monotonic()
                else:
                    last_training = training_since = None
            if training_since is not None and time.monotonic() - training_since > 390:
                raise TrainingStalled("LoRA sans avancée depuis 6 min 30. Arrêt de sécurité du GPU demandé.")
            event({"status": job["status"], "progress": progress})
            delay = .5 if quick else 2
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                raise ValueError("Arrêt demandé")
            # Un incident de lecture ne doit ni annuler ni rejouer le calcul.
            for attempt in range(4):
                try:
                    job = api(key, f"{endpoint}/status/{job_id}")
                    break
                except OSError as exc:
                    if attempt == 3 or (isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504)):
                        raise
                    event({"progress": {"stage": "reconnect", "attempt": attempt+1}})
                    if cancel is None:
                        time.sleep(2**attempt)
                    elif cancel.wait(2**attempt):
                        raise ValueError("Arrêt demandé") from exc
    except BaseException:
        try:
            api(key, f"{endpoint}/cancel/{job_id}", {})
            if track:
                track(None)
        except (OSError, ValueError):
            pass
        raise
    if track:
        track(None)
    if account:
        account(job)
    output = job.get("output")
    if job["status"] != "COMPLETED" or not isinstance(output, dict) or output.get("error"):
        detail = output.get("error") if isinstance(output, dict) else None
        reason = job.get("error") or detail or job["status"]
        if payload["action"] == "create_character" and "LoRA sans progression" in str(reason):
            raise TrainingStalled(str(reason)[:320])
        raise ValueError(str(reason)[:420])
    return output


def local_profile(identifier, root=DATA):
    if not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ValueError("Identifiant de personnage invalide")
    folder = root / "characters" / identifier
    if folder.is_symlink() or any((folder / f).is_symlink() for f in PROFILES):
        raise ValueError("Profil non local")
    profile = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
    return profile, {name: folder / name for name in PROFILES - {"profile.json"}}


def stage_files(call, sources, event):
    manifest = {name: describe(path) for name, path in sources.items()}
    token = call({"action": "begin_upload", "files": manifest})["transfer"]
    try:
        for name, path in sources.items():
            with path.open("rb") as stream:
                while chunk := stream.read(CHUNK):
                    result = call({"action": "upload_chunk", "transfer": token, "file": name,
                                   "offset": stream.tell()-len(chunk),
                                   "data": base64.b64encode(chunk).decode("ascii")})
                    if result["received"] != stream.tell():
                        raise ValueError("Envoi incomplet")
                    event({"progress": {"stage": "upload", "file": name,
                                         "percent": int(stream.tell()*100/manifest[name]["size"])}})
        return token
    except Exception:
        try:
            call({"action": "discard", "transfer": token})
        except (OSError, ValueError):
            pass
        raise


def run_production(call, data, event, sources=None, root=DATA, staged=None):
    action = data["action"]
    if action not in MEDIA or {"files", "transfer"} & data.keys():
        raise ValueError("Commande de production invalide")
    request = dict(data)
    who = request.pop("character_id", None)
    if action != "create_character":
        signature = Stock(root).check(data)
    if who:
        profile, sources = local_profile(who, root)
        request.update(trigger=profile["trigger"], voice_text=profile["voice_text"])
        if action == "photo" or data.get("audio") == "mute":
            sources.pop("voice.wav")
    if action == "create_character" and not sources:
        raise ValueError("Photo obligatoire")
    token = None
    try:
        if sources:
            token = staged or stage_files(call, sources, event)
            request["transfer"] = token
        exported = call(request)
        token = exported["transfer"]
        manifest = exported["files"]
        if set(manifest) != MEDIA[action]:
            raise ValueError("Résultats inattendus")
        category = "characters" if action == "create_character" else "outputs"
        parent = root / category
        parent.mkdir(parents=True, exist_ok=True)
        identifier = secrets.token_hex(16)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            for name, spec in manifest.items():
                if type(spec["size"]) is not int or not 1 <= spec["size"] <= 1 << 30:
                    raise ValueError("Taille de sortie invalide")
                path = bundle / name
                with path.open("xb") as file:
                    while file.tell() < spec["size"]:
                        pos = file.tell()
                        for attempt in range(3):
                            try:
                                result = call({"action": "download_chunk", "transfer": token, "file": name, "offset": pos})
                                break
                            except OSError as exc:
                                if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504)):
                                    raise
                                event({"progress": {"stage": "reconnect", "attempt": attempt+1}})
                                time.sleep(2**attempt)
                        block = base64.b64decode(result["data"], validate=True)
                        if (result["offset"] != pos or not 0 < len(block) <= min(CHUNK, spec["size"]-pos)
                                or result["next"] != pos+len(block)):
                            raise ValueError("Position de bloc incohérente")
                        file.write(block)
                        event({"progress": {"stage": "receive", "file": name,
                                             "percent": int(file.tell()*100/spec["size"])}})
                    file.flush()
                    os.fsync(file.fileno())
                if describe(path) != spec:
                    raise ValueError("Résultat corrompu")
            if action == "create_character":
                final = parent / identifier
                bundle.rename(final)
            else:
                file = bundle / next(iter(manifest))
            record = {"id": identifier, "action": action, "time": time.time(), "character_id": who,
                      "prompt": data.get("prompt", ""), "metadata": exported["metadata"],
                      "options": {k: data[k] for k in ("duration", "ratio", "audio", "branch") if k in data}}
            if action == "create_character":
                record["path"] = final.relative_to(root).as_posix()
                atomic(root / "history" / f"{identifier}.json", record)
            else:
                event({"progress": {"stage": "indexing"}})
                Stock(root).ingest(file, record, data, signature, manifest[file.name]["sha256"])
        try:
            event({"progress": {"stage": "receipt"}})
            record["purged"] = call({"action": "complete", "transfer": token, "files": manifest})["status"] == "purged"
        except (OSError, KeyError, ValueError):
            record["purged"] = False
        if record["purged"]:
            token = None
        return record
    finally:
        if token:
            try:
                call({"action": "discard", "transfer": token})
            except (OSError, ValueError):
                print("Purge distante non confirmée. L’expiration automatique reste active.")
