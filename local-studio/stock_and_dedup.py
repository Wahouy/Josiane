"""Registre local des créations et des publications. Aucun appel réseau."""
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import secrets
import tempfile
import threading
import time
import unicodedata

import semantic

PUBLIC = "public_sfw"
PRIVATE = "exclusive_nsfw"
BRANCHES = (PUBLIC, PRIVATE)
LOCK = threading.RLock()
THRESHOLD = .88


def branch(value):
    if value not in BRANCHES:
        raise ValueError("Branche de diffusion inconnue")
    return value


def owner(who):
    if who is None:
        return "sans_personnage"
    if not isinstance(who, str) or not re.fullmatch("[0-9a-f]{32}", who):
        raise ValueError("Personnage invalide")
    return who


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "record"
        with temp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def concept(text):
    if not isinstance(text, str) or len(text) > 8000:
        raise ValueError("Scénario invalide")
    # Seule la clé de comparaison est normalisée. Le texte de production reste intact.
    key = " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))
    if not key:
        key = text
    return {"text": text, "key": hashlib.sha256(key.encode()).hexdigest(),
            "vector": semantic.vector(text) if text else ""}


def repeated(records, candidate):
    if not candidate["text"]:
        return False
    for item in records.values():
        old = item["concept"]
        if old["key"] == candidate["key"] or (old["vector"] and
                semantic.similarity(old["vector"], candidate["vector"]) >= THRESHOLD):
            return True
    return False


def companion(path):
    return path.with_name(path.name + ".meta.json")


def safe_path(root, relative):
    file = root / relative
    if file.resolve() != root.resolve() / relative or not file.is_relative_to(root) or file.is_symlink():
        raise ValueError("Chemin de stock redirigé")
    return file


def readable(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def classification(data, metadata):
    requested = branch(data.get("branch", PUBLIC))
    review = metadata.get("editorial", {})
    rating = review.get("rating")
    # En cas d'incertitude, conserver le rendu localement et interdire toute diffusion.
    destination = PUBLIC if requested == PUBLIC and rating == "public" else PRIVATE
    ready = rating in ("public", "exclusive") and all(
        isinstance(review.get(k), str) and review[k].strip() for k in ("title", "description", "mood"))
    if not metadata.get("quality") or not all(q.get("accepted") is True for q in metadata["quality"]):
        ready = False
    return destination, ready


class Stock:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "dedup_registry.json"

    def initialize(self):
        with LOCK:
            for name in BRANCHES:
                safe_path(self.root, Path("outputs") / name).mkdir(parents=True, exist_ok=True)
            records = self.records()
            if not self.path.exists():
                self.save(records)

    def watch(self, stop):
        """Les changements de stocks sont enregistrés même quand le navigateur est fermé."""
        alert_file = self.root / "stock_alerts.json"
        while not stop.is_set():
            try:
                users = [None]
                users.extend(f.parent.name for f in (self.root / "characters").glob("*/profile.json")
                             if re.fullmatch("[0-9a-f]{32}", f.parent.name))
                counts = {owner(who): self.inventory(who) for who in users}
                prior = json.loads(alert_file.read_text(encoding="utf-8")) if alert_file.exists() else {}
                if prior.get("counts") != counts:
                    empty = [{"character": person, "branch": key} for person, totals in counts.items()
                             for key in BRANCHES if not totals[key]]
                    atomic(alert_file, dict(time=time.time(), counts=counts, empty=empty))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                logging.warning("Veille des stocks interrompue (%s)", type(error).__name__)
            stop.wait(10)

    def records(self):
        if self.path.is_symlink():
            raise ValueError("Registre redirigé")
        if not self.path.exists():
            if any(p for b in BRANCHES for p in (self.root / "outputs" / b).glob("*/*.meta.json")):
                raise ValueError("Registre absent")
            return {}
        db = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(db, dict) or db.get("version") != 1 or not isinstance(db.get("records"), dict):
            raise ValueError("Registre des créations invalide")
        return db["records"]

    def save(self, records):
        atomic(self.path, {"version": 1, "records": records})

    def check(self, data):
        branch(data.get("branch", PUBLIC))
        prompt = data.get("prompt", "")
        signature = concept(prompt)
        with LOCK:
            if repeated(self.records(), signature):
                raise ValueError("Ce scénario est déjà dans le registre. Choisissez une autre idée avant le rendu.")
        return signature

    def ingest(self, source, record, data, signature, digest):
        destination, ready = classification(data, record["metadata"])
        who = owner(record["character_id"])
        identifier = record["id"]
        extension = {"photo": ".png", "video": ".mp4"}[record["action"]]
        if not re.fullmatch("[a-f0-9]{32}", identifier) or source.suffix != extension:
            raise ValueError("Nom de média incorrect")
        relative = Path("outputs") / destination / who / (identifier + extension)
        target = safe_path(self.root, relative)
        side = companion(target)
        history = safe_path(self.root, Path("history") / (identifier + ".json"))
        review = record["metadata"].get("editorial", {})
        prompt = record["prompt"]
        info = dict(id=identifier, character_id=record["character_id"], branch=destination,
                    media=record["action"], sha256=digest, prompt=prompt, created_at=record["time"],
                    title=review.get("title") or prompt[:80] or record["action"],
                    description=review.get("description") or prompt, mood=review.get("mood") or "À vérifier",
                    approved=ready, rating=review.get("rating", "review"))
        record.update(path=relative.as_posix(), branch=destination, sha256=digest, approved=ready)
        with LOCK:
            records = self.records()
            if digest in records or repeated(records, signature):
                raise ValueError("Doublon de fichier ou de scénario. Le premier exemplaire a été conservé.")
            if any(p.exists() or p.is_symlink() for p in (target, side, history)):
                raise ValueError("La destination existe déjà")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            try:
                atomic(side, info)
                atomic(history, record)
                stat = target.stat()
                records[digest] = dict(id=identifier, path=relative.as_posix(), branch=destination,
                    character_id=record["character_id"], concept=signature, meta_sha256=sha(side),
                    size=stat.st_size, modified=stat.st_mtime_ns, created=record["time"],
                    status="available" if ready else "review")
                self.save(records)
            except BaseException:
                history.unlink(missing_ok=True)
                side.unlink(missing_ok=True)
                target.rename(source)
                raise
        return target

    def inspect(self, digest, item, expected, who):
        # La veille vérifie le compagnon et les attributs du fichier sans ouvrir le média.
        if item["branch"] != branch(expected) or item["character_id"] != who:
            raise ValueError("Branche ou personnage incorrect")
        relative = Path(item["path"])
        if (relative.parent != Path("outputs") / expected / owner(who) or
                not re.fullmatch(r"[a-f0-9]{32}\.(?:png|mp4)", relative.name) or relative.stem != item["id"]):
            raise ValueError("Chemin du média incorrect")
        path = safe_path(self.root, relative)
        side = safe_path(self.root, companion(relative))
        if not readable(path) or not readable(side) or side.stat().st_size > 131072:
            raise ValueError("Média ou compagnon inaccessible")
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item["size"], item["modified"]):
            raise ValueError("Le fichier a changé depuis sa création")
        raw = side.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["meta_sha256"]:
            raise ValueError("Le compagnon a été modifié")
        meta = json.loads(raw)
        if (meta["sha256"] != digest or meta["branch"] != expected or meta["character_id"] != who
                or meta["id"] != item["id"] or meta["approved"] is not True
                or expected == PUBLIC and meta["rating"] != "public"):
            raise ValueError("Média non autorisé pour cette branche")
        return path, meta

    def inventory(self, who):
        owner(who)
        counts = {b: 0 for b in BRANCHES}
        with LOCK:
            for digest, item in self.records().items():
                if item["character_id"] != who or item["status"] != "available":
                    continue
                try:
                    self.inspect(digest, item, item["branch"], who)
                    counts[item["branch"]] += 1
                except (ValueError, KeyError, TypeError, OSError):
                    continue
        return counts

    def reserve(self, digest, expected, who):
        # Une seule réservation pour une campagne, même après redémarrage du serveur.
        with LOCK:
            records = self.records()
            item = records.get(digest)
            if not item or item["status"] != "available":
                raise ValueError("Média indisponible, réservé ou déjà publié")
            path, meta = self.inspect(digest, item, expected, who)
            if expected == PUBLIC and sha(path) != digest:
                raise ValueError("Contenu public altéré")
            ticket = secrets.token_hex(16)
            item.update(status="reserved", ticket=ticket, reserved_at=time.time())
            self.save(records)
            return ticket, path, meta

    def finish(self, digest, ticket, receipts):
        """Un envoi incertain reste réservé. Seul un échec certain autorise la libération."""
        with LOCK:
            records = self.records()
            item = records.get(digest)
            if not item or item["status"] != "reserved" or item["ticket"] != ticket:
                raise ValueError("Réservation invalide")
            if not isinstance(receipts, dict) or not all(isinstance(v, str) and v for v in receipts.values()):
                raise ValueError("Accusés de publication invalides")
            item.pop("ticket")
            item.update(status="published" if receipts else "available", receipts=receipts, updated=time.time())
            self.save(records)

    def idea(self, target, media):
        branch(target)
        if media not in ("photo", "video"):
            raise ValueError("Support inconnu")
        places = ["un observatoire au crépuscule", "une serre après la pluie", "un phare au lever du jour",
                  "un atelier de céramique", "un théâtre désert", "une librairie au bord du canal",
                  "un jardin de citronniers", "une gare de montagne", "une plage de sable noir"]
        actions = ["déplie une carte ancienne", "suit un reflet dans un miroir", "retient un ruban dans le vent",
                   "découvre une lettre cachetée", "ajuste un appareil argentique", "allume une petite lanterne",
                   "dessine une constellation", "accorde un violon", "développe un tirage photographique"]
        styles = (["reportage lumineux", "comédie douce", "aventure contemplative"] if target == PUBLIC
                  else ["portrait intime en clair-obscur", "coulisses privées en tenue de soirée", "élégance nocturne"])
        camera = (["portrait au 85 mm", "plan large avec reflet au premier plan", "contre-plongée au 35 mm"]
                  if media == "photo" else ["travelling avant puis gros plan", "panoramique lent puis plan fixe",
                                             "caméra à l’épaule puis recul vers le décor"])
        records = self.records()
        for _ in range(48):
            prompt = (f"Dans {random.choice(places)}, le personnage {random.choice(actions)}. "
                      f"Ambiance {random.choice(styles)}, {random.choice(camera)}.")
            if not repeated(records, concept(prompt)):
                return prompt
        raise ValueError("Aucune idée suffisamment différente. Proposez un nouveau décor.")
