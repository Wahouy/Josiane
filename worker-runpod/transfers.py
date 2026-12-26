"""Transferts par blocs sur une seule file Runpod, sans stockage externe."""
import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path

CHUNK = 4 * 1024 * 1024
LIMITS = {"reference.png": 24 << 20, "voice.wav": 12 << 20, "character.safetensors": 768 << 20}
OUTPUTS = set(LIMITS) | {"profile.json", "photo.png", "video.mp4"}
TOKEN = re.compile(r"[0-9a-f]{48}")
TTL = 900


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(path):
    return {"size": path.stat().st_size, "sha256": digest(path)}


def decode(value):
    if not isinstance(value, str) or not 0 < len(value) <= 4*((CHUNK+2)//3):
        raise ValueError("Bloc trop long ou vide")
    blob = base64.b64decode(value, validate=True)
    if not 0 < len(blob) <= CHUNK:
        raise ValueError("Taille de bloc invalide")
    return blob


class Sessions:
    def __init__(self, base=None):
        self.base = Path(base or tempfile.gettempdir()).resolve()

    def create(self):
        token = secrets.token_hex(24)
        folder = self.base / ("session_" + token)
        folder.mkdir(mode=0o700)
        return token, folder

    def get(self, token):
        if not isinstance(token, str) or not TOKEN.fullmatch(token):
            raise ValueError("Identifiant de transfert invalide")
        folder = self.base / ("session_" + token)
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Transfert expiré ou worker remplacé. Reprendre le transfert.")
        return folder

    def purge(self, token):
        shutil.rmtree(self.get(token))

    def expire(self, all_sessions=False):
        for folder in self.base.glob("session_*"):
            if not TOKEN.fullmatch(folder.name[8:]) or folder.is_symlink() or not folder.is_dir():
                continue
            if all_sessions or time.time()-folder.stat().st_mtime > TTL:
                self.purge(folder.name[8:])

    def begin(self, manifest):
        if not isinstance(manifest, dict) or not manifest or not set(manifest) <= LIMITS.keys():
            raise ValueError("Manifeste de transfert invalide")
        for name, spec in manifest.items():
            if (not isinstance(spec, dict) or type(spec.get("size")) is not int
                    or not 0 < spec["size"] <= LIMITS[name]
                    or not re.fullmatch("[a-f0-9]{64}", str(spec.get("sha256")))):
                raise ValueError(f"Taille ou empreinte invalide pour {name}")
        self.expire()
        if sum(1 for path in self.base.glob("session_*") if TOKEN.fullmatch(path.name[8:])) >= 4:
            raise RuntimeError("Quatre transferts en attente de clôture")
        token, folder = self.create()
        (folder / "upload.json").write_text(json.dumps(manifest))
        return {"transfer": token, "chunk_size": CHUNK}

    def write(self, data):
        folder = self.get(data["transfer"])
        manifest = json.loads((folder / "upload.json").read_text())
        name, pos = data["file"], data["offset"]
        if name not in manifest or type(pos) is not int or pos < 0:
            raise ValueError("Fichier ou position invalide")
        file = folder / name
        blob = decode(data["data"])
        size = file.stat().st_size if file.exists() else 0
        if pos + len(blob) > manifest[name]["size"] or pos > size:
            raise ValueError("Bloc hors limites")
        if pos < size:
            with file.open("rb") as src:
                src.seek(pos)
                if src.read(len(blob)) != blob:
                    raise ValueError("Bloc déjà reçu avec un contenu différent")
        else:
            with file.open("ab") as out:
                out.write(blob)
        return {"received": file.stat().st_size}

    def consume(self, data):
        if "transfer" in data:
            token = data["transfer"]
            folder = self.get(token)
            if not (folder / "upload.json").is_file() or "files" in data:
                raise ValueError("Transfert non disponible en entrée")
            manifest = json.loads((folder / "upload.json").read_text())
            for name, spec in manifest.items():
                file = folder / name
                if not file.exists() or file.stat().st_size != spec["size"]:
                    raise ValueError(f"Transfert incomplet pour {name}")
                if digest(file) != spec["sha256"]:
                    self.purge(token)
                    raise ValueError(f"Empreinte invalide pour {name}")
            (folder / "upload.json").unlink()
            return token, folder
        files = data.get("files", {})
        if not isinstance(files, dict) or not set(files) <= LIMITS.keys():
            raise ValueError("Média inconnu")
        token, folder = self.create()
        try:
            for name, value in files.items():
                (folder / name).write_bytes(decode(value))
            return token, folder
        except BaseException:
            self.purge(token)
            raise

    def publish(self, token, paths, metadata):
        folder = self.get(token)
        result = folder / "result"
        result.mkdir()
        manifest = {}
        for file in paths:
            if file.name not in OUTPUTS or file.is_symlink() or file.resolve().parent != folder:
                raise ValueError("Sortie inattendue")
            file = file.rename(result / file.name)
            manifest[file.name] = describe(file)
        for file in folder.iterdir():
            if file != result:
                if file.is_dir() and not file.is_symlink():
                    shutil.rmtree(file)
                else:
                    file.unlink()
        (folder / "export.json").write_text(json.dumps(manifest))
        return {"transfer": token, "files": manifest, "chunk_size": CHUNK, "metadata": metadata}

    def read(self, data):
        folder = self.get(data["transfer"])
        manifest = json.loads((folder / "export.json").read_text())
        name, pos = data["file"], data["offset"]
        if name not in manifest or type(pos) is not int or not 0 <= pos < manifest[name]["size"]:
            raise ValueError("Lecture hors limites")
        with (folder / "result" / name).open("rb") as stream:
            stream.seek(pos)
            blob = stream.read(CHUNK)
        return {"data": base64.b64encode(blob).decode("ascii"), "offset": pos, "next": pos+len(blob)}

    def route(self, data):
        action = data["action"]
        if action == "begin_upload":
            return self.begin(data["files"])
        token = data["transfer"]
        if action in ("upload_chunk", "download_chunk"):
            response = self.write(data) if action == "upload_chunk" else self.read(data)
            os.utime(self.get(token), None)
            return response
        if action == "complete":
            manifest = json.loads((self.get(token) / "export.json").read_text())
            if data.get("files") != manifest:
                raise ValueError("Le client n’a pas confirmé les empreintes des fichiers")
        elif action != "discard":
            raise ValueError("Commande de transfert inconnue")
        self.purge(token)
        return {"status": "purged"}
