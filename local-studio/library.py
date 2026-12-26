"""Bibliothèque locale, sans chemin libre fourni par le navigateur."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import secrets

from production_client import local_profile, PROFILES
from stock_and_dedup import Stock, PUBLIC


def read(path, fallback=None):
    if not path.is_file() or path.is_symlink():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.flush()
        os.fsync(out.fileno())
    Path(out.name).replace(path)


def media(root, path):
    if not re.fullmatch(r"/media/(outputs/(?:(?:public_sfw|exclusive_nsfw)/(?:[a-f0-9]{32}|sans_personnage)/)?[a-f0-9]{32}\.(mp4|png)|characters/[a-f0-9]{32}/(reference\.png|voice\.wav))", path):
        raise ValueError("Média inconnu")
    out = root / path[7:]
    if out.resolve() != root.resolve() / path[7:] or out.is_symlink() or not out.is_file():
        raise ValueError("Média indisponible")
    return out


class Library:
    def __init__(self, root):
        self.root = root
        self.settings = root / "studio.json"
        self.prefs = read(self.settings, {})

    def update(self, **fields):
        self.prefs.update(fields)
        save(self.settings, self.prefs)

    def script(self, data, result):
        uid = secrets.token_hex(16)
        item = dict(id=uid, action="generate_prompt", time=time.time(), mode=data["mode"],
                    idea=data.get("prompt", ""), prompt=result["prompt"], duration=data.get("duration", 10),
                    ratio=data.get("ratio", "16:9"), resource=data.get("resource", "video"),
                    branch=data.get("branch", PUBLIC), shots=result["shots"])
        save(self.root / "history" / (uid + ".json"), item)

    def edit(self, data):
        who = data.get("character_id")
        if data["action"] == "select" and not who:
            self.update(selected=None)
            return
        profile, paths = local_profile(who, self.root)
        folder = paths["reference.png"].parent
        if folder.resolve() != self.root.resolve() / "characters" / who:
            raise ValueError("Chemin de profil invalide")
        if data["action"] == "select":
            self.update(selected=who)
        elif data["action"] == "rename":
            name = data["name"].strip()
            if not 1 <= len(name) <= 80:
                raise ValueError("Nom de 1 à 80 caractères requis")
            save(folder / "profile.json", {**profile, "name": name})
        elif data["action"] == "delete":
            if any(f.name not in PROFILES for f in folder.iterdir()):
                raise ValueError("Ce dossier contient des fichiers supplémentaires. Suppression refusée.")
            shutil.rmtree(folder)
            (self.root / "history" / (who + ".json")).unlink(missing_ok=True)
            if self.prefs.get("selected") == who:
                self.update(selected=None)

    def listing(self):
        characters, history, scripts, damaged = [], [], [], 0
        for file in (self.root / "characters").glob("*/profile.json"):
            who = file.parent.name
            try:
                profile, files = local_profile(who, self.root)
                if not all(path.is_file() for path in files.values()):
                    raise ValueError()
                person = dict(id=who, name=profile["name"])
                if (profile.get("training") or {}).get("partial"):
                    person["training"] = profile["training"]
                characters.append(person)
            except (OSError, KeyError, ValueError, TypeError):
                damaged += 1
        for file in (self.root / "history").glob("*.json"):
            try:
                item = read(file)
                if item["action"] == "generate_prompt":
                    scripts.append({k: item.get(k) for k in ("id", "time", "prompt", "ratio", "duration", "resource", "branch")})
                elif item["action"] in ("photo", "video"):
                    link = "/media/" + item["path"].replace("\\", "/")
                    media(self.root, link)
                    history.append(dict(url=link, **{k: item.get(k) for k in
                                   ("id", "prompt", "action", "time", "options", "character_id", "branch", "approved")}))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                damaged += 1
        try:
            stocks = Stock(self.root).inventory(self.prefs.get("selected"))
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            stocks = None
            damaged += 1
        return dict(stocks=stocks, characters=sorted(characters, key=lambda x: x["name"].casefold()),
                    scripts=sorted(scripts, key=lambda x: x["time"], reverse=True),
                    history=sorted(history, key=lambda x: x["time"], reverse=True),
                    damaged=damaged, **self.prefs)
