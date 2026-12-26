"""Cache éphémère. Aucun accès à un compte Hugging Face."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("/tmp/models")
ASSETS = json.loads(Path(__file__).with_name("models.lock.json").read_text())
GROUPS = {item["group"] for item in ASSETS}
_verified = {}
_lock = threading.Lock()


def valid(path, asset):
    if not path.is_file() or path.stat().st_size != asset["size"]:
        return False
    stat = path.stat()
    key = (stat.st_ino, stat.st_mtime_ns, asset["digest"])
    if _verified.get(path) == key:
        return True
    scheme, expected = asset["digest"].split(":")
    if scheme == "git":
        digest = hashlib.sha1(f"blob {stat.st_size}\0".encode())
    elif scheme == "sha256":
        digest = hashlib.sha256()
    else:
        raise ValueError(scheme)
    with path.open("rb") as stream:
        while chunk := stream.read(4 << 20):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        return False
    _verified[path] = key
    return True


def fetch(asset, root):
    dest = root / asset["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    control = Path(str(part) + ".aria2")
    for attempt in range(3):
        try:
            if asset["size"] < 2**20:
                with urlopen(asset["url"], timeout=45) as response:
                    part.write_bytes(response.read(asset["size"] + 1))
            else:
                subprocess.run([
                    "aria2c", "--no-conf", "--check-certificate=true", "--continue=true",
                    "--file-allocation=none", "--auto-file-renaming=false", "--allow-overwrite=true",
                    "--summary-interval=0", "--console-log-level=error", "--max-tries=5",
                    "--retry-wait=4", "--timeout=90", "-x4", "-s4", "-k16M",
                    "-d", str(dest.parent), "-o", part.name, asset["url"]
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3600)
            if not valid(part, asset):
                part.unlink(missing_ok=True)
                control.unlink(missing_ok=True)
                raise ValueError("taille ou empreinte invalide")
            part.replace(dest)
            _verified[dest] = _verified.pop(part)
            return
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if attempt == 2:
                raise RuntimeError(f"Échec du téléchargement vérifié de {asset['path']}") from error
            time.sleep(2**attempt)


def prepare(groups=None, progress=print, root=ROOT):
    groups = GROUPS if groups is None else set(groups)
    if not groups or groups - GROUPS:
        raise ValueError("Groupe de modèles inconnu")
    with _lock:
        root.mkdir(parents=True, exist_ok=True)
        assets = [a for a in ASSETS if a["group"] in groups]
        total = sum(a["size"] for a in assets)
        pending = []
        progress(dict(stage="verification", total=total, percent=0))
        for a in assets:
            dest = root / a["path"]
            if not valid(dest, a):
                dest.unlink(missing_ok=True)
                pending.append(a)
        # st_size peut inclure les trous d'un fichier partiel d'aria2.
        remaining = sum(a["size"] for a in pending)
        for a in pending:
            part = root / (a["path"] + ".part")
            if part.exists():
                remaining -= min(a["size"], getattr(part.stat(), "st_blocks", 0) * 512)
        if pending and shutil.disk_usage(root).free < remaining + 3_000_000_000:
            raise OSError(f"Espace insuffisant dans {root}, prévoir {remaining / 1e9 + 3:.2f} Go libres")
        pending.sort(key=lambda a: -a["size"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(fetch, a, root): a for a in pending}
            try:
                while jobs:
                    done, _ = wait(jobs, timeout=3, return_when=FIRST_EXCEPTION)
                    for job in done:
                        job.result()
                        del jobs[job]
                    loaded = total - sum(a["size"] for a in jobs.values())
                    for a in jobs.values():
                        try:
                            info = (root / (a["path"] + ".part")).stat()
                            loaded += min(a["size"], getattr(info, "st_blocks", 0) * 512)
                        except FileNotFoundError:
                            continue
                    progress(dict(stage="download", bytes=loaded, total=total,
                                  percent=min(99, int(loaded * 100 / total)), remaining=len(jobs)))
            finally:
                for job in jobs:
                    job.cancel()
        if root == ROOT:
            link_hub(assets)
        result = dict(stage="cached", bytes=total, total=total, percent=100,
                      reused=len(assets) - len(pending), files=len(assets))
        progress(result)
        return result


def link_hub(assets):
    """Expose les mêmes fichiers aux bibliothèques appelant hf_hub_download en mode hors ligne."""
    for a in assets:
        if not a["url"].startswith("https://huggingface.co/"):
            continue
        owner, repo, _, rev, name = a["url"].split("/", 7)[3:]
        directory = ROOT / "hub" / f"models--{owner}--{repo}"
        snapshot = directory / "snapshots" / rev / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            snapshot.symlink_to(ROOT / a["path"])
        (directory / "refs").mkdir(exist_ok=True)
        (directory / "refs/main").write_text(rev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", action="store_true")
    parser.add_argument("groups", nargs="*")
    args = parser.parse_args()

    def show(event):
        if args.boot:
            print("JOSIANNE_BOOT=" + str(30 + event["percent"] * 29 // 100), flush=True)
        print(json.dumps(event), flush=True)

    prepare(args.groups or None, show)
