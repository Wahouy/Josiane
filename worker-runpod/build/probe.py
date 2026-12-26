"""Vérification publique légère des URL sans téléchargement intégral des grands poids."""
import concurrent.futures
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from warmup import ASSETS, fetch


def check(asset):
    if asset["size"] < 2**20:
        with tempfile.TemporaryDirectory() as work:
            fetch(asset, Path(work))
        return 1
    request = Request(asset["url"], headers={"Range": "bytes=0-31"})
    with urlopen(request, timeout=60) as response:
        value = response.headers.get("Content-Range", "")
        if response.status != 206 or value != f"bytes 0-31/{asset['size']}" or len(response.read(32)) != 32:
            raise OSError(f"{asset['path']} — plage ou taille distante incohérente ({value})")
    return 0


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        full = sum(pool.map(check, ASSETS))
    print(f"{len(ASSETS)} URL accessibles, {full} vérifications intégrales, "
          f"{len(ASSETS)-full} contrôles de taille et de plage.")
