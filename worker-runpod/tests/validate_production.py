"""Recette GPU complète du point d'entrée, à lancer dans un worker isolé."""
import argparse
import base64
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handler import dispatch
from editing import probe
from transfers import CHUNK, Sessions, describe


def validate(profile, destination):
    destination = destination.resolve()
    if destination.exists() or destination.suffix != ".mp4":
        raise ValueError("Choisir un nouveau MP4 pour la recette GPU")
    info = json.loads((profile / "profile.json").read_text(encoding="utf-8"))
    media = {name: profile / name for name in ("reference.png", "voice.wav", "character.safetensors")}
    with tempfile.TemporaryDirectory(prefix="recette_") as tmp:
        store = Sessions(tmp)

        def call(action, **kw):
            return dispatch({"action": action, **kw}, print, store)

        try:
            print(call("warmup"))
            token = call("begin_upload", files={k: describe(p) for k, p in media.items()})["transfer"]
            for name, file in media.items():
                with file.open("rb") as src:
                    while data := src.read(CHUNK):
                        call("upload_chunk", transfer=token, file=name, offset=src.tell()-len(data),
                             data=base64.b64encode(data).decode())
            script = call("generate_prompt", mode="improve", duration=10, ratio="16:9",
                          prompt='Dans un jardin le personnage dit « Bonjour, entrez ! » puis ouvre la grille. '
                                 'Lumière matinale, chant des oiseaux, musique instrumentale douce.')
            out = call("video", transfer=token, trigger=info["trigger"], voice_text=info["voice_text"],
                       prompt=script["prompt"], duration=10, ratio="16:9", audio="full", shots=script["shots"])
            meta = out["metadata"]
            if len(meta["quality"]) != 2 or any(not 1 <= len(s["attempts"]) <= 3 for s in meta["quality"]):
                raise ValueError("Nombre de plans ou de tentatives incorrect")
            target = Path(tmp) / "recette.mp4"
            spec = out["files"]["video.mp4"]
            with target.open("wb") as file:
                while file.tell() < spec["size"]:
                    data = call("download_chunk", transfer=token, file="video.mp4", offset=file.tell())
                    file.write(base64.b64decode(data["data"], validate=True))
            if describe(target) != spec:
                raise ValueError("Transfert non conforme")
            streams = probe(target)["streams"]
            if {s["codec_name"] for s in streams} != {"h264", "aac"} or abs(meta["lufs"] + 14) > 1:
                raise ValueError("Encodage ou sonie non conformes")
            destination.parent.mkdir(exist_ok=True, parents=True)
            import shutil
            with target.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if describe(destination) != spec:
                raise ValueError("Copie locale non conforme")
            call("complete", transfer=token, files=out["files"])
            if list(Path(tmp).glob("session_*")):
                raise RuntimeError("Dossier de session non supprimé")
            print(json.dumps(meta, indent=2, ensure_ascii=False))
        finally:
            call("purge")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("profile", type=Path)
    cli.add_argument("destination", type=Path)
    validate(**vars(cli.parse_args()))
