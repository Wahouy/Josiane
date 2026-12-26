"""Recette GPU réelle dans l'image, hors file de jobs. Nécessite une photo et un WAV."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_client import graph, server
from director import director
from train_lora import train
from warmup import prepare


def check_video(path, audio):
    result = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,duration",
        "-of", "json", str(path)]))
    video = next(t for t in result["streams"] if t["codec_type"] == "video")
    if video["codec_name"] != "h264" or abs(float(video["duration"]) - 5) > .05:
        raise RuntimeError(f"Clip inattendu {video}")
    if audio and not any(t["codec_type"] == "audio" for t in result["streams"]):
        raise RuntimeError("Piste audio manquante")


def run(reference, voice):
    if not reference.is_file() or not voice.is_file():
        raise FileNotFoundError("Photo ou voix absente")
    prepare()
    try:
        story = director.generate({"mode": "improve", "duration": 10,
                                   "prompt": "Un portrait au lever du jour. Le personnage regarde la caméra."})
        print(story["prompt"])
    finally:
        director.stop()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="session_") as folder:
        root = Path(folder)
        profile = train(reference, root / "loras/character.safetensors", steps=100, rank=8)
        with server(root) as comfy:
            keyframe = comfy.execute(graph("flux_lora", f"Natural daylight, portrait of {profile['trigger']} person facing the camera."))
            shutil.copyfile(keyframe, root / "input/keyframe.png")
            clip = comfy.execute(graph("wan22_i2v", "The person looks into the camera and begins to speak."))
            check_video(clip, False)
            shutil.copyfile(clip, root / "input/shot.mp4")
            shutil.copyfile(voice, root / "input/voice.wav")
            synced = comfy.execute(graph("latentsync"))
            check_video(synced, True)
    print("Qwen, PuLID, Schnell, LoRA, Wan et LatentSync validés sur GPU.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("reference", type=Path)
    cli.add_argument("voice", type=Path)
    run(**vars(cli.parse_args()))
