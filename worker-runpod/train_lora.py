"""Création du jeu de données et entraînement Schnell sans publication distante."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from comfy_client import graph, server
from warmup import ROOT, prepare

ANGLES = (
    "front view, neutral expression", "left profile", "right profile",
    "three-quarter view from the left", "three-quarter view from the right",
    "slight low angle", "slight high angle", "front view, natural smile",
    "over-the-shoulder view", "medium shot, looking left", "medium shot, looking right",
    "waist-up, facing camera",
)
LIGHT = ("soft window light", "overcast daylight", "warm side light", "diffuse studio light")


def config(data, output, token, steps, rank):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]{2,31}", token):
        raise ValueError("Identifiant de personnage invalide")
    if not 100 <= steps <= 3000 or rank not in (8, 16, 32):
        raise ValueError("Paramètres d’entraînement invalides")
    job = {
        "type": "sd_trainer", "training_folder": str(output), "device": "cuda:0",
        "trigger_word": token, "network": {"type": "lora", "linear": rank, "linear_alpha": rank},
        "save": {"dtype": "float16", "save_every": steps, "max_step_saves_to_keep": 1,
                 "save_format": "safetensors", "push_to_hub": False},
        "datasets": [{"folder_path": str(data), "caption_ext": "txt", "caption_dropout_rate": 0.0,
                      "shuffle_tokens": False, "cache_latents_to_disk": True, "resolution": [768, 1024]}],
        "train": {"batch_size": 1, "steps": steps, "gradient_accumulation_steps": 1,
                  "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": True,
                  "noise_scheduler": "flowmatch", "optimizer": "adamw8bit", "lr": 0.0001,
                  "skip_first_sample": True, "disable_sampling": True, "dtype": "bf16"},
        "model": {"name_or_path": str(ROOT / "flux"), "is_flux": True,
                  "assistant_lora_path": str(ROOT / "schnell-adapter/pytorch_lora_weights.safetensors"),
                  "quantize": False, "quantize_te": False},
        "sample": {"sampler": "flowmatch", "prompts": [], "sample_steps": 4, "guidance_scale": 1},
    }
    return {"job": "extension", "config": {"name": "character", "process": [job]},
            "meta": {"name": "character", "version": "1.0"}}


def normalize(photo, target):
    with Image.open(photo) as image:
        if min(image.size) < 256 or image.width * image.height > 32_000_000:
            raise ValueError("Photo requise de 256 pixels minimum par côté et 32 Mpx maximum")
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((2048, 2048))
        image.save(target, "PNG")


def dataset(session, photo, token, report):
    data = session / "dataset"
    data.mkdir()
    normalize(photo, data / "source.png")
    (data / "source.txt").write_text(f"portrait photo of {token} person")
    with server(session) as client:
        shutil.copyfile(data / "source.png", session / "input/reference.png")
        for i, angle in enumerate(ANGLES):
            report({"stage": "dataset", "index": i + 1, "total": len(ANGLES)})
            detail = f"{angle}, {LIGHT[i % len(LIGHT)]}, plain background"
            prompt = f"Realistic photograph of one person, {detail}, natural skin texture, sharp eyes."
            result = client.execute(graph("flux_dataset", prompt))
            normalize(result, data / f"view{i:02}.png")
            (data / f"view{i:02}.txt").write_text(f"photo of {token} person, {detail}")
    return data


def train(photo, destination, steps=800, rank=16, report=print):
    from safetensors import safe_open
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU CUDA BF16 requis")
    destination = Path(destination).resolve()
    if destination.suffix != ".safetensors" or destination.exists():
        raise ValueError("La destination doit être un nouveau fichier .safetensors")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with Path(photo).open("rb") as stream:
        token = "jsn" + hashlib.file_digest(stream, "sha256").hexdigest()[:10]
    parent = destination.parent if re.fullmatch("session_[a-f0-9]{48}", destination.parent.name) else Path("/tmp")
    with tempfile.TemporaryDirectory(prefix="session_", dir=parent) as tmp:
        session = Path(tmp)
        spec = config(session / "dataset", session / "trained", token, steps, rank)
        prepare({"identity", "flux"}, report)
        dataset(session, photo, token, report)
        job = session / "job.json"
        job.write_text(json.dumps(spec))
        report({"stage": "training", "steps": steps})
        env = dict(os.environ, TMPDIR=tmp, WANDB_MODE="disabled", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONPATH="/opt/train-libs")
        subprocess.run([sys.executable, "run.py", str(job)], cwd="/opt/ai-toolkit",
                       env=env, check=True, timeout=10800)
        file = session / "trained/character/character.safetensors"
        with safe_open(file, framework="pt", device="cpu") as weights:
            keys = weights.keys()
            if not any("lora" in k.lower() for k in keys):
                raise ValueError("Aucun tenseur LoRA")
            for k in keys:
                if not torch.isfinite(weights.get_tensor(k)).all().item():
                    raise ValueError(f"Tenseur invalide {k}")
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
            partial = Path(out.name)
        try:
            shutil.copyfile(file, partial)
            os.link(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
    return {"trigger": token, "file": str(destination), "bytes": destination.stat().st_size}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("photo", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--steps", type=int, default=800)
    cli.add_argument("--rank", type=int, default=16, choices=[8, 16, 32])
    print(json.dumps(train(**vars(cli.parse_args()))))
