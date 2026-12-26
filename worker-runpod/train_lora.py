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
import time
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
        "save": {"dtype": "float16", "save_every": 100, "max_step_saves_to_keep": 2,
                 "save_format": "safetensors", "push_to_hub": False},
        "datasets": [{"folder_path": str(data), "caption_ext": "txt", "caption_dropout_rate": 0.0,
                      "shuffle_tokens": False, "cache_latents_to_disk": True, "resolution": [768, 1024],
                      "num_workers": 0, "prefetch_factor": None}],
        "train": {"batch_size": 1, "steps": steps, "gradient_accumulation_steps": 1,
                  "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": True,
                  "cache_text_embeddings": True,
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
            client.report = lambda event: report(dict(event, index=i+1, total=len(ANGLES)))
            report({"stage": "dataset", "index": i + 1, "total": len(ANGLES)})
            detail = f"{angle}, {LIGHT[i % len(LIGHT)]}, plain background"
            prompt = f"Realistic photograph of one person, {detail}, natural skin texture, sharp eyes."
            result = client.execute(graph("flux_dataset", prompt))
            normalize(result, data / f"view{i:02}.png")
            (data / f"view{i:02}.txt").write_text(f"photo of {token} person, {detail}")
    return data


def training_error(tail, code):
    """Ne pas recopier le fichier de configuration, les légendes ou les chemins de session."""
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not re.match(r"^(?:[\w.]+(?:Error|Exception)|Error running job):", line):
            continue
        if "out of memory" in line.lower():
            return "Mémoire GPU insuffisante pendant l’entraînement du LoRA."
        if "no space left" in line.lower():
            return "Disque temporaire saturé pendant l’entraînement du LoRA."
        line = re.sub(r"/tmp/session_[^\s'\"]+", "[session]", line)
        line = re.sub(r"(?i)(?:bearer\s+|rpa_|hf_)[^\s,;]+", "[masqué]", line)
        return "Entraînement LoRA · " + line[:270]
    return f"Entraînement LoRA interrompu (code {code}). Consultez les journaux du worker."


def gpu_usage():
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL)
        gpu, memory = map(int, raw.splitlines()[0].split(","))
        return {"gpu": gpu, "vram": memory}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


PHASES = {"start": "Initialisation du moteur", "model": "Chargement de FLUX et fusion Schnell",
          "dataset": "Encodage des portraits", "first_batch": "Calcul du premier lot",
          "train": "Apprentissage", "final": "Écriture du LoRA"}


def run_trainer(job, steps, report, cwd="/opt/ai-toolkit", timeout=10800, stall=300):
    env = dict(os.environ, TMPDIR=str(job.parent), WANDB_MODE="disabled", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONPATH="/opt/train-libs", PYTHONUNBUFFERED="1")
    # Un seul processus CUDA. Ne pas hériter d'un rendez-vous distribué de l'hôte.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    started = advanced = heartbeat = time.monotonic()
    pattern = re.compile(rf"JOSIANNE_STEP=(\d+)\b|character:[^\r\n]*?\b(\d+)/{steps}\b")
    last_step, saved, tail, phase = 0, 0, "", "start"
    report({"stage": "training", "steps": steps, "label": PHASES[phase]})
    # Deux descripteurs distincts pour ne jamais bloquer le processus sur un tube plein.
    log = job.with_suffix(".log")
    with log.open("wb") as out, log.open("rb") as reader, subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("train_watch.py").resolve()), str(job)], cwd=cwd, env=env,
            stdout=out, stderr=subprocess.STDOUT) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=min(2, stall))
                except subprocess.TimeoutExpired:
                    code = None
                chunk = reader.read()
                now = time.monotonic()
                before = (phase, last_step, saved)
                if chunk:
                    tail = (tail + chunk.decode("utf-8", errors="replace"))[-32768:]
                    for marker in re.findall(r"JOSIANNE_PHASE=(\w+)", tail):
                        if marker in PHASES and list(PHASES).index(marker) > list(PHASES).index(phase):
                            phase = marker
                    for explicit, fallback in pattern.findall(tail):
                        step = int(explicit or fallback)
                        if last_step < step <= steps:
                            last_step = step
                            if phase != "final":
                                phase = "train"
                    for marker in re.findall(r"JOSIANNE_SAVED=(\d+)", tail):
                        if saved < int(marker) < steps:
                            saved = int(marker)
                changed = before != (phase, last_step, saved)
                if changed:
                    advanced = now
                if changed or now - heartbeat >= 15:
                    event = dict(stage="training", steps=steps, label=PHASES[phase],
                                 elapsed=int(now-started), idle=int(now-advanced))
                    if last_step:
                        event.update(step=last_step, percent=min(99, last_step*100//steps))
                    if saved:
                        event["saved"] = saved
                    if now - heartbeat >= 15 or phase != before[0] or saved != before[2]:
                        heartbeat = now
                        event.update(gpu_usage())
                        frames = re.findall(r"JOSIANNE_STACK=([\w.: <>-]{1,240})", tail)
                        if frames:
                            event["trace"] = frames[-1]
                        print(json.dumps(event, ensure_ascii=False), flush=True)
                    report(event)
                if code is not None:
                    if code:
                        message = training_error(tail, code)
                        print(message, flush=True)
                        raise RuntimeError(message)
                    return
                if now - advanced >= stall:
                    raise TimeoutError(f"LoRA sans progression depuis {stall} s · {PHASES[phase]} · étape {last_step}/{steps}")
                if now - started >= timeout:
                    raise TimeoutError("Délai d’entraînement du LoRA dépassé")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def validate_lora(file):
    from safetensors import safe_open
    import numpy as np

    with safe_open(file, framework="np") as weights:
        keys = set(weights.keys())
        pairs = {}
        for key in keys:
            tensor = weights.get_tensor(key)
            if not tensor.size or not np.isfinite(tensor).all():
                raise ValueError("Poids LoRA vides ou non finis")
            match = re.fullmatch(r"(.+)\.lora_(A|B|down|up)\.weight", key)
            if match:
                if tensor.ndim != 2:
                    raise ValueError("Matrice LoRA invalide")
                side = "down" if match[2] in ("A", "down") else "up"
                pairs.setdefault(match[1], {})[side] = (tensor.shape, bool(tensor.any()))
        if not pairs or any(set(p) != {"down", "up"} or p["down"][0][0] != p["up"][0][1]
                            for p in pairs.values()):
            raise ValueError("Paires de matrices LoRA absentes ou incompatibles")
        if not any(p["down"][1] and p["up"][1] for p in pairs.values()):
            raise ValueError("Le LoRA n’a appris aucun poids exploitable")


def trained_file(job, steps, report, cwd="/opt/ai-toolkit"):
    from safetensors import SafetensorError

    folder = job.parent / "trained/character"
    try:
        run_trainer(job, steps, report, cwd)
        report({"stage": "validate_lora", "step": steps, "steps": steps})
        final = folder / "character.safetensors"
        if not final.is_file():
            raise RuntimeError("Le moteur n’a pas écrit le fichier LoRA final")
        validate_lora(final)
        return final, dict(step=steps, steps=steps, partial=False)
    except (RuntimeError, TimeoutError, ValueError, SafetensorError, OSError) as exc:
        for path in sorted(folder.glob("character_*.safetensors"), reverse=True):
            match = re.fullmatch(r"character_(\d{9})\.safetensors", path.name)
            if not match or not 0 < int(match[1]) < steps or path.is_symlink():
                continue
            try:
                validate_lora(path)
            except (ValueError, SafetensorError, OSError):
                continue
            status = dict(step=int(match[1]), steps=steps, partial=True,
                          reason=str(exc)[:280] if isinstance(exc, (TimeoutError, RuntimeError)) else type(exc).__name__)
            report(dict(stage="recovered", **status))
            return path, status
        raise


def train(photo, destination, steps=800, rank=16, report=print):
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
        file, status = trained_file(job, steps, report)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
            partial = Path(out.name)
        try:
            shutil.copyfile(file, partial)
            os.link(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
    return {"trigger": token, "file": str(destination), "bytes": destination.stat().st_size, "training": status}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("photo", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--steps", type=int, default=800)
    cli.add_argument("--rank", type=int, default=16, choices=[8, 16, 32])
    print(json.dumps(train(**vars(cli.parse_args()))))
