"""Nœuds ComfyUI du studio. Le serveur Comfy reste sur 127.0.0.1."""
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import comfy.sd
import comfy.model_management
import folder_paths
import torch
from safetensors.torch import load_file

MODELS = Path("/tmp/models")


class StudioSchnell:
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "Studio"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load(self):
        base = MODELS / "flux"
        directory = base / "transformer"
        index = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())
        state = {}
        for file in sorted(set(index["weight_map"].values())):
            state.update(load_file(directory / file))
        if set(index["weight_map"]) != state.keys():
            raise ValueError("Fragments FLUX incohérents")
        # La fusion des blocs QKV requiert des opérations non disponibles en float8 sur CPU.
        for key in state:
            state[key] = state[key].to(torch.bfloat16)
        model = comfy.sd.load_diffusion_model_state_dict(state)
        if model is None:
            raise RuntimeError("Checkpoint Schnell non reconnu par ComfyUI")
        del state
        clip_l = load_file(base / "text_encoder/model.safetensors")
        t5 = load_file(base / "text_encoder_2/model.safetensors")
        if "shared.weight" not in t5:
            t5["shared.weight"] = t5["encoder.embed_tokens.weight"]
        clip = comfy.sd.load_text_encoder_state_dicts(
            [clip_l, {k: v.to(torch.bfloat16) for k, v in t5.items()}],
            clip_type=comfy.sd.CLIPType.FLUX)
        vae = comfy.sd.VAE(sd=load_file(base / "vae/diffusion_pytorch_model.safetensors"))
        vae.throw_exception_if_invalid()
        return model, clip, vae


def media(name, suffix):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}" + re.escape(suffix), name):
        raise ValueError("Nom de média refusé")
    directory = Path(folder_paths.get_input_directory()).resolve()
    file = (directory / name).resolve(strict=True)
    if file.parent != directory or not file.is_file():
        raise ValueError("Média extérieur au dossier d’entrée")
    return file


class StudioLatentSync:
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = "sync"
    CATEGORY = "Studio"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("STRING", {"default": "shot.mp4"}),
            "voice": ("STRING", {"default": "voice.wav"}),
            "seed": ("INT", {"default": 8312, "min": 0, "max": 2147483647}),
            "steps": ("INT", {"default": 20, "min": 1, "max": 50}),
            "guidance": ("FLOAT", {"default": 1.5, "min": 0, "max": 5}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def sync(self, video, voice, seed, steps, guidance):
        source, audio = media(video, ".mp4"), media(voice, ".wav")
        output = Path(folder_paths.get_output_directory()).resolve()
        output.mkdir(parents=True, exist_ok=True)
        name = f"synced_{uuid.uuid4().hex}.mp4"
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        with tempfile.TemporaryDirectory(dir=output) as temp:
            work = Path(temp)
            # Noms internes fixes pour les appels FFmpeg de LatentSync.
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source),
                            "-an", "-vf", "fps=25", "-t", "5", "-pix_fmt", "yuv420p",
                            str(work / "clip.mp4")], check=True, timeout=120)
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio),
                            "-af", "apad", "-t", "5", "-ar", "16000", "-ac", "1",
                            str(work / "speech.wav")], check=True, timeout=60)
            env = dict(os.environ, PYTHONPATH="/opt/latent-libs", TMPDIR=temp)
            subprocess.run([sys.executable, "-m", "scripts.inference",
                            "--unet_config_path", "configs/unet/stage2_512.yaml",
                            "--inference_ckpt_path", str(MODELS / "sync/latentsync_unet.pt"),
                            "--video_path", str(work / "clip.mp4"),
                            "--audio_path", str(work / "speech.wav"),
                            "--video_out_path", str(work / "result.mp4"),
                            "--temp_dir", str(work / "intermediate"),
                            "--seed", str(seed), "--inference_steps", str(steps),
                            "--guidance_scale", str(guidance)], check=True,
                           cwd="/opt/LatentSync", env=env, timeout=1200)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-xerror", "-i", str(work / "result.mp4"),
                            "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
                           check=True, timeout=60)
            (work / "result.mp4").replace(output / name)
        return {"ui": {"videos": [{"filename": name, "subfolder": "", "type": "output"}]}}


NODE_CLASS_MAPPINGS = {"StudioSchnell": StudioSchnell, "StudioLatentSync": StudioLatentSync}
