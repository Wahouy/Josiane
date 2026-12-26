"""Récupération des moteurs sur des révisions fixes, sans historique Git dans l'image."""
import subprocess
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPOS = {
    "ComfyUI": ("comfyanonymous/ComfyUI", "265adad858e1f31b66cd3523a02b16f5d34ced52"),
    "pulid": ("lldacing/ComfyUI_PuLID_Flux_ll", "7c7362b806c2c0f4bde8742ada9e7cb05b44d249"),
    "ai-toolkit": ("ostris/ai-toolkit", "2e7b2d9926de40a7b9119322c1d8fc085b1283e4"),
    "LatentSync": ("bytedance/LatentSync", "a229c3948406bc2cf6eaf4873e662e70c6a04746"),
    "MMAudio": ("hkchengrex/MMAudio", "974010a026c731054592d8f777218bd9d85a6c24"),
    "F5-TTS": ("SWivid/F5-TTS", "be7dfb6215f44f18c0a74d05f4574fb42e0f3ca2"),
}


def checkout(name):
    repo, rev = REPOS[name]
    folder = Path("/opt") / name
    folder.mkdir()
    for args in (["init", "-q"], ["fetch", "--quiet", "--depth=1", f"https://github.com/{repo}.git", rev],
                 ["checkout", "--quiet", "--detach", rev]):
        subprocess.run(["git", *args], cwd=folder, check=True, timeout=180)
    shutil.rmtree(folder / ".git")


def replace(file, old, new):
    path = Path(file)
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Source inattendue dans {file}")
    path.write_text(text.replace(old, new))


def configure_flux_adapter(file):
    """Le chargeur Flux de cette révision ne fournit pas weight_name en mode hors ligne."""
    # Cibler uniquement la fusion Flux. La branche non Flux emploie le même appel.
    prefix = "                    "
    call = 'pipe.load_lora_weights(self.model_config.lora_path, adapter_name="lora1")'
    fixed = (
        "adapter_file = self.model_config.lora_path",
        "pipe.load_lora_weights(",
        "    os.path.dirname(adapter_file),",
        "    weight_name=os.path.basename(adapter_file),",
        '    adapter_name="lora1", local_files_only=True, use_safetensors=True,',
        ")",
    )
    replace(file, "\n" + prefix + call, "".join("\n" + prefix + line for line in fixed))


def configure_training_progress(file):
    """Repères indépendants de tqdm, sans transmettre les données d'entraînement."""
    for anchor, phase in (
        ("        self.sd.load_model()", "model"),
        ("        self.before_dataset_load()", "dataset"),
        ("        self.hook_before_train_loop()", "first_batch"),
        ("            self.save()", "final"),
    ):
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        replace(file, "\n" + anchor + "\n",
                f'\n{indent}print("JOSIANNE_PHASE={phase}", flush=True)\n{anchor}\n')
    # La boucle est indexée à partir de zéro, et sauvegarde après le calcul du lot.
    replace(file, "self.step_num % self.save_config.save_every == 0",
            "(step + 1) % self.save_config.save_every == 0 and step + 1 < self.train_config.steps")
    replace(file, "                        self.save(self.step_num)\n",
            '                        self.save(step + 1)\n'
            '                        print(f"JOSIANNE_SAVED={step + 1}", flush=True)\n')
    replace(file, "                self.step_num = step + 1\n",
            '                self.step_num = step + 1\n'
            '                print(f"JOSIANNE_STEP={self.step_num}", flush=True)\n')


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(checkout, REPOS))
    configure_flux_adapter("/opt/ai-toolkit/toolkit/stable_diffusion_model.py")
    configure_training_progress("/opt/ai-toolkit/jobs/process/BaseSDTrainProcess.py")
    # Refus explicite si PuLID ne détecte pas de visage. Ne pas entraîner une identité arbitraire.
    replace("/opt/pulid/pulidflux.py", 'logging.warning("PuLID warning: No faces detected in any of the given images, returning unmodified model.")',
            'raise ValueError("Aucun visage exploitable dans la référence")')
    Path("/opt/pulid").rename("/opt/ComfyUI/custom_nodes/pulid")
    replace("/opt/LatentSync/scripts/inference.py", '"stabilityai/sd-vae-ft-mse"', '"/tmp/models/sync/vae"')
    replace("/opt/MMAudio/mmaudio/model/utils/features_utils.py",
            "hf-hub:apple/DFN5B-CLIP-ViT-H-14-384", "hf-hub:apple/DFN5B-CLIP-ViT-H-14-378")
    Path("/opt/LatentSync/checkpoints").symlink_to("/tmp/models/sync")
    shutil.rmtree("/opt/ComfyUI/models")
    Path("/opt/ComfyUI/models").symlink_to("/tmp/models/comfy")
    for folder in ("F5-TTS/data", "F5-TTS/docs", "MMAudio/examples", "LatentSync/assets"):
        path = Path("/opt") / folder
        if path.is_dir():
            shutil.rmtree(path)
