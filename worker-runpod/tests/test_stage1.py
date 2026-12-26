import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import warmup
from comfy_client import graph, WORKFLOWS
from director import build_request, render, validate_request, FIELDS
from train_lora import config, normalize, ANGLES, run_trainer, training_error
from build.sources import configure_flux_adapter


class StageOne(unittest.TestCase):
    def test_assets(self):
        names = {a["path"] for a in warmup.ASSETS}
        self.assertEqual(len(names), len(warmup.ASSETS))
        self.assertEqual(warmup.GROUPS, {"flux", "identity", "director", "sync", "music", "voice", "foley", "wan"})
        for a in warmup.ASSETS:
            self.assertNotIn("..", Path(a["path"]).parts)
            self.assertFalse(Path(a["path"]).is_absolute())
            self.assertGreater(a["size"], 0)
            self.assertRegex(a["digest"], r"^(sha256:[a-f0-9]{64}|git:[a-f0-9]{40})$")
            self.assertRegex(a["url"], r"^https://(huggingface.co/.+/resolve/[a-f0-9]{40}/|github.com/xinntao/facexlib/releases/download/v)")
        self.assertLess(sum(a["size"] for a in warmup.ASSETS), 90_000_000_000)
        for file in ("flux/transformer/diffusion_pytorch_model.safetensors.index.json",
                     "flux/scheduler/scheduler_config.json", "flux/vae/config.json",
                     "sync/latentsync_unet.pt", "f5/model_1250000.safetensors",
                     "mmaudio/weights/mmaudio_small_44k.pth", "music/model.safetensors",
                     "schnell-adapter/pytorch_lora_weights.safetensors"):
            self.assertIn(file, names)

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "asset"
            path.write_bytes(b"abc")
            row = {"size": 3, "digest": "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
            self.assertTrue(warmup.valid(path, row))
            self.assertTrue(warmup.valid(path, row))
            path.unlink()
            path.write_bytes(b"ab")
            self.assertFalse(warmup.valid(path, row))
            path.write_bytes(b"xyz")
            warmup._verified.clear()
            self.assertFalse(warmup.valid(path, row))
            with self.assertRaises(ValueError):
                warmup.prepare(["unknown"], root=Path(d))

    def test_graphs(self):
        self.assertEqual(len(list(WORKFLOWS.glob("*.json"))), 4)
        for path in WORKFLOWS.glob("*.json"):
            nodes = graph(path.stem, seed=83)
            seen = set()
            def visit(key, ancestors):
                self.assertNotIn(key, ancestors)
                seen.add(key)
                for value in nodes[key]["inputs"].values():
                    if isinstance(value, list):
                        self.assertEqual(len(value), 2)
                        self.assertGreaterEqual(value[1], 0)
                        visit(value[0], ancestors | {key})
            for key, spec in nodes.items():
                if spec["class_type"] in ("SaveVideo", "SaveImage", "StudioLatentSync"):
                    visit(key, set())
            self.assertEqual(set(nodes), seen, path.name)

    def test_5_seconds(self):
        for vertical in (False, True):
            g = graph("wan22_i2v", vertical=vertical, seed=608)
            self.assertEqual(g["14"]["inputs"]["length"] / g["15"]["inputs"]["fps"], 5)
            self.assertEqual(g["6"]["inputs"]["length"] % 4, 1)
            w, h = (g["6"]["inputs"][k] for k in ("width", "height"))
            self.assertEqual(w/h, 9/16 if vertical else 16/9)
            self.assertEqual(g["11"]["inputs"]["end_at_step"], g["12"]["inputs"]["start_at_step"])
            self.assertEqual(g["12"]["inputs"]["noise_seed"], 608)
            self.assertEqual(g["12"]["inputs"]["add_noise"], "disable")

    def test_flux(self):
        for name in ("flux_lora", "flux_dataset"):
            g = graph(name, "A portrait", seed=9)
            self.assertEqual(g["2"]["inputs"]["text"], "A portrait")
            self.assertEqual(g["5"]["inputs"]["steps"], 4)
            self.assertEqual(g["5"]["inputs"]["cfg"], 1)
            self.assertEqual(g["10"]["class_type"], "ApplyPulidFlux" if name.endswith("dataset") else "LoraLoaderModelOnly")
        self.assertEqual(len(set(ANGLES)), 12)

    def test_training(self):
        spec = config("/tmp/data", "/tmp/out", "jsn001", 800, 16)["config"]["process"][0]
        self.assertFalse(spec["save"]["push_to_hub"])
        self.assertEqual(spec["train"]["noise_scheduler"], "flowmatch")
        self.assertIn("schnell-adapter", spec["model"]["assistant_lora_path"])
        with self.assertRaises(ValueError):
            config("data", "out", "../outside", 800, 16)
        with self.assertRaises(ValueError):
            config("data", "out", "jsn001", 50000, 16)

    def test_offline_flux_adapter(self):
        call = 'pipe.load_lora_weights(self.model_config.lora_path, adapter_name="lora1")'
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "stable_diffusion_model.py"
            path.write_text("if True:\n" + " " * 20 + call + "\nif False:\n" + " " * 12 + call)
            configure_flux_adapter(path)
            fixed = path.read_text()
            compile(fixed, str(path), "exec")
            self.assertEqual(fixed.count(call), 1)
            self.assertIn("weight_name=os.path.basename(adapter_file)", fixed)
            self.assertIn("os.path.dirname(adapter_file)", fixed)
            self.assertIn("local_files_only=True, use_safetensors=True", fixed)
            with self.assertRaises(RuntimeError):
                configure_flux_adapter(path)

    def test_trainer_progress_and_error(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "run.py"
            job = Path(d) / "job.json"
            script.write_text('import sys\nprint("character:  25%|##   | 200/800 [00:30]", file=sys.stderr)')
            events = []
            run_trainer(job, 800, events.append, cwd=d)
            self.assertEqual([events[-1][k] for k in ("stage","step","steps","percent")], ["training",200,800,25])
            script.write_text('raise ValueError("When using the offline mode, you must specify a weight_name.")')
            with self.assertRaisesRegex(RuntimeError, "weight_name"):
                run_trainer(job, 800, events.append, cwd=d)
            message = training_error("ValueError: /tmp/session_123/file.json hf_secret", 1)
            self.assertNotIn("session_123", message)
            self.assertNotIn("hf_secret", message)
            self.assertIn("Mémoire GPU",training_error("torch.OutOfMemoryError: CUDA out of memory.",1))

    def test_photo_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"input.jpg"
            dest = Path(d)/"out.png"
            Image.new("RGB", (800, 2200)).save(file)
            normalize(file, dest)
            with Image.open(dest) as image:
                self.assertEqual(image.height, 2048)
                self.assertEqual(image.format, "PNG")
            Image.new("RGB", (40, 100)).save(file)
            with self.assertRaises(ValueError):
                normalize(file, dest)

    def test_scenario(self):
        for duration in (10, 15, 20, 30):
            args = validate_request({"prompt": "Bonjour", "mode": "improve", "duration": duration})
            req = build_request(*args)
            count = duration // 5
            size = req["response_format"]["json_schema"]["schema"]["properties"]["shots"]
            self.assertEqual((size["minItems"], size["maxItems"]), (count, count))
            shot = {k: "Bonjour" for k in FIELDS}
            value = json.dumps({"shots": [shot] * count})
            output = render(value, duration, 'Il dit "Bonjour"')
            self.assertEqual(output["prompt"].count("« Bonjour »"), count)
            with self.assertRaises(ValueError):
                render(value, duration, 'Il dit "Au revoir"')
        with self.assertRaises(ValueError):
            render('{"shots":[]}', 10)
        for data in ({"mode": "improve"}, {"duration": 12}, {"ratio": "4:3"}, {"mode": "other"}):
            with self.assertRaises(ValueError):
                validate_request(data)


if __name__ == "__main__":
    unittest.main()
