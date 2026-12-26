import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from director import build_request, render, STILL, validate_request, check_revision, RepeatedScript
from train_lora import validate_lora, trained_file, run_trainer, config


class Resilience(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "job.json"
        self.job.write_text("{}")
        self.folder = self.root / "trained/character"
        self.folder.mkdir(parents=True)
        self.runner = self.root / "run.py"
        self.events = []

    def weights(self, filename, value=1):
        save_file({"transformer.attn.lora_A.weight": np.ones((8, 24), dtype=np.float16),
                   "transformer.attn.lora_B.weight": np.full((24, 8), value, dtype=np.float16)}, self.folder / filename)

    def test_real_checkpoint_recovery(self):
        self.weights("character_000000100.safetensors")
        self.weights("character_000000200.safetensors", np.nan)
        (self.folder / "character_000000300.safetensors").write_bytes(b"partial")
        self.runner.write_text('print("JOSIANNE_STEP=306")\nraise RuntimeError("interruption")')
        path, status = trained_file(self.job, 800, self.events.append, self.root)
        self.assertTrue(status["partial"])
        self.assertEqual(path.name, "character_000000100.safetensors")
        self.assertEqual(status["step"], 100)
        self.assertEqual(self.events[-1]["stage"], "recovered")

    def test_final_wins(self):
        self.weights("character_000000100.safetensors")
        self.weights("character.safetensors")
        self.runner.write_text('print("JOSIANNE_SAVED=100")\nprint("JOSIANNE_STEP=800")')
        path, status = trained_file(self.job, 800, self.events.append, self.root)
        self.assertFalse(status["partial"])
        self.assertEqual(path.name, "character.safetensors")
        self.assertEqual(self.events[-2]["saved"], 100)
        self.assertEqual(self.events[-2]["step"], 800)

    def test_no_dummy_weights(self):
        for v in (0, np.inf, np.nan):
            self.weights("bad.safetensors", v)
            with self.assertRaises(ValueError):
                validate_lora(self.folder / "bad.safetensors")

    def test_stall_and_no_orphan(self):
        self.runner.write_text('import time\ntime.sleep(10)')
        with self.assertRaisesRegex(TimeoutError, "sans progression"):
            run_trainer(self.job, 800, self.events.append, self.root, stall=.2)
        args = config("input", "out", "jsn001", 800, 16)["config"]["process"][0]
        self.assertEqual(args["save"]["save_every"], 100)
        self.assertEqual(args["datasets"][0]["num_workers"], 0)
        self.assertIsNone(args["datasets"][0]["prefetch_factor"])

    def test_both_resources_and_branches(self):
        text = '  Les lumières de la rue.\n  '
        for branch in ("public_sfw", "exclusive_nsfw"):
            for resource in ("photo", "video"):
                for mode in ("full", "improve"):
                    data = dict(prompt=text, branch=branch, resource=resource, mode=mode, duration=20)
                    req = build_request(*validate_request(data), resource, branch)
                    self.assertEqual(req["messages"][1]["content"], text)
                    size = req["response_format"]["json_schema"]["schema"]["properties"]["shots"]
                    self.assertEqual(size["maxItems"], 1 if resource == "photo" else 4)
        shot = {k:"Lumière" for k in STILL}
        self.assertEqual(len(render(json.dumps({"shots":[shot]}), 10, resource="photo")["shots"]), 1)
        with self.assertRaises(ValueError):
            render(json.dumps({"shots":[shot, shot]}), 10, resource="photo")

    def test_full_must_change_staging_even_with_formatted_input(self):
        shot = dict(action="Une porte s’ouvre", camera="35 mm fixe", light="Aube",
                    dialogue="Bonjour", sound="Vent", music="Silence")
        original = render(json.dumps({"shots":[shot, shot]}), 10)["prompt"]
        for variant in (shot, dict(shot, light="Midi")):
            with self.assertRaises(RepeatedScript):
                check_revision(original, render(json.dumps({"shots":[variant, shot]}), 10), "full")
        new = render(json.dumps({"shots":[shot, dict(shot, action="Le train démarre")]}), 10, original)
        check_revision(original, new, "full")
        self.assertIn("« Bonjour »", new["prompt"])

    def test_duplicate_photo(self):
        photo = render(json.dumps({"shots":[dict.fromkeys(STILL, "Pluie")]}), 10, resource="photo")
        with self.assertRaises(RepeatedScript):
            check_revision(photo["prompt"], photo, "full")
