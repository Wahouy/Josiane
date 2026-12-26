"""Vérification locale du protocole avec les vrais fichiers temporaires du worker."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from production_client import run_production, local_profile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker-runpod"))
from transfers import CHUNK, Sessions


class FileBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cloud = self.root / "remote"
        self.cloud.mkdir()
        self.pc = self.root / "local"
        self.store = Sessions(self.cloud)
        self.events = []
        self.data = os.urandom(CHUNK + 101)

    def transfer(self, request):
        if request["action"] == "create_character":
            token, path = self.store.consume(request)
            weights = path / "character.safetensors"
            weights.write_bytes(self.data)
            profile = {"voice_text": "Bonjour", "trigger": "jsntest"}
            (path / "profile.json").write_text(json.dumps(profile))
            return self.store.publish(token, list(path.iterdir()), profile)
        if request["action"] == "video":
            token, path = self.store.consume(request)
            self.assertEqual(request["voice_text"], "Bonjour")
            self.assertEqual((path / "character.safetensors").read_bytes(), self.data)
            result = path / "video.mp4"
            result.write_bytes(self.data)
            return self.store.publish(token, [result], {"duration": 10})
        if request["action"] == "complete":
            self.assertTrue(any((self.pc / "history").glob("*.json")))
        return self.store.route(request)

    def test_roundtrip(self):
        source = self.root / "source"
        source.write_bytes(os.urandom(2048))
        profile = run_production(self.transfer, {"action": "create_character", "name": "Elsa"},
                                 self.events.append, {"reference.png": source, "voice.wav": source}, self.pc)
        self.assertTrue(profile["purged"])
        self.assertFalse(list(self.cloud.iterdir()))
        person, files = local_profile(profile["id"], self.pc)
        self.assertEqual(person["trigger"], "jsntest")
        self.assertEqual(files["character.safetensors"].read_bytes(), self.data)
        result = run_production(self.transfer, {"action": "video", "character_id": profile["id"]},
                                self.events.append, root=self.pc)
        self.assertTrue(result["purged"])
        self.assertEqual((self.pc / result["path"]).read_bytes(), self.data)
        self.assertFalse(list(self.cloud.iterdir()))
        self.assertEqual(len(list((self.pc / "history").glob("*.json"))), 2)

    def test_corrupt_output_rejected(self):
        def damaged(command):
            if command["action"] == "photo":
                token, path = self.store.create()
                photo = path / "photo.png"
                photo.write_bytes(b"abc")
                response = self.store.publish(token, [photo], {})
                (path / "result/photo.png").write_bytes(b"xyz")
                return response
            return self.store.route(command)
        with self.assertRaisesRegex(ValueError, "corrompu"):
            run_production(damaged, {"action": "photo"}, self.events.append, root=self.pc)
        self.assertFalse(list(self.cloud.iterdir()))
        self.assertFalse(list((self.pc / "outputs").iterdir()))


if __name__ == "__main__":
    unittest.main()
