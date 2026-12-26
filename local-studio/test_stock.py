import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from biolink_manager import public_campaign, public_copy
from production_client import wait_for, TrainingStalled
from stock_and_dedup import Stock, PUBLIC, PRIVATE, concept, sha, companion
from telemetry import Monitor


class StockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stock = Stock(self.root)
        self.who = "e"*32
        self.prompt = "  Une femme marche sous la pluie à Paris.\n"

    def add(self, target=PUBLIC, rating="public", prompt=None, content=b"first", number=1, quality=True):
        source = self.root / "source.png"
        source.write_bytes(content)
        prompt = prompt or self.prompt
        record = dict(id=f"{number:032x}", time=time.time(), character_id=self.who, prompt=prompt,
                      action="photo", metadata=dict(quality=[dict(accepted=quality)],
                      editorial=dict(title="Averse", mood="Calme", description="Paris en mai", rating=rating)))
        return self.stock.ingest(source, record, {"branch": target}, concept(prompt), sha(source))

    def test_private_is_never_public_or_read_by_stock(self):
        path = self.add(PRIVATE)
        self.assertIn(PRIVATE, path.parts)
        digest = sha(path)
        original = Path.open
        def guard(file, *args, **kwargs):
            if file == path:
                raise AssertionError("lecture de média privé")
            return original(file, *args, **kwargs)
        with patch.object(Path, "open", guard):
            self.assertEqual(self.stock.inventory(self.who), {PUBLIC: 0, PRIVATE: 1})
            with self.assertRaises(ValueError):
                public_campaign(self.root, digest, self.who, "camille", "Mon reportage")
            _, media, info = self.stock.reserve(digest, PRIVATE, self.who)
            self.assertEqual(media, path)
            self.assertEqual(info["prompt"], self.prompt)

    def test_rating_overrides_public_request(self):
        self.assertIn(PRIVATE, self.add(PUBLIC, "exclusive").parts)
        self.assertEqual(self.stock.inventory(self.who)[PUBLIC], 0)

    def test_unknown_rating_and_failed_quality_block(self):
        self.add(PUBLIC, "unknown")
        self.add(PUBLIC, "public", "Une montgolfière rouge", b"second", 2, False)
        self.assertEqual(self.stock.inventory(self.who), {PUBLIC: 0, PRIVATE: 0})

    def test_public_reservation_and_receipt(self):
        path = self.add()
        digest = sha(path)
        self.assertEqual(self.stock.inventory(None)[PUBLIC], 0)
        campaign = public_campaign(self.root, digest, self.who, "camille", "Voir https://www.fanvue.com/person?ref=bio")
        self.assertEqual(campaign["caption"], "Voir https://beacons.ai/camille")
        with self.assertRaises(ValueError):
            self.stock.reserve(digest, PUBLIC, self.who)
        self.stock.finish(digest, campaign["ticket"], {"network": "remote-123"})
        with self.assertRaises(ValueError):
            Stock(self.root).reserve(digest, PUBLIC, self.who)
        self.assertEqual(self.stock.inventory(self.who)[PUBLIC], 0)

    def test_cross_branch_duplicates(self):
        self.add()
        for text in [self.prompt, "Une femme marche sous LA PLUIE à Paris!", "A woman walking in the rain in Paris"]:
            with self.assertRaisesRegex(ValueError, "registre"):
                self.stock.check({"branch": PRIVATE, "prompt": text})
        with self.assertRaisesRegex(ValueError, "Doublon"):
            self.add(PRIVATE, "exclusive", "Un chat dans un château", number=2)
        self.assertEqual(len(self.stock.records()), 1)
        for group in [PUBLIC, PRIVATE]:
            self.stock.check({"prompt": self.stock.idea(group, "photo")})

    def test_tampering_and_path_escape(self):
        path = self.add()
        companion(path).write_text("{}")
        self.assertEqual(self.stock.inventory(self.who)[PUBLIC], 0)
        with self.assertRaises(ValueError):
            self.stock.reserve(sha(path), PUBLIC, self.who)
        with self.assertRaises(ValueError):
            self.stock.check({"branch": "../public_sfw", "prompt": "Bonjour"})
        with self.assertRaises(ValueError):
            public_copy("https://fanvue.com/hello", "../bad")

    def test_heartbeat_does_not_count_as_progress(self):
        watch = Monitor(self.root)
        watch.begin(None, dict(start=time.time(), balance=30))
        self.addCleanup(watch.close)
        watch.receive({"progress": dict(stage="training", step=10, pulse=1, gpu=55, prompt="hidden")})
        first = watch.snapshot()["advanced"]
        watch.receive({"progress": dict(stage="training", step=10, pulse=20, gpu=95, prompt="hidden")})
        self.assertEqual(watch.snapshot()["advanced"], first)
        self.assertNotIn("hidden", watch.log.read_text())
        watch.close()
        self.assertFalse(watch.snapshot()["active"])

    def test_stalled_local_monitor(self):
        calls = []
        def api(key, path, *args):
            calls.append(path)
            return dict(id="test", status="IN_PROGRESS", output=dict(stage="training", step=0))
        with patch("production_client.time.sleep"), patch("production_client.time.monotonic", side_effect=range(0,2000,110)):
            with self.assertRaises(TrainingStalled):
                wait_for(api, "", "local", {"action":"create_character"}, lambda e: None)
        self.assertEqual(calls.count("local/run"), 1)
        self.assertEqual(calls[-1], "local/cancel/test")

    def test_transient_read_retry_no_second_generation(self):
        paths = []
        def api(key, path, *args):
            paths.append(path)
            if len(paths) == 2:
                raise TimeoutError()
            return dict(id="test", status="IN_PROGRESS" if len(paths) == 1 else "COMPLETED", output={"ok":True})
        with patch("production_client.time.sleep"):
            self.assertTrue(wait_for(api, "", "local", {"action":"photo"}, lambda e: None)["ok"])
        self.assertEqual(paths, ["local/run", "local/status/test", "local/status/test"])
