"""Tests CPU. Seuls les appels aux moteurs GPU sont simulés dans cette suite."""
import base64
import contextlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import editing
import handler
import production
from director import render
from transfers import CHUNK, Sessions, describe

SHOT = {"action": "La femme ouvre une porte.", "camera": "Plan moyen, 50 mm",
        "light": "Lumière du jour", "sound": "Porte", "music": "Piano", "dialogue": ""}
DIRECTION = {"still": "A woman at a door", "motion": "Slow push-in", "foley": "Creak",
             "score": "Instrumental", "language": "fr"}


def review(score):
    return dict(identity=score, anatomy=score, adherence=score, stability=score,
                correction="Keep the door handle fixed")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Sessions(self.root)
        self.events = []

    def send(self, **data):
        return handler.dispatch(data, self.events.append, self.store)

    def test_wan_progress_identifies_both_passes(self):
        from comfy_client import Comfy, graph
        engine = Comfy("http://localhost", self.root)
        engine.report = self.events.append
        (self.root / "result.mp4").touch()
        class Channel:
            def __init__(self):
                self.keys = iter(["11", "12"])

            def recv(self, timeout):
                key = next(self.keys, None)
                if key is None:
                    raise TimeoutError
                return json.dumps(dict(type="progress", data=dict(prompt_id="run", node=key, value=1, max=10)))

        result = {"status": {"status_str":"success"}, "outputs":{"1":{"videos":[
            {"subfolder":"", "filename":"result.mp4", "type":"output"}]}}}
        with patch.object(engine, "request", return_value={"run":result}):
            engine.wait("run", graph("wan22_i2v"), 60, Channel())
        self.assertEqual([(e["passIndex"], e["passCount"], e["sample"]) for e in self.events],
                         [(1, 2, 1), (2, 2, 1)])

    def test_exact_dialogue_and_edited_script(self):
        script = render(json.dumps({"shots": [dict(SHOT, dialogue="Ferme la porte."), SHOT]}), 10)
        text = script["prompt"].replace("50 mm", "35 mm")
        shots = production.storyboard({}, text, 10, "16:9")
        self.assertEqual(shots[0]["dialogue"], "Ferme la porte.")
        self.assertIn("35 mm", shots[1]["camera"])
        self.assertEqual(shots[1]["dialogue"], "")

    def test_bad_request_no_residue(self):
        for fields in ({"action": "video", "duration": 12}, {"action": "photo", "ratio": "4:3"},
                       {"action": "photo", "audio": "ambiguous"}, {"action": "photo", "trigger": "wrong"}):
            with self.assertRaises(ValueError):
                self.send(prompt="matin", **fields)
        self.assertFalse(list(self.root.iterdir()))

    def test_reject_paths(self):
        with self.assertRaises(ValueError):
            self.send(action="begin_upload", files={"../bad": {}})
        with self.assertRaises(ValueError):
            self.send(action="discard", transfer="../outside")

    def test_chunk_retry_expiry_and_purge(self):
        file = self.root / "sample"
        file.write_bytes(os.urandom(CHUNK + 25))
        spec = {"character.safetensors": describe(file)}
        token = self.send(action="begin_upload", files=spec)["transfer"]
        with file.open("rb") as stream:
            for index in (0, CHUNK):
                data = base64.b64encode(stream.read(CHUNK)).decode()
                for _ in range(2):
                    status = self.send(action="upload_chunk", transfer=token,
                                       file="character.safetensors", data=data, offset=index)
                    self.assertEqual(status["received"], stream.tell())
        _, folder = self.store.consume({"transfer": token})
        result = self.store.publish(token, [folder / "character.safetensors"], {})
        self.assertEqual(result["files"], spec)
        buf = bytearray()
        for pos in (0, CHUNK):
            block = self.send(action="download_chunk", transfer=token, file="character.safetensors", offset=pos)
            buf.extend(base64.b64decode(block["data"]))
        self.assertEqual(buf, file.read_bytes())
        with self.assertRaises(ValueError):
            self.send(action="complete", transfer=token, files={})
        self.assertTrue(folder.exists())
        self.send(action="complete", transfer=token, files=spec)
        self.assertFalse(folder.exists())
        _, old = self.store.create()
        os.utime(old, (10, 10))
        _, new = self.store.create()
        self.store.expire()
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.send(action="purge")
        self.assertFalse(new.exists())
        self.assertTrue(file.exists())

    def test_invalid_upload_deleted(self):
        token = self.store.begin({"voice.wav": {"size": 1, "sha256": "0"*64}})["transfer"]
        self.send(action="upload_chunk", transfer=token, file="voice.wav", data="YQ==", offset=0)
        with self.assertRaisesRegex(ValueError, "Empreinte"):
            self.store.consume({"transfer": token})
        self.assertFalse(list(self.root.iterdir()))

    def test_fault_cleanup(self):
        with patch("production.prepare", side_effect=RuntimeError("Arrêt GPU")):
            with self.assertRaisesRegex(RuntimeError, "Arrêt GPU"):
                self.send(action="video", prompt="Sunset")
        self.assertFalse(list(self.root.iterdir()))

    def test_photo_with_profile(self):
        from safetensors.numpy import save
        import numpy as np
        import io
        image = io.BytesIO()
        Image.new("RGB", (320, 320), "blue").save(image, format="PNG")
        matrix = save({"transformer.attn.lora_A.weight": np.ones((2, 8), dtype=np.float32),
                       "transformer.attn.lora_B.weight": np.ones((8, 2), dtype=np.float32)})
        files = {name: base64.b64encode(value).decode() for name, value in
                 (("reference.png", image.getvalue()), ("character.safetensors", matrix))}
        with patch("production.prepare"), patch("production.server", self.client), \
                patch("vision.optimize", return_value=DIRECTION), patch("vision.evaluate", return_value=review(92)) as qa:
            result = self.send(action="photo", trigger="jsn001", prompt="Au soleil", files=files)
        self.assertEqual(set(result["files"]), {"photo.png"})
        self.assertEqual(len(qa.call_args.args[2]), 1)
        self.assertIsNotNone(qa.call_args.args[1])
        self.assertIn("jsn001", self.graphs[0]["2"]["inputs"]["text"])
        self.assertIn("10", self.graphs[0])
        self.assertEqual(set(p.name for p in self.store.get(result["transfer"]).iterdir()), {"result", "export.json"})

    def test_create_character_from_one_photo_and_voice(self):
        from safetensors.numpy import save_file
        import numpy as np
        photo = self.root / "source.png"
        speech = self.root / "ref.wav"
        Image.new("RGB", (352, 352), "red").save(photo)
        editing.ff("-f", "lavfi", "-i", "anoisesrc=d=3:r=24000:c=pink", speech)
        payload = {name: base64.b64encode(path.read_bytes()).decode() for name, path in
                   (("reference.png", photo), ("voice.wav", speech))}

        def train_test(source, destination, report):
            self.assertTrue(source.is_file())
            save_file({"lora_A.weight": np.ones((8, 8), dtype=np.float32)}, destination)
            return {"trigger": "jsn001"}

        with patch("production.prepare"), patch("production.train", train_test):
            out = self.send(action="create_character", name="Sara", files=payload, voice_text="Bonjour.")
        self.assertEqual(set(out["files"]), {"character.safetensors", "reference.png", "profile.json", "voice.wav"})
        self.assertEqual(out["metadata"]["voice_text"], "Bonjour.")
        self.assertEqual(out["metadata"]["trigger"], "jsn001")
        self.send(action="complete", transfer=out["transfer"], files=out["files"])
        self.assertFalse(list(self.root.glob("session_*")))

    def test_qa_threshold_and_retry_bound(self):
        self.assertEqual(production.grade(review(83)), (83, True))
        self.assertFalse(production.grade(dict(review(99), anatomy=60))[1])
        with patch("production.prepare"), patch("production.server", self.client), \
                patch("vision.optimize", return_value=DIRECTION), \
                patch("vision.evaluate", side_effect=map(review, [70, 55, 62])):
            output = self.send(action="photo", prompt="Portrait face caméra")
        self.assertEqual(len(self.graphs), 3)
        self.assertEqual(output["metadata"]["quality"][0]["selected"], 1)
        self.assertNotIn("10", self.graphs[0])

    @contextlib.contextmanager
    def client(self, folder):
        if not hasattr(self, "graphs"):
            self.graphs = []
        (folder / "input").mkdir(exist_ok=True)
        self.session = folder
        yield self

    def execute(self, nodes):
        self.graphs.append(nodes)
        frame = self.session / "candidate.png"
        clip = self.session / "candidate.mp4"
        if nodes["1"]["class_type"] == "StudioSchnell":
            Image.new("RGB", (320, 180), "green").save(frame)
            return frame
        if nodes["1"]["class_type"] == "StudioLatentSync":
            return self.session / "input" / nodes["1"]["inputs"]["video"]
        if not clip.exists():
            editing.ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=16:d=5", "-an", clip)
        return clip

    def sound(self, folder, operation, **kwargs):
        self.audio_calls.append(operation)
        if operation == "speech":
            paths = [folder / f"dialogue{i}.wav" for i, t in enumerate(kwargs["lines"]) if t]
        elif operation == "foley":
            paths = [folder / f"fx{i}.wav" for i in range(len(kwargs["cues"]))]
            self.assertTrue(all((folder / f"final{i}.mp4").is_file() for i in range(len(paths))))
        elif operation == "music":
            paths = [folder / "music.wav"]
        else:
            raise AssertionError(operation)
        for path in paths:
            editing.ff("-f", "lavfi", "-i", "anoisesrc=d=5:r=48000:c=pink:seed=9", path)

    def video(self, audio, scores):
        self.audio_calls = []
        shots = [dict(SHOT, dialogue="Bonjour."), SHOT]
        with patch("production.prepare"), patch("production.server", self.client), \
                patch("vision.optimize", return_value=DIRECTION), \
                patch("vision.evaluate", side_effect=map(review, scores)) as qa, \
                patch("production.voice_reference", return_value="Bonjour encore."), \
                patch("audio_engine.batch", self.sound):
            result = self.send(action="video", prompt="Elle ouvre la porte.", shots=shots,
                               duration=10, audio=audio, ratio="9:16")
        for call in qa.call_args_list:
            self.assertEqual(len(set(call.args[2])), 4)
        file = self.store.get(result["transfer"]) / "result/video.mp4"
        self.assertEqual(result["files"]["video.mp4"], describe(file))
        streams = editing.probe(file)["streams"]
        video = streams[0]
        self.assertEqual(video["codec_name"], "h264")
        self.assertEqual((video["width"], video["height"]), (576, 1024))
        self.assertEqual(int(video["nb_frames"]), 250)
        if audio == "mute":
            self.assertEqual(len(streams), 1)
        else:
            self.assertEqual(streams[1]["codec_name"], "aac")
            self.assertLess(abs(result["metadata"]["lufs"]+14), 1)
        self.send(action="complete", transfer=result["transfer"], files=result["files"])
        self.assertFalse(list(self.root.iterdir()))
        return result["metadata"]["quality"]

    def test_integration_full_only_defective_shot_retried(self):
        qa = self.video("full", [93, 45, 70, 56])
        self.assertEqual([len(s["attempts"]) for s in qa], [1, 3])
        self.assertEqual(qa[1]["selected"], 2)
        self.assertFalse(qa[1]["accepted"])
        self.assertEqual(self.audio_calls, ["speech", "foley", "music"])
        self.assertEqual(len({t["seed"] for t in qa[1]["attempts"]}), 3)
        self.assertEqual(sum(g["1"]["class_type"] == "StudioLatentSync" for g in self.graphs), 1)
        self.assertIn("door handle", self.graphs[4]["2"]["inputs"]["text"])

    def test_integration_mute(self):
        qa = self.video("mute", [60, 90, 92])
        self.assertEqual([s["selected"] for s in qa], [2, 1])
        self.assertEqual(self.audio_calls, [])
        self.assertFalse(any(g["1"]["class_type"] == "StudioLatentSync" for g in self.graphs))

    def test_integration_real(self):
        self.video("real", [94, 90])
        self.assertEqual(self.audio_calls, ["speech", "foley"])

    def test_audio_overlaps_wan_without_overwriting_render_progress(self):
        from threading import Event
        rendering, transfer = Event(), Event()
        def fetch(groups, report):
            self.assertEqual(groups, {"foley", "music", "voice", "sync"})
            self.assertTrue(rendering.wait(5))
            report(dict(stage="download", percent=50, bytes=20, total=40))
            transfer.set()

        with patch("production.prepare", fetch):
            with production.prepare_audio([dict(SHOT, dialogue="Bonjour")], "full", self.events.append) as report:
                report(dict(stage="comfy", shot=2, passIndex=1))
                rendering.set()
                self.assertTrue(transfer.wait(5))
                self.assertEqual(self.events[-1], dict(stage="comfy", shot=2, passIndex=1,
                                                       audioPercent=50, audioBytes=20, audioTotal=40))
        with patch("production.prepare", side_effect=RuntimeError("Transfert audio interrompu")):
            with self.assertRaisesRegex(RuntimeError, "Transfert audio"):
                with production.prepare_audio([SHOT], "real", self.events.append):
                    pass

    def test_audio_timing(self):
        raw = self.root / "raw.wav"
        out = self.root / "out.wav"
        editing.ff("-f", "lavfi", "-i", "anoisesrc=d=5.8:r=24000:c=brown", raw)
        editing.fit_speech(raw, out)
        self.assertAlmostEqual(float(editing.probe(out)["format"]["duration"]), 5, places=3)
        editing.ff("-f", "lavfi", "-i", "anullsrc=d=7", raw)
        with self.assertRaises(ValueError):
            editing.fit_speech(raw, out)
        with self.assertRaises(ValueError):
            editing.normalize_reference(raw, out)


if __name__ == "__main__":
    unittest.main()
