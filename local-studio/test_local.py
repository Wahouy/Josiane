"""Contrats Runpod simulés, transferts et serveur HTTP réels. Aucun appel payant."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

import cloud
from cloud import api as real_api
from library import media, read
from production_client import wait_for
from session import Session
from studio import Studio, ThreadingHTTPServer, ORIGIN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker-runpod"))
from transfers import Sessions

REPO = "https://github.com/atelier/film"
KEY = "test-runpod-local-secret"
START = {"action": "start", "repo": REPO, "key": KEY}
STOP = {"action": "stop"}
GPU = "NVIDIA H100 80GB HBM3"
GPUS = [{"id": GPU, "name": "H100", "pool": "H80", "memory": 80, "price": {"serverless": 3.60}},
        {"id": "H200", "name": "H200", "pool": "H80", "memory": 141}]
PHOTO = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


class Service:
    def __init__(self, path):
        self.store = Sessions(path)
        self.endpoints = []
        self.calls = []
        self.amount = 0.0
        self.offline = False
        self.cancelled = False
        self.forbid_stop = False
        self.failure = False
        self.queue = threading.Event()
        self.block = False
        self.movie = b"movie"
        self.templates = []

    def job(self, payload):
        action = payload["action"]
        if action == "warmup":
            self.offline = False
            if self.failure:
                return {"error": "GPU indisponible"}
            return {"status": "ready", "gpu": GPU, "cache": {"files": 84}}
        if action == "purge":
            self.store.expire(all_sessions=True)
            return {"status": "released"}
        if action == "generate_prompt":
            return {"prompt": "Deux plans de cinq secondes", "shots": [{}, {}]}
        if action in ("create_character", "photo", "video"):
            token, path = self.store.consume(payload)
            if action == "create_character":
                profile = dict(name=payload["name"], trigger="jsnhero", voice_text="Salut")
                (path / "voice.wav").write_bytes(b"RIFF")
                (path / "profile.json").write_text(json.dumps(profile))
                (path / "character.safetensors").write_bytes(b"lora")
                return self.store.publish(token, list(path.iterdir()), profile)
            if payload.get("trigger"):
                assert (path / "character.safetensors").read_bytes() == b"lora"
            output = path / ("photo.png" if action == "photo" else "video.mp4")
            output.write_bytes(PHOTO if action == "photo" else self.movie)
            return self.store.publish(token, [output], {"quality": []})
        return self.store.route(payload)

    def __call__(self, key, url, data=None, method=None, idem=None):
        assert key == KEY
        route = url.replace(cloud.REST, "").split("?")[0]
        self.calls.append((route, data, method))
        if route == "/billing/balance":
            return {"balanceAmount": 20 - self.amount}
        if route == "/billing/serverless":
            return {"records": [{"serverlessId": "studio", "totalAmount": self.amount,
                                "timeBilledMs": int(100000*self.amount)}]}
        if route == "/serverless" and data is None:
            return {"endpoints": self.endpoints, "pagination": {}}
        if route == "/templates":
            return {"templates": self.templates}
        if route == "/catalog/gpus":
            assert parse_qs(urlsplit(url).query) == {"include": ["AVAILABILITY"], "product": ["SERVERLESS"]}
            return {"gpus": GPUS}
        if route == "/catalog/repos":
            return {"repos": [{"repository": {"owner": "atelier", "name": "film"},
                               "latestRelease": {"tag": "v1", "image": "studio:v1", "deployable": True}}]}
        if route == "/serverless":
            assert idem and not self.endpoints
            self.endpoints.append(dict(id="studio", **data))
            return self.endpoints[0]
        if route == "/serverless/studio/builds":
            return {"builds": [{"status": "COMPLETED"}]}
        if route == "/serverless/studio":
            if method == "PATCH":
                if data["workers"]["max"] == 0:
                    if self.forbid_stop:
                        raise OSError("réseau")
                    self.offline = True
                    self.amount += .25
                self.endpoints[0].update(data)
            return self.endpoints[0]
        if route == "/serverless/studio/workers":
            rows = [] if self.offline else [{"id":"w1", "status":"IDLE", "gpuTypeId":GPU}]
            return {"summary": {"total": len(rows)}, "workers": rows}
        if "/cancel/" in url:
            self.cancelled = True
            return {}
        if url.endswith(("/run", "/runsync")):
            if self.block and data["input"]["action"] == "generate_prompt":
                self.queue.set()
                return {"id": "pending", "status": "IN_PROGRESS"}
            output = self.job(data["input"])
            return dict(id="123", status="COMPLETED", executionTime=100, output=output, workerId="w1")
        raise AssertionError(url)


class Local(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root = base / "pc"
        self.cloud = base / "cloud"
        self.cloud.mkdir()
        self.service = Service(self.cloud)
        self.session = Session(self.root)
        for obj, new in (("cloud.api", self.service), ("cloud.exchange", lambda: .90)):
            mocker = patch(obj, new)
            mocker.start()
            self.addCleanup(mocker.stop)
        self.lines = []

    def run_job(self, data):
        return self.session.execute(data, self.lines.append)

    def test_create_once_resume_cost_and_credentials(self):
        self.run_job(START)
        ep, = self.service.endpoints
        self.assertEqual(ep["workers"], {"min":0, "max":1, "idleTimeout":300, "initTimeout":3600})
        self.assertEqual((ep["type"], ep["flashboot"], ep["disk"]), ("QUEUE", "FLASHBOOT", 100))
        self.assertEqual(ep["gpu"]["excludedTypes"], ["H200"])
        self.assertNotIn(KEY, json.dumps(self.session.snapshot()))
        self.run_job(STOP)
        self.run_job(START)
        self.assertEqual(len(self.service.endpoints), 1)
        for mode in ("full","improve"):
            result = self.run_job(dict(action="generate_prompt", mode=mode, prompt="Une fête"))
            self.assertEqual(len(result["shots"]), 2)
        self.assertEqual(len(Session(self.root).snapshot()["scripts"]), 2)
        summary = self.run_job(STOP)
        self.assertEqual(summary["jobMs"], 400)
        self.assertEqual(summary["billedSeconds"], 25)
        self.assertEqual((summary["usd"],summary["delta"],summary["eur"]), (.25,.25,.225))
        self.assertEqual(ep["workers"], {"min":0,"max":0})
        self.assertFalse(self.session.snapshot()["connected"])
        self.assertTrue(all(KEY not in p.read_text("utf8") for p in self.root.rglob("*.json")))

    def test_existing_template(self):
        self.service.templates = [dict(name=cloud.endpoint_name(REPO), id="local", serverless=True)]
        self.run_job(START)
        ep, = self.service.endpoints
        self.assertEqual(ep["templateId"], "local")
        self.assertNotIn("image", ep)

    def test_catalog_read_optional(self):
        def limited(key, url, *args, **kwargs):
            if "/catalog/" in url:
                raise HTTPError(url, 403, "this token does not grant catalog:read", {}, io.BytesIO())
            return self.service(key, url, *args, **kwargs)

        with patch("cloud.api", limited), patch("cloud.github_source", return_value={
            "image":cloud.BASE, "env":{"JOSIANNE_COMMIT":"a"*40}, "cmd":["bash build/boot.sh"]
        }):
            self.run_job(START)
            ep, = self.service.endpoints
            self.assertEqual(ep["gpu"]["pools"], ["ADA_80_PRO","AMPERE_80"])
            self.assertEqual(ep["gpu"]["excludedTypes"], ["NVIDIA H100 NVL"])
            self.assertEqual(ep["gpu"]["count"], 1)
            self.assertIn("known_pools", [e["progress"]["stage"] for e in self.lines])
            self.assertEqual(self.session.remote.rates, {})
            self.run_job(STOP)
            self.run_job(START)
            self.assertEqual(len(self.service.endpoints), 1)
            self.run_job(STOP)

    def test_error_reports_route_not_key(self):
        url = cloud.REST + "/catalog/gpus?product=SERVERLESS"
        detail = {"detail":"product requires include=AVAILABILITY", "errors":[KEY, "Bearer other-secret"]}
        exc = HTTPError(url,400,"Bad request",{},io.BytesIO(json.dumps(detail).encode()))
        with patch("cloud.private_http.open",side_effect=exc), self.assertRaises(HTTPError) as err:
            real_api(KEY,url)
        text = err.exception.studio_message
        self.assertIn("HTTP 400 · GET /v2/catalog/gpus", text)
        self.assertIn("include=AVAILABILITY", text)
        self.assertNotIn("other-secret", text)
        self.assertNotIn(KEY, text)

    def test_no_fallback_for_invalid_key_or_invalid_query(self):
        for status in (400,401,429):
            remote = cloud.Cloud(REPO,KEY)
            exc = HTTPError(cloud.REST + "/catalog/gpus",status,"Failed",{},io.BytesIO())
            with patch.object(remote,"rest",side_effect=exc), self.assertRaises(HTTPError):
                remote.select_gpu(self.session.report)

    def test_progress_from_runpod_output_is_not_the_final_result(self):
        events = []
        job = {"id":"task-1", "status":"IN_PROGRESS"}
        first = {"stage":"download", "bytes":44286984137, "percent":55}
        second = {"stage":"dataset", "index":9, "total":12}
        third = {"stage":"training","step":400,"steps":800,"percent":50}
        responses = iter([dict(job, output=json.dumps(first)),dict(job,output=second),
                          dict(job,progress=json.dumps(third)),dict(job,output={"files":{}}),
                          dict(job,status="COMPLETED",output={"status":"ready"})])
        with patch("production_client.time.sleep"):
            result = wait_for(lambda *args: next(responses), KEY, "https://api.runpod.ai/v2/studio",
                              {"action":"warmup"}, events.append)
        self.assertEqual(result, {"status":"ready"})
        self.assertEqual([x["progress"] for x in events], [first,second,third,None])

    def test_install_tracks_running_worker_not_standby(self):
        self.session.remote = remote = cloud.Cloud(REPO, KEY)
        ready = {"id":"active", "status":"RUNNING", "uptimeSeconds":34}
        spare = {"id":"spare", "status":"INITIALIZING", "uptimeSeconds":None}
        with patch.object(remote,"workers",return_value={"workers":[spare,ready]}), patch.object(remote,"watch") as watch:
            self.session.queued = -100
            remote.boot = 60
            self.session.progress({"status":"IN_QUEUE","progress":None})
            watch.assert_called_once_with("active",self.session.cancel)
            self.assertEqual(self.session.events[-1]["event"]["progress"],
                             {"stage":"install","percent":60,"label":"Installation des moteurs"})

    def test_pinned_public_source(self):
        sha = "b" * 40
        with patch("cloud.api", return_value={"sha":sha}), patch("cloud.urlopen", return_value=io.BytesIO(b"JOSIANNE_BOOT")):
            source = cloud.github_source("atelier/film")
        self.assertIn("codeload.github.com/atelier/film/tar.gz/" + sha, source["cmd"][0])
        self.assertIn("boot.sh", source["cmd"][0])
        for url in (REPO+";echo",REPO+"?arg=abc","https://github.com/foo/..", REPO+"/tree/main"):
            with self.assertRaises(ValueError):
                cloud.slug_of(url)

    def test_auto_install_without_template_or_hub_image(self):
        remote = cloud.Cloud(REPO, KEY)
        with patch.object(remote, "pages", return_value=iter([])), patch("cloud.github_source", return_value={
            "image":cloud.BASE, "env":{"JOSIANNE_COMMIT":"a"*40}, "cmd":["bash build/boot.sh"]
        }) as source:
            remote.deploy(None, self.session.report, threading.Event())
        source.assert_called_once_with("atelier/film")
        self.assertEqual(self.service.endpoints[0]["image"],cloud.BASE)
        self.assertIn("bootstrap", [e["event"]["progress"]["stage"] for e in self.session.events])

    def test_build_history_and_failure(self):
        remote = cloud.Cloud(REPO, KEY)
        remote.id = "studio"
        def result(status):
            return {"builds":[{"status":status}]}
        with patch.object(remote, "rest", side_effect=[result("BUILDING"), result("COMPLETED")]), \
                patch.object(threading.Event, "wait", return_value=False):
            remote.build(self.session.report, threading.Event())
        self.assertEqual([e["event"]["progress"]["percent"] for e in self.session.events], [30,100])
        with patch.object(remote, "rest", return_value=result("TEST_FAILED")):
            with self.assertRaisesRegex(ValueError, "TEST_FAILED"):
                remote.build(self.session.report, threading.Event())

    def test_recover_before_creation(self):
        from library import save
        save(self.session.marker, {"name":cloud.endpoint_name(REPO), "endpoint":None})
        self.session = Session(self.root)
        with self.assertRaises(ValueError):
            self.run_job(dict(START, action="stop", repo=REPO+"2"))
        self.assertTrue(self.session.marker.exists())
        self.run_job(dict(START, action="stop"))
        self.assertFalse(self.session.marker.exists())

    def test_no_duplicate_or_unrelated_mutation(self):
        ep = dict(name=cloud.endpoint_name(REPO), id="one", type="QUEUE")
        self.service.endpoints = [ep, dict(ep,id="two")]
        with self.assertRaisesRegex(ValueError, "Conflit"):
            self.run_job(START)
        self.assertFalse(any(data for _,data,_ in self.service.calls))

    def test_crud_prestage_gallery_and_purge(self):
        self.run_job(START)
        person = self.run_job(dict(action="create_character", name="Jean",voice_style="doux",
                              files={"reference.png":base64.b64encode(PHOTO).decode()}))
        who = person["id"]
        self.run_job(dict(action="rename",character_id=who,name="Alex"))
        self.run_job(dict(action="select",character_id=None))
        self.run_job(dict(action="select",character_id=who))
        self.run_job(STOP)
        self.assertFalse(list(self.cloud.iterdir()))
        self.session = Session(self.root)
        self.assertEqual(self.session.snapshot()["characters"], [dict(id=who,name="Alex")])
        self.run_job(START)
        self.assertIsNotNone(self.session.staged)
        photo = self.run_job(dict(action="photo", prompt="La campagne"))
        self.assertIsNone(self.session.staged)
        video = self.run_job(dict(action="video", prompt="La ville", duration=10, audio="real"))
        self.assertEqual((self.root/video["path"]).read_bytes(), self.service.movie)
        self.assertEqual((self.root/photo["path"]).read_bytes(), PHOTO)
        self.run_job(dict(action="delete", character_id=who))
        self.assertEqual(len(self.session.snapshot()["history"]), 2)
        self.assertFalse(self.session.snapshot()["characters"])
        summary = self.run_job(STOP)
        self.assertEqual((summary["photo"], summary["video"]), (1,1))
        self.assertFalse(list(self.cloud.iterdir()))

    def test_start_failure_rolls_back(self):
        self.service.failure = True
        with self.assertRaisesRegex(ValueError, "GPU indisponible"):
            self.run_job(START)
        self.assertTrue(self.service.offline)
        self.assertFalse(self.session.marker.exists())

    def test_resume_paused_queue_before_warmup(self):
        self.run_job(START)
        self.run_job(STOP)
        self.service.calls.clear()
        self.lines.clear()
        responses = [
            {"status":409, "code":"ENDPOINT_PAUSED"},
            {"code":409, "message":{"code":"ENDPOINT_PAUSED"}},
            {"error":"Endpoint is paused (max_workers=0)."},
        ]
        def resume(key, url, *args, **kwargs):
            if url.endswith("/run") and responses:
                body = io.BytesIO(json.dumps(responses.pop(0)).encode())
                with patch("cloud.private_http.open",side_effect=HTTPError(url,409,"Conflict",{},body)):
                    return real_api(key, url, *args, **kwargs)
            return self.service(key, url, *args, **kwargs)

        delays = []
        with patch("cloud.api",resume), patch.object(self.session.cancel,"wait",side_effect=delays.append), \
                patch("production_client.time.monotonic",side_effect=lambda:100+sum(delays)):
            self.assertEqual(self.run_job(START)["status"], "ready")
        self.assertEqual(delays, [2,4,6])
        self.assertEqual([e["progress"]["elapsed"] for e in self.lines if e["progress"]["stage"]=="resuming"],
                         [0,2,6])
        self.assertEqual(sum(route.endswith("/run") for route,_,_ in self.service.calls),1)
        self.assertEqual(sum(method=="PATCH" for _,_,method in self.service.calls),1)
        self.assertEqual(len(self.service.endpoints),1)
        self.run_job(STOP)

    def test_resume_timeout_rolls_back(self):
        def paused(key,url,*args,**kwargs):
            if url.endswith("/run"):
                exc = HTTPError(url,409,"Conflict",{},io.BytesIO())
                exc.runpod_code = "ENDPOINT_PAUSED"
                raise exc
            return self.service(key,url,*args,**kwargs)
        with patch("cloud.api",paused), patch("production_client.RESUME_TIMEOUT",0):
            with self.assertRaisesRegex(ValueError,"ENDPOINT_PAUSED"):
                self.run_job(START)
        self.assertTrue(self.service.offline)
        self.assertFalse(self.session.marker.exists())
        self.assertEqual(self.service.endpoints[0]["workers"]["max"],0)

    def test_stop_during_queue_resume(self):
        cancel = threading.Event()
        problem = HTTPError("https://api.runpod.ai/v2/studio/run",409,"Conflict",{},io.BytesIO())
        problem.runpod_code = "ENDPOINT_PAUSED"
        with patch("cloud.api",side_effect=problem) as api:
            with self.assertRaisesRegex(ValueError,"Arrêt demandé"):
                wait_for(api,KEY,"https://api.runpod.ai/v2/studio",{"action":"warmup"},lambda e:cancel.set(),cancel)
            self.assertEqual(api.call_count,1)

    def test_other_conflicts_and_uncertain_submissions_are_not_repeated(self):
        url = "https://api.runpod.ai/v2/studio"
        for action, code in (("warmup","CONFLICT"),("photo","ENDPOINT_PAUSED"),("warmup",None)):
            body = io.BytesIO(json.dumps({"code":code,"detail":"Conflit "+KEY}).encode())
            error = HTTPError(url+"/run",409,"Conflict",{},body) if code else TimeoutError()
            with patch("cloud.private_http.open",side_effect=error) as send:
                with self.assertRaises(OSError):
                    wait_for(real_api,KEY,url,{"action":action},self.lines.append)
                self.assertEqual(send.call_count,1)
                self.assertNotIn(KEY,getattr(error,"studio_message",""))

    def test_interruption_and_recovery(self):
        self.run_job(START)
        self.service.forbid_stop = True
        with self.assertRaisesRegex(ValueError, "non confirmé"):
            self.run_job(STOP)
        self.assertTrue(self.session.marker.exists())
        self.session = Session(self.root)
        self.assertTrue(self.session.snapshot()["recovery"])
        self.service.forbid_stop = False
        self.run_job(dict(START, action="stop"))
        self.assertFalse(self.session.marker.exists())
        self.assertEqual(read(self.root/"last.json")["status"],"stopped")

    def test_parallel_stop(self):
        self.run_job(START)
        self.service.block = True
        errors = []
        def write():
            try:
                self.run_job({"action":"generate_prompt", "mode":"full"})
            except ValueError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=write)
        thread.start()
        self.assertTrue(self.service.queue.wait(2))
        self.run_job(STOP)
        thread.join(3)
        self.assertTrue(self.service.cancelled)
        self.assertEqual(errors, ["Arrêt demandé"])
        self.assertTrue(self.service.offline)

    def test_training_guard_stops_before_new_work(self):
        self.run_job(START)
        with patch.object(self.service, "job", return_value={"error":"LoRA sans progression depuis 300 s"}):
            with self.assertRaisesRegex(ValueError, "sans progression"):
                self.session.call({"action":"create_character"})
        self.assertTrue(self.service.offline)
        self.assertFalse(self.session.marker.exists())
        self.assertFalse(self.session.monitor.snapshot()["active"])
        self.assertEqual(self.service.endpoints[0]["workers"]["max"], 0)

    def test_limits_and_pending_billing(self):
        with self.assertRaises(ValueError):
            cloud.gpu_config(GPUS[1:])
        self.run_job(START)
        with patch.object(self.session.remote,"balance",side_effect=OSError), patch.object(self.session.remote,"billed",side_effect=OSError):
            result = self.run_job(STOP)
        self.assertEqual(result["method"],"catalog")
        self.assertIsNone(result["billedSeconds"])
        self.assertIsNone(result["delta"])
        self.run_job(START)
        self.assertEqual(self.session.last["method"],"endpoint")
        self.assertEqual(self.session.last["usd"], .25)
        self.assertIn("checked", self.session.last)

    def test_stop_requires_zero(self):
        r = cloud.Cloud(REPO, KEY)
        r.id = "studio"
        with patch.object(r, "rest",return_value={"summary":{"total":1},"workers":[{"id":"live"}]}):
            with self.assertRaisesRegex(ValueError, "non confirmé"):
                r.shutdown(lambda *args,**kw:None, timeout=0)

    def test_ranges_and_traversal(self):
        with self.assertRaises(ValueError):
            media(self.root, "/media/outputs/../../studio.json")
        self.run_job(START)
        self.run_job({"action":"video","prompt":"Paris"})
        url = self.session.snapshot()["history"][0]["url"]
        with patch.object(Studio,"session", self.session), ThreadingHTTPServer(("127.0.0.1",0),Studio) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                headers = {"Host":ORIGIN.split("//")[1]}
                for span,expected in [("bytes=1-3",b"ovi"),("bytes=-2",b"ie"),("bytes=2-",b"vie")]:
                    with urlopen(Request(base + url,headers=dict(headers,Range=span))) as res:
                        self.assertEqual(res.status,206)
                        self.assertEqual(res.read(),expected)
                for path, code in ((url,416),("/media/outputs/../studio.json",404)):
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(base+path,headers=dict(headers,Range="bytes=99-")))
                    self.assertEqual(err.exception.code,code)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
