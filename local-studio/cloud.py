"""Gestion d’un endpoint de file Runpod dédié à un dépôt GitHub."""
from datetime import datetime, timezone
import hashlib
import json
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener, urlopen
from xml.etree import ElementTree

REST = "https://api.runpod.io/v2"
BASE = "ghcr.io/ggml-org/llama.cpp@sha256:d3ec29dc40f5b94348fe421ca02b5940ee85ad63e268d6823c587cd56d52ee65"
WORKERS = {"min": 0, "max": 1, "idleTimeout": 300, "initTimeout": 3600}
STEPS = {"PENDING": 5, "BUILDING": 30, "UPLOADING": 65, "TESTING": 85, "COMPLETED": 100}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


private_http = build_opener(NoRedirect)


def slug_of(repo):
    match = re.fullmatch(r"https://github\.com/([a-z0-9-]+/[a-z0-9_.-]+)/?", repo.strip().lower())
    if not match or match[1].removesuffix(".git").split("/")[1] in ("", ".", ".."):
        raise ValueError("Adresse GitHub invalide")
    return match[1].removesuffix(".git")


def endpoint_name(repo):
    return "josianne-" + hashlib.sha256(slug_of(repo).encode()).hexdigest()[:12]


def identifier(value):
    if not re.fullmatch("[a-zA-Z0-9_-]+", value):
        raise ValueError("Identifiant Runpod incorrect")
    return value


def queue_error_code(exc):
    """Lire le motif du refus sans transmettre la réponse brute au navigateur."""
    try:
        body = exc.read(8192).decode("utf-8", errors="replace")
    except OSError:
        return None
    try:
        problem = json.loads(body)
    except ValueError:
        problem = body
    # La passerelle peut envelopper le problème dans message ou error.
    for _ in range(3):
        if not isinstance(problem, dict):
            break
        code = problem.get("code")
        if isinstance(code, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{2,63}", code):
            return code
        problem = problem.get("detail") or problem.get("message") or problem.get("error")
    if isinstance(problem, str) and re.search(r"\b(?:ENDPOINT_PAUSED|endpoint (?:is )?paused)\b", problem, re.I):
        return "ENDPOINT_PAUSED"
    return None


def runpod_error(exc, method, key):
    """Conserver le contexte de la requête sans renvoyer en-têtes, paramètres ou contenu des jobs."""
    route = urlsplit(exc.geturl()).path
    title = f"Runpod HTTP {exc.code} · {method} {route}"
    if exc.code == 401:
        return title + " · Clé API refusée ou expirée."
    if exc.code == 429:
        return title + " · Limite de requêtes atteinte. Réessayez dans quelques instants."
    if not exc.geturl().startswith(REST + "/"):
        if exc.code == 409:
            exc.runpod_code = queue_error_code(exc)
            if exc.runpod_code == "ENDPOINT_PAUSED":
                return title + " · La file Runpod signale que l’endpoint est encore en pause."
            if exc.runpod_code:
                return title + " · " + exc.runpod_code
        return title
    try:
        problem = json.loads(exc.read(8192))
    except (OSError, ValueError):
        return title
    if not isinstance(problem, dict):
        return title
    detail = problem.get("detail")
    if exc.code == 403:
        scope = re.search(r"does not grant ([a-z_]+:[a-z_]+)\b", str(detail))
        return title + (" · Droit requis " + scope[1] if scope else " · Accès refusé.")
    if exc.code not in (400, 409, 422):
        return title
    errors = problem.get("errors")
    parts = [detail] + (errors[:3] if isinstance(errors, list) else [])
    message = " · ".join(s for s in parts if isinstance(s, str) and s)
    message = message.replace(key, "[masqué]")
    message = re.sub(r"(?i)(?:bearer\s+|rpa_)[^\s,;]+", "[masqué]", message)
    message = " ".join(message.split())[:350]
    return title + (" · " + message if message else "")


def api(key, url, data=None, method=None, idem=None):
    headers = {"User-Agent": "Josianne-Studio/3", "Content-Type": "application/json"}
    if key:
        if not url.startswith((REST + "/", "https://api.runpod.ai/v2/")):
            raise ValueError("Destination Runpod invalide")
        headers["Authorization"] = "Bearer " + key
    if idem:
        headers["Idempotency-Key"] = idem
    req = Request(url, data=json.dumps(data).encode() if data is not None else None,
                  headers=headers, method=method)
    fetch = private_http.open if key else urlopen
    try:
        with fetch(req, timeout=100 if "/runsync" in url else 25) as res:
            return json.load(res)
    except HTTPError as exc:
        if key:
            exc.studio_message = runpod_error(exc, req.get_method(), key)
            exc.close()
        raise


def github_source(slug):
    sha = api("", f"https://api.github.com/repos/{slug}/commits/HEAD")["sha"]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("Révision GitHub illisible")
    with urlopen(f"https://raw.githubusercontent.com/{slug}/{sha}/worker-runpod/build/boot.sh", timeout=15) as f:
        if b"JOSIANNE_BOOT" not in f.read(4096):
            raise ValueError("Ce dépôt ne contient pas le lanceur du worker Josianne")
    url = f"https://codeload.github.com/{slug}/tar.gz/{sha}"
    script = (
        "set -eo pipefail\n"
        "echo JOSIANNE_BOOT=5\n"
        "if ! command -v curl; then apt-get update && apt-get install -y curl ca-certificates; fi\n"
        "mkdir -p /opt/studio\n"
        f"curl -fsSL --retry 4 {url} | tar -xz --strip-components=2 -C /opt/studio --wildcards '*/worker-runpod/*'\n"
        "cd /opt/studio\n"
        "sed -i 's/\\r$//' build/boot.sh\n"
        "exec /bin/bash build/boot.sh"
    )
    return {"image": BASE, "entrypoint": ["/bin/bash", "-ec"], "cmd": [script],
            "env": {"JOSIANNE_COMMIT": sha, "JOSIANNE_REPO": slug}}


def gpu_config(gpus):
    allowed = [g for g in gpus if g.get("pool") and g["memory"] == 80 and
               re.search(r"\b[AH]100\b", g["id"] + " " + g["name"], re.I)]
    if not allowed:
        raise ValueError("Aucun H100 ou A100 de 80 Go dans le catalogue Serverless")
    pools = sorted({g["pool"] for g in allowed})
    blocked = [g["id"] for g in gpus if g.get("pool") in pools and g not in allowed]
    config = {"pools": pools, "count": 1, "minCudaVersion": "12.8"}
    if blocked:
        config["excludedTypes"] = blocked
    return config, {g["id"]: g.get("price", {}).get("serverless") for g in allowed}


def utc(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def exchange():
    try:
        with urlopen("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml", timeout=5) as res:
            rates = ElementTree.fromstring(res.read(100000))
        value = float(next(x.get("rate") for x in rates.iter() if x.get("currency") == "USD"))
        return 1 / value if value > 0 else None
    except (OSError, ValueError, TypeError, StopIteration, ElementTree.ParseError):
        return None


class Cloud:
    def __init__(self, repo, key):
        self.slug = slug_of(repo)
        self.name = endpoint_name(repo)
        self.key = key
        self.id = None
        self.rates = {}
        self.boot = 0
        self.reader = None
        self.watched = None

    @property
    def path(self):
        return "/serverless/" + identifier(self.id)

    @property
    def jobs(self):
        return "https://api.runpod.ai/v2/" + identifier(self.id)

    def rest(self, path, *args, **kwargs):
        return api(self.key, REST + path, *args, **kwargs)

    def pages(self, path, field, **params):
        while True:
            result = self.rest(path + ("?" + urlencode(params) if params else ""))
            yield from result[field]
            cursor = result.get("pagination", {}).get("nextCursor")
            if not cursor:
                return
            params["cursor"] = cursor

    def discover(self):
        matches = [ep for ep in self.pages("/serverless", "endpoints") if ep["name"] == self.name]
        if len(matches) > 1 or (matches and matches[0]["type"] != "QUEUE"):
            raise ValueError("Conflit de nom Runpod. Aucun endpoint modifié.")
        if matches:
            return matches[0]

    def source(self, report, templates=True):
        if templates:
            report("templates")
            matches = [t for t in self.pages("/templates", "templates")
                       if t["name"] == self.name and t["serverless"]]
            if len(matches) > 1:
                raise ValueError("Plusieurs modèles Runpod portent le nom du studio")
            if matches:
                report("template", label=self.name)
                return {"templateId": identifier(matches[0]["id"])}
        try:
            report("hub_search")
            for item in self.pages("/catalog/repos", "repos", owner=self.slug.split("/")[0]):
                repo = item["repository"]
                release = item.get("latestRelease") or {}
                if (f"{repo['owner']}/{repo['name']}".lower() == self.slug
                        and release.get("deployable") and release.get("image")):
                    report("hub", label=release["tag"])
                    return {"image": release["image"]}
        except HTTPError as exc:
            if exc.code not in (403, 404):
                raise
        report("github")
        try:
            src = github_source(self.slug)
        except HTTPError as exc:
            raise ValueError(f"GitHub HTTP {exc.code} · Vérifiez le dépôt public et worker-runpod/build/boot.sh") from exc
        report("bootstrap", label=src["env"]["JOSIANNE_COMMIT"][:10])
        return src

    def build(self, report, cancel):
        deadline = time.monotonic() + 2100
        while True:
            rows = self.rest(self.path + "/builds")["builds"]
            if not rows:
                return
            status = rows[0]["status"]
            if status not in STEPS:
                raise ValueError("Build GitHub Runpod interrompu · " + status)
            report("build", label=status, percent=STEPS[status])
            if status == "COMPLETED":
                return
            if time.monotonic() > deadline or cancel.wait(4):
                raise ValueError("Suivi du build interrompu")

    def select_gpu(self, report):
        report("catalog")
        try:
            # Runpod exige l'expansion AVAILABILITY avec tout filtre product.
            catalog = self.rest("/catalog/gpus?include=AVAILABILITY&product=SERVERLESS")
        except HTTPError as exc:
            if exc.code != 403:
                raise
            # Groupes publiés par Runpod. Le H100 NVL a 94 Go, hors du périmètre du studio.
            # https://docs.runpod.io/sdk/configuration/gpu-types
            report("known_pools")
            return {"pools": ["ADA_80_PRO", "AMPERE_80"], "excludedTypes": ["NVIDIA H100 NVL"],
                    "count": 1, "minCudaVersion": "12.8"}, {}
        return gpu_config(catalog["gpus"])

    def deploy(self, existing, report, cancel):
        gpu, self.rates = self.select_gpu(report)
        options = dict(gpu=gpu, disk=100, flashboot="FLASHBOOT", workers=WORKERS,
                       timeout=21600000, scaling={"type": "QUEUE_DELAY", "queueDelay": 4})
        if existing:
            self.id = identifier(existing["id"])
            options["gpu"]["allowedCudaVersions"] = []
            if existing.get("image") == BASE:
                options.update(self.source(report, templates=False))
                if options["image"] != BASE:
                    options.update(args="", env={})
            else:
                self.build(report, cancel)
            report("reuse", label=self.id)
            if cancel.is_set():
                raise ValueError("Démarrage annulé")
            self.rest(self.path, options, method="PATCH")
        else:
            options.update(self.source(report), name=self.name, type="QUEUE")
            if cancel.is_set():
                raise ValueError("Démarrage annulé")
            report("create", label=self.name)
            idem = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
            result = self.rest("/serverless", options, idem=idem)
            self.id = identifier(result["id"])
        report("endpoint", label=self.id)

    def workers(self):
        return self.rest(self.path + "/workers")

    def watch(self, worker, cancel):
        if self.watched == worker and self.reader and self.reader.is_alive():
            return
        self.watched = worker

        def read():
            url = REST + self.path + "/workers/" + identifier(worker) + "/logs?source=container&tail=1000"
            try:
                req = Request(url, headers={"Authorization": "Bearer " + self.key, "Accept": "text/event-stream"})
                with private_http.open(req, timeout=12) as res:
                    for line in res:
                        if cancel.is_set() or not self.key or self.watched != worker:
                            break
                        match = re.search(rb"JOSIANNE_BOOT=(\d{1,3})", line)
                        if match:
                            self.boot = max(self.boot, min(100, int(match[1])))
                            if self.boot == 100:
                                break
            except (OSError, ValueError):
                return

        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()

    def balance(self):
        return float(self.rest("/billing/balance")["balanceAmount"])

    def billed(self, start, end):
        params = dict(serverlessId=self.id, bucketSize="hour", startTime=utc(start - start % 3600),
                      endTime=utc(end))
        rows = self.rest("/billing/serverless?" + urlencode(params))["records"]
        own = [r for r in rows if r["serverlessId"] == self.id]
        return [sum(float(r["totalAmount"]) for r in own), sum(r["timeBilledMs"] for r in own)]

    def shutdown(self, report, timeout=90):
        report("shutdown", label=self.id)
        self.rest(self.path, {"workers": {"min": 0, "max": 0}}, method="PATCH")
        deadline = time.monotonic() + timeout
        while True:
            result = self.workers()
            if result["summary"]["total"] == 0 and not result["workers"]:
                limits = self.rest(self.path)["workers"]
                if limits["min"] == limits["max"] == 0:
                    return
            if time.monotonic() >= deadline:
                raise ValueError("Arrêt distant non confirmé. Réessayez ou vérifiez la console Runpod.")
            report("drain", label=str(result["summary"]["total"]))
            time.sleep(3)
