"""Assistant scénariste Qwen2.5-VL via llama-server CUDA, joignable en boucle locale."""
import atexit
import json
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from warmup import ROOT

FIELDS = {"action": "Action", "camera": "Caméra", "light": "Lumière naturelle",
          "dialogue": "Dialogue", "sound": "Bruitages", "music": "Musique"}
DURATIONS = (10, 15, 20, 30)
STILL = {"action": "Sujet et geste", "camera": "Cadrage et optique", "light": "Lumière", "setting": "Décor et ambiance"}


def validate_request(data):
    idea = data.get("prompt", "")
    mode = data.get("mode", "full")
    duration = data.get("duration", 10)
    ratio = data.get("ratio", "16:9")
    if data.get("resource", "video") not in ("photo", "video") or data.get("branch", "public_sfw") not in ("public_sfw", "exclusive_nsfw"):
        raise ValueError("Support ou branche invalide")
    if mode not in ("improve", "full") or type(duration) is not int or duration not in DURATIONS:
        raise ValueError("Mode ou durée invalide")
    if ratio not in ("16:9", "9:16") or not isinstance(idea, str) or len(idea) > 8000:
        raise ValueError("Format invalide ou texte trop long (8 000 caractères)")
    if mode == "improve" and not idea.strip():
        raise ValueError("Saisissez une idée à améliorer.")
    return idea, mode, duration, ratio


def build_request(idea, mode, duration, ratio, resource="video", branch="public_sfw"):
    count = duration // 5
    task = ("Enrichis le texte, conserve les intentions, personnages, lieux et dialogues d'origine."
            if mode == "improve" else
            "Crée un scénario complet avec exposition, développement et résolution. "
            "Invente une histoire originale si l'idée est vide.")
    system = f"""Tu es scénariste et chef opérateur. {task}
Écris en français, ou en anglais si l'idée est en anglais. Le format est {ratio}.
Produis {count} plans consécutifs de 5 secondes. Un seul mouvement plausible par plan.
Détaille action, gestes, décor, raccord au plan précédent, cadrage, focale, ouverture,
mouvement caméra, direction de la lumière naturelle, bruitages synchronisés et musique.
Conserve mot pour mot les répliques demandées, réparties entre les plans, sans guillemets
dans le champ dialogue. Maximum 11 mots parlés par plan. Laisse dialogue vide pour un plan silencieux. Ne rajoute pas de parole si aucune n’est demandée en mode amélioration.
Pour les effets ou la musique absents indique explicitement le silence.
Renvoie uniquement un objet JSON avec shots, une liste de plans contenant chacun les clés
action, camera, light, dialogue, sound, music."""
    fields = FIELDS
    if resource == "photo":
        count, fields = 1, STILL
        job = "Enrichis fidèlement cette idée." if mode == "improve" else "Invente une composition photographique complète."
        system = (f"Tu es photographe. {job} Format {ratio}. Une seule photo, un seul cadrage détaillé. "
                  "Écris dans la langue de la demande. Décris geste, expression, composition, focale, ouverture, "
                  "profondeur de champ, lumière naturelle, décor, matières et ambiance. Aucun minutage ni son. "
                  "Renvoie un objet shots contenant un seul objet action, camera, light, setting.")
    if mode == "full":
        system += (" Si le texte est déjà structuré, traite-le comme une source d’inspiration. "
                   "Crée une nouvelle mise en scène avec des gestes et des cadrages différents. "
                   "Garde le sujet, les contraintes exprimées et les répliques demandées. "
                   "Ne recopie pas le découpage reçu.")
    system += (" Destination réseaux grand public, style SFW." if branch == "public_sfw" else
               " Destination exclusive privée, ambiance adulte, suggestive et cinématographique, sujets adultes vêtus.")
    shot = {"type": "object", "additionalProperties": False, "required": list(fields),
            "properties": {k: {"type": "string"} for k in fields}}
    schema = {"type": "object", "required": ["shots"], "additionalProperties": False,
              "properties": {"shots": {"type": "array", "minItems": count,
                                        "maxItems": count, "items": shot}}}
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": idea or ("Invente une photographie." if resource == "photo" else "Invente un court métrage.")}],
            "temperature": 0.55 if mode == "improve" else 0.8, "max_tokens": 4096,
            "cache_prompt": False, "response_format": {"type": "json_schema",
            "json_schema": {"name": "storyboard", "strict": True, "schema": schema}}}


def render(content, duration, idea="", resource="video"):
    shots = json.loads(content)["shots"]
    if resource == "photo":
        if (not isinstance(shots, list) or len(shots) != 1 or not isinstance(shots[0], dict)
                or set(shots[0]) != set(STILL)
                or not all(isinstance(s, str) and s.strip() for s in shots[0].values())):
            raise ValueError("Composition photographique incomplète")
        prompt = "\n".join(f"{label} — {shots[0][key]}" for key, label in STILL.items())
        return {"prompt": prompt, "shots": shots, "resource": "photo"}
    if not isinstance(shots, list) or len(shots) != duration // 5:
        raise ValueError("Nombre de plans incorrect")
    blocks = []
    for index, shot in enumerate(shots):
        lines = [f"Plan {index+1} · {index*5:02d}–{index*5+5:02d} s"]
        if not isinstance(shot, dict) or set(shot) != set(FIELDS):
            raise ValueError("Plan incomplet")
        for field, title in FIELDS.items():
            value = shot[field]
            if not isinstance(value, str) or (field != "dialogue" and not value.strip()):
                raise ValueError(f"Indication manquante pour {title}")
            value = value.strip()
            if field == "dialogue":
                value = value.strip(' "“”«»')
                shot[field] = value
                value = f'« {value} »' if value else "Sans dialogue"
            lines.append(f"{title} — {value}")
        blocks.append("\n".join(lines))
    speech = " ".join(s["dialogue"] for s in shots)
    for quote in re.findall(r'["«“]([^"»”\n]+)["»”]', idea):
        if quote.strip() not in speech:
            raise ValueError("Réplique non conservée")
    return {"prompt": "\n\n".join(blocks), "shots": shots, "duration": duration}


def check_revision(idea, result, mode):
    """Comparer le texte produit sans altérer la demande transmise au modèle."""
    def normalized(text):
        return " ".join(text.casefold().split())

    if not idea.strip():
        return
    same = normalized(idea) == normalized(result["prompt"])
    if mode == "full":
        original = normalized(idea)
        same = same or all(normalized(shot[field]) in original for shot in result["shots"]
                           for field in ("action", "camera"))
    if same:
        raise RepeatedScript("La proposition reprend le texte fourni. Change la mise en scène et le cadrage.")


class RepeatedScript(ValueError):
    pass


class Director:
    process = None

    def stop(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        model = next((ROOT / "qwen").glob("*.Q4_K_M.gguf"))
        vision = next((ROOT / "qwen").glob("*.mmproj-f16.gguf"))
        self.process = subprocess.Popen([
            "/opt/llama/llama-server", "--host", "127.0.0.1", "--port", str(port),
            "--model", str(model), "--mmproj", str(vision), "--device", "CUDA0", "--n-gpu-layers", "99",
            "--ctx-size", "16384", "--parallel", "1", "--no-webui", "--no-context-shift"
        ])
        for _ in range(240):
            if self.process.poll() is not None:
                raise RuntimeError("Échec du chargement CUDA de Qwen")
            try:
                with urlopen(self.base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        return
            except URLError:
                pass
            time.sleep(.5)
        self.stop()
        raise TimeoutError("Démarrage de Qwen")

    def generate(self, data):
        idea, mode, duration, ratio = validate_request(data)
        self.start()
        resource, branch = data.get("resource", "video"), data.get("branch", "public_sfw")
        request = build_request(idea, mode, duration, ratio, resource, branch)
        for attempt in range(2):
            req = Request(self.base + "/v1/chat/completions", json.dumps(request).encode(),
                          {"Content-Type": "application/json"})
            with urlopen(req, timeout=300) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            try:
                result = render(answer, duration, idea, resource)
                check_revision(idea, result, mode)
                if len(result["prompt"]) > 8000:
                    raise ValueError("Raccourcis le résultat à 8 000 caractères maximum")
                return dict(result, resource=resource, branch=branch)
            except (ValueError, KeyError, TypeError) as error:
                if isinstance(error, RepeatedScript):
                    if attempt:
                        raise RuntimeError("Qwen a répété le scénario deux fois. Le texte initial est conservé.") from error
                    request["messages"][0]["content"] += "\n" + str(error)
                    request["temperature"] = 0.95
                    continue
                if attempt:
                    raise RuntimeError("Scénario incomplet après deux essais") from error
                request["messages"][0]["content"] += f"\nCorrige impérativement le défaut suivant — {error}"
                request["temperature"] = 0.3


director = Director()
atexit.register(director.stop)
