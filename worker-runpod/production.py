"""Orchestration des prises de vue, du contrôle visuel et de la postproduction."""
import json
import re
import secrets
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Lock

import audio_engine
import editing
import vision
from comfy_client import graph, server
from director import director, validate_request, render, FIELDS
from train_lora import normalize, train, validate_lora
from warmup import prepare


def prompt_options(data):
    idea, _, duration, ratio = validate_request({**data, "mode": "improve"})
    audio = data.get("audio", "full")
    if audio not in ("full", "real", "mute"):
        raise ValueError("Choisir full, real ou mute")
    return idea, duration, ratio, audio


def storyboard(data, idea, duration, ratio):
    if "shots" in data:
        return render(json.dumps({"shots": data["shots"]}), duration, idea)["shots"]
    # Une proposition modifiée dans le champ du scénariste reste prioritaire.
    blocks = re.split(r"(?m)^Plan \d+ · \d+–\d+ s\s*$", idea)
    if len(blocks) > 1 and not blocks[0].strip():
        shots = []
        for block in blocks[1:]:
            shot = {}
            for line in block.strip().splitlines():
                title, sep, value = line.partition(" — ")
                field = next((k for k, label in FIELDS.items() if label == title), None)
                if not field or not sep or field in shot:
                    break
                shot[field] = "" if field == "dialogue" and value == "Sans dialogue" else value
            else:
                shots.append(shot)
        if len(shots) == duration//5 == len(blocks)-1 and all(set(s) == set(FIELDS) for s in shots):
            return render(json.dumps({"shots": shots}), duration, idea)["shots"]
    return director.generate(dict(prompt=idea, duration=duration, ratio=ratio, mode="improve",
                                  resource="video", branch=data.get("branch", "public_sfw")))["shots"]


def profile_input(folder, data):
    reference, lora = folder / "reference.png", folder / "character.safetensors"
    trigger = data.get("trigger", "")
    if not reference.exists() and not lora.exists() and not trigger:
        return None, ""
    if not (reference.is_file() and lora.is_file() and isinstance(trigger, str)
            and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]{2,31}", trigger)):
        raise ValueError("Le profil requiert une photo de référence, un LoRA et son mot déclencheur")
    validate_lora(lora)
    portrait = folder / "identity.png"
    normalize(reference, portrait)
    (folder / "loras").mkdir(exist_ok=True)
    lora.rename(folder / "loras/character.safetensors")
    return portrait, trigger


def voice_reference(folder, data, report):
    source = folder / "voice.wav"
    if source.is_file():
        source.rename(folder / "original.wav")
        editing.normalize_reference(folder / "original.wav", source)
        transcript = data.get("voice_text", "")
        if not isinstance(transcript, str) or len(transcript) > 800:
            raise ValueError("Transcription de référence invalide")
        if not transcript.strip():
            report({"stage": "transcription"})
            audio_engine.batch(folder, "transcribe")
            transcript = (folder / "transcript.txt").read_text(encoding="utf-8")
        return transcript.strip()
    style = data.get("voice_style", "Voix chaleureuse et naturelle en français")
    if not isinstance(style, str) or not 1 <= len(style.strip()) <= 500:
        raise ValueError("Style de voix invalide")
    report({"stage": "voice_design"})
    spec = vision.voice_style(style)
    return audio_engine.style_reference(folder, spec["speaker"], spec["rate"]/100, spec["language"])


def create_character(folder, data, report):
    source = folder / "reference.png"
    name = data.get("name")
    if not source.is_file() or not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise ValueError("Nom et photo obligatoires")
    if (folder / "character.safetensors").exists():
        raise ValueError("Un nouveau personnage ne doit pas contenir un LoRA préexistant")
    normalize(source, folder / "normalized.png")
    (folder / "normalized.png").replace(source)
    groups = {"flux", "identity", "director"}
    if not (folder / "voice.wav").is_file() or not str(data.get("voice_text", "")).strip():
        groups.add("voice")
    prepare(groups, report)
    transcript = voice_reference(folder, data, report)
    director.stop()
    weights = folder / "character.safetensors"
    result = train(source, weights, report=report)
    info = {"name": name.strip(), "trigger": result["trigger"], "voice_text": transcript,
            "model": "FLUX.1-schnell", "format": 1}
    if "training" in result:
        info["training"] = result["training"]
    profile = folder / "profile.json"
    profile.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return [profile, source, folder / "voice.wav", weights], info


def grade(review):
    identity, anatomy, adherence, stability = [review[k] for k in
                                             ("identity", "anatomy", "adherence", "stability")]
    score = round(.35*identity + .30*anatomy + .25*adherence + .10*stability, 2)
    approved = min(identity, anatomy, adherence, stability) >= 75 and score >= 83
    return score, approved


def take(client, folder, index, brief, plan, reference, trigger, vertical, video, report):
    best = None
    attempts = []
    correction = ""
    base_seed = secrets.randbits(30)
    for attempt in range(1, 4):
        seed = base_seed + attempt
        client.report = lambda event: report(dict(event, shot=index+1, attempt=attempt))
        report({"stage": "keyframe", "shot": index+1, "attempt": attempt, "seed": seed})
        text = f"{trigger} person. " if trigger else ""
        text += plan["still"] + correction
        nodes = graph("flux_lora", text, vertical, seed)
        if not trigger:
            del nodes["10"]
            nodes["5"]["inputs"]["model"] = ["1", 0]
        if not video:
            nodes["4"]["inputs"].update(width=1008 if vertical else 1792, height=1792 if vertical else 1008)
        frame = client.execute(nodes)
        if video:
            report({"stage": "animation", "shot": index+1, "attempt": attempt})
            key = f"start_{index}_{attempt}.png"
            shutil.copyfile(frame, folder / "input" / key)
            motion = graph("wan22_i2v", plan["motion"] + correction + "\n" + brief["original"], vertical, seed)
            motion["1"]["inputs"]["image"] = key
            candidate = client.execute(motion)
            samples = editing.four_frames(candidate, folder / "review")
        else:
            candidate = frame
            samples = [candidate]
        report({"stage": "inspection", "shot": index+1, "attempt": attempt})
        review = vision.evaluate(brief, reference, samples)
        score, approved = grade(review)
        record = {"shot": index+1, "attempt": attempt, "seed": seed, "score": score,
                  "accepted": approved, "review": review}
        attempts.append(record)
        report({"stage": "quality", **record})
        if best is None or approved or score > best["score"]:
            best = record
            chosen = folder / (f"chosen{index}.mp4" if video else "photo.png")
            shutil.copyfile(candidate, chosen)
        if approved:
            break
        correction = " Correct the following issue while retaining the shot: " + review["correction"]
    report({"stage": "selected", "shot": index+1, "attempt": best["attempt"],
            "score": best["score"], "accepted": best["accepted"]})
    return chosen, {"selected": best["attempt"], "accepted": best["accepted"], "attempts": attempts}


@contextmanager
def prepare_audio(shots, audio, report):
    """Recouvre les transferts audio par le rendu, sans perdre la progression de Wan."""
    if audio == "mute":
        yield report
        return
    groups = {"foley"}
    if audio == "full":
        groups.add("music")
    if any(s["dialogue"].strip() for s in shots):
        groups.update({"voice", "sync"})
    lock = Lock()
    latest = {"stage": "starting"}
    audio_status = {}
    waiting = False

    def background(event):
        with lock:
            if waiting:
                report(event)
                return
            audio_status.update(audioPercent=event.get("percent", 0),
                                audioBytes=event.get("bytes", 0), audioTotal=event["total"])
            report(dict(latest, **audio_status))

    def foreground(event):
        if download.done():
            download.result()
        with lock:
            latest.clear()
            latest.update(event)
            report(dict(latest, **audio_status))

    with ThreadPoolExecutor(max_workers=1) as pool:
        download = pool.submit(prepare, groups, background)
        yield foreground
        with lock:
            waiting = True
            if audio_status and not download.done():
                report(dict(stage="download", label="Modèles audio", bytes=audio_status["audioBytes"],
                            total=audio_status["audioTotal"], percent=audio_status["audioPercent"]))
        download.result()


def postproduce(folder, clips, shots, plans, audio, data, report):
    if audio == "mute":
        return clips, None
    lines = [s["dialogue"].strip() for s in shots]
    voices = [None] * len(shots)
    seed = secrets.randbits(30)
    if any(lines):
        default = ("Natural warm English voice" if next(p["language"] for p, line in zip(plans, lines) if line) == "en"
                   else "Voix française chaleureuse et naturelle")
        transcript = voice_reference(folder, {"voice_style": default, **data}, report)
        report({"stage": "speech", "count": sum(bool(line) for line in lines)})
        for lang in sorted({p["language"] for p, line in zip(plans, lines) if line}):
            selected = [line if plan["language"] == lang else "" for line, plan in zip(lines, plans)]
            audio_engine.batch(folder, "speech", lines=selected, ref_text=transcript,
                               language=lang, seed=seed)
        with server(folder) as client:
            for i, line in enumerate(lines):
                if not line:
                    continue
                report({"stage": "lipsync", "shot": i+1})
                client.report = lambda event: report(dict(event, shot=i+1))
                voices[i] = folder / f"dialogue{i}.wav"
                shutil.copyfile(clips[i], folder / "input" / f"shot{i}.mp4")
                shutil.copyfile(voices[i], folder / "input" / f"voice{i}.wav")
                workflow = graph("latentsync")
                workflow["1"]["inputs"].update(video=f"shot{i}.mp4", voice=f"voice{i}.wav")
                clips[i] = client.execute(workflow)
    final = []
    for i, clip in enumerate(clips):
        path = folder / f"final{i}.mp4"
        clip.replace(path)
        final.append(path)
    report({"stage": "foley", "count": len(clips)})
    audio_engine.batch(folder, "foley", cues=[p["foley"] for p in plans], seed=seed)
    effects = [folder / f"fx{i}.wav" for i in range(len(clips))]
    music = None
    if audio == "full":
        report({"stage": "music"})
        cue = ". ".join(dict.fromkeys(p["score"] for p in plans))
        audio_engine.batch(folder, "music", cue=cue, duration=len(shots)*5, seed=seed)
        music = folder / "music.wav"
    report({"stage": "mix"})
    return final, editing.mix(folder, voices, effects, music)


def editorial(qa):
    chosen = [shot["attempts"][shot["selected"]-1]["review"] for shot in qa]
    ratings = {r.get("rating", "review") for r in chosen}
    rating = "review" if ratings - {"public", "exclusive"} else ("exclusive" if "exclusive" in ratings else "public")
    return dict(rating=rating, title=chosen[0].get("title", "")[:180],
                description=" ".join(r.get("description", "")[:500] for r in chosen),
                mood=", ".join(dict.fromkeys(r.get("mood", "")[:120] for r in chosen)))


def produce(folder, data, report):
    idea, duration, ratio, audio = prompt_options(data)
    video = data["action"] == "video"
    vertical = ratio == "9:16"
    reference, trigger = profile_input(folder, data)
    groups = {"director", "flux"}
    if video:
        groups.add("wan")
    prepare(groups, report)
    report({"stage": "storyboard" if video else "direction"})
    shots = storyboard(data, idea, duration, ratio) if video else [{"action": idea}]
    plans, clips, qa = [], [], []
    with prepare_audio(shots, audio if video else "mute", report) as progress, server(folder) as client:
        for i, shot in enumerate(shots):
            progress({"stage": "direction", "shot": i+1, "count": len(shots)})
            brief = {"shot": shot, "ratio": ratio, "branch": data.get("branch", "public_sfw")}
            if video:
                brief["continuity"] = [s["action"] for s in shots]
                brief["original"] = idea
            plan = vision.optimize(brief, ratio, reference)
            path, review = take(client, folder, i, brief, plan, reference, trigger, vertical, video, progress)
            plans.append(plan)
            clips.append(path)
            qa.append(review)
    metadata = {"ratio": ratio, "quality": qa, "shots": shots, "directions": plans, "editorial": editorial(qa)}
    if not video:
        return clips, metadata
    clips, master = postproduce(folder, clips, shots, plans, audio, data, report)
    report({"stage": "encoding", "duration": duration})
    film = editing.assemble(folder, clips, vertical, master)
    metadata.update(duration=duration, audio=audio)
    if master:
        metadata["lufs"] = float(editing.measure_lufs(film)["input_i"])
    return [film], metadata
