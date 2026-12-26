"""Montage déterministe à 25 i/s et mixage EBU R128 en deux passes."""
import json
import math
import re
import subprocess
from pathlib import Path


def ff(*args, measure=False):
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-y", "-loglevel", "info" if measure else "error",
           "-filter_complex_threads", "2", *map(str, args)]
    run = subprocess.run(cmd, capture_output=True, timeout=600)
    log = run.stderr.decode(errors="replace")
    if run.returncode:
        raise RuntimeError(f"FFmpeg ({run.returncode}) — {log[-750:]}")
    return log


def probe(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                                   "-of", "json", str(path)], timeout=30, stderr=subprocess.PIPE)
    return json.loads(raw)


def four_frames(video, folder):
    """Prélève quatre instants distincts, y compris les deux extrémités du plan."""
    folder.mkdir(exist_ok=True)
    for i, t in enumerate((0.08, 1.68, 3.28, 4.88)):
        file = folder / f"frame{i}.png"
        file.unlink(missing_ok=True)
        ff("-ss", t, "-i", video, "-frames:v", 1, "-threads", 1, file)
        if not file.is_file():
            raise ValueError(f"Image absente à {t} s")
    return [folder / f"frame{i}.png" for i in range(4)]


def fit_speech(raw, target):
    duration = float(probe(raw)["format"]["duration"])
    if not 0.1 < duration <= 6.6:
        raise ValueError(f"Réplique de {duration:.1f} s incompatible avec un plan de 5 s")
    speed = max(1, duration / 4.72)
    ff("-i", raw, "-af", f"atempo={speed},aresample=48000,adelay=100:all=1,asetpts=N/SR/TB,"
       "apad=whole_len=240000,atrim=end_sample=240000",
       "-ac", 1, "-ar", 48000, "-c:a", "pcm_s16le", target)


def normalize_reference(source, target):
    # Seul le démultiplexeur WAV est autorisé pour les fichiers reçus du client.
    ff("-protocol_whitelist", "file", "-f", "wav", "-i", source, "-t", 10, "-vn",
       "-ar", 24000, "-ac", 1, "-c:a", "pcm_s16le", target)
    if float(probe(target)["format"]["duration"]) < 2:
        raise ValueError("L’extrait vocal doit durer au moins deux secondes")
    import wave
    import numpy as np
    with wave.open(str(target), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float)
    if samples.std() < 50:
        raise ValueError("L’extrait est silencieux ou trop faible")


def measure_lufs(file):
    log = ff("-i", file, "-vn", "-af", "loudnorm=I=-14:LRA=11:TP=-1.5:print_format=json",
             "-f", "null", "-", measure=True)
    blocks = re.findall(r'\{\s*"input_i".*?\}', log, flags=re.S)
    if not blocks:
        raise RuntimeError("Mesure de sonie indisponible")
    return json.loads(blocks[-1])


def mix(folder, voices, effects, music):
    count = len(effects)
    if len(voices) != count or not count:
        raise ValueError("Nombre de pistes incohérent")
    length = count * 5
    inputs, filters = [], []
    def add(source):
        idx = len(inputs) // 2
        inputs.extend(["-i", source])
        return f"[{idx}:a]"

    for i, (voice, effect) in enumerate(zip(voices, effects)):
        for key, source in (("fx", effect), ("v", voice)):
            start = add(source) + "aresample=48000," if source else "anullsrc=r=48000:cl=stereo,"
            filters.append(start + "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                           "apad,atrim=duration=5,asetpts=PTS-STARTPTS,"
                           f"afade=t=in:d=0.018,afade=t=out:st=4.96:d=0.04[{key}{i}]")
    for key in ("fx", "v"):
        filters.append("".join(f"[{key}{i}]" for i in range(count)) +
                       f"concat=n={count}:v=0:a=1[{key}]")
    filters.append("[fx]volume=0.60[sounds]")
    bed = "sounds"
    if music:
        filters.append(add(music) + "aresample=48000,aformat=channel_layouts=stereo,"
                       f"apad,atrim=duration={length},afade=t=in:d=0.4,"
                       f"afade=t=out:st={length-0.8}:d=0.8,volume=0.28[score]")
        filters.append("[sounds][score]amix=inputs=2:normalize=0[bed]")
        bed = "bed"
    filters += ["[v]asplit=2[detector][speech]",
                f"[{bed}][detector]sidechaincompress=threshold=0.022:ratio=5:attack=12:release=280[duck]",
                "[speech][duck]amix=inputs=2:normalize=0:duration=first[bus]"]
    raw = folder / "mix.wav"
    ff(*inputs, "-filter_complex", ";".join(filters), "-map", "[bus]", "-ar", 48000,
       "-ac", 2, "-c:a", "pcm_f32le", raw)
    stats = measure_lufs(raw)
    keys = ("input_i", "input_lra", "input_tp", "input_thresh", "target_offset")
    if not all(math.isfinite(float(stats[k])) for k in keys):
        raise ValueError("Le mixage est silencieux ou invalide")
    filt = ("loudnorm=I=-14:LRA=11:TP=-1.5:linear=true:"
            f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
            f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']},aresample=48000,apad,atrim=duration={length}")
    target = folder / "master.wav"
    ff("-i", raw, "-af", filt, "-c:a", "pcm_f32le", target)
    return target


def assemble(folder, clips, vertical=False, audio=None, width=1024, height=576):
    if len(clips) not in (2, 3, 4, 6):
        raise ValueError("Durée non prise en charge")
    w, h = (height, width) if vertical else (width, height)
    args, filters = [], []
    for i, path in enumerate(clips):
        args += ["-i", path]
        # Deux images de marge de chaque côté du raccord. La parole reste sur sa grille de 5 s.
        head = 2 if i else 0
        tail = 2 if i < len(clips)-1 else 0
        filters.append(f"[{i}:v]fps=25,scale={w}:{h}:force_original_aspect_ratio=increase,"
                       f"crop={w}:{h},setsar=1,format=yuv420p,tpad=stop_mode=clone:stop=3,"
                       f"trim=end_frame=125,tpad=start_mode=clone:start={head}:stop_mode=clone:stop={tail},"
                       f"settb=1/25,setpts=N[v{i}]")
    last = "v0"
    for i in range(1, len(clips)):
        filters.append(f"[{last}][v{i}]xfade=transition=fade:duration=0.16:offset={5*i-.08:.2f}[j{i}]")
        last = f"j{i}"
    if audio:
        args += ["-i", audio]
    args += ["-filter_complex", ";".join(filters), "-map", f"[{last}]", "-map_metadata", "-1",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "17"]
    if audio:
        args += ["-map", f"{len(clips)}:a", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
    else:
        args += ["-an"]
    output = Path(folder) / "video.mp4"
    ff(*args, "-t", len(clips)*5, "-movflags", "+faststart", output)
    info = probe(output)
    video = next(t for t in info["streams"] if t["codec_type"] == "video")
    tracks = [t for t in info["streams"] if t["codec_type"] == "audio"]
    if (video["codec_name"] != "h264" or int(video["nb_frames"]) != 125*len(clips)
            or (video["width"], video["height"]) != (w, h) or len(tracks) != int(bool(audio))
            or tracks and (tracks[0]["codec_name"] != "aac"
                           or abs(float(tracks[0]["duration"]) - len(clips)*5) > .05)):
        raise RuntimeError("Le MP4 final ne respecte pas le format demandé")
    return output
