"""Moteurs audio locaux au worker. Un processus par famille de modèles et par lot."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from warmup import ROOT
from editing import fit_speech

SPEAKERS = ("af_heart", "af_bella", "af_nicole", "am_michael", "am_onyx", "am_fenrir", "bm_george", "ff_siwis")


def batch(folder, operation, **settings):
    folder = Path(folder).resolve()
    spec = folder / f"{operation}.json"
    spec.write_text(json.dumps(settings))
    env = dict(os.environ, TMPDIR=str(folder), TMP=str(folder), TEMP=str(folder),
               MPLCONFIGDIR=str(folder / "matplotlib"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), operation, str(spec)],
                       env=env, cwd=folder, check=True, timeout=3600, stdout=subprocess.DEVNULL)
    finally:
        spec.unlink(missing_ok=True)


def style_reference(folder, speaker, speed, language, models=ROOT):
    import numpy as np
    import onnxruntime as rt
    import soundfile as sf

    if speaker not in SPEAKERS or not 0.8 <= speed <= 1.2:
        raise ValueError("Style de voix non reconnu")
    # Une courte phrase phonétisée permet de produire une référence avec sa transcription exacte.
    if language == "fr":
        if speaker.startswith("af_"):
            speaker = "ff_siwis"
        text = "Le matin, je marche au bord de la mer. Le soleil se lève et la ville se réveille doucement."
        phones = "lə matɛ̃, ʒə maʁʃ o bɔʁ də la mˈɛʁ. lə sɔlɛj sə lˈɛv, e la vil sə ʁevɛj dusəmˈɑ̃."
    else:
        text = "In the morning, I walk along the shore. The sun rises and the city slowly comes to life."
        phones = "ɪn ðə mˈɔɹnɪŋ, aɪ wˈɔk əlˈɔŋ ðə ʃˈɔɹ. ðə sˈʌn ɹˈaɪzᵻz ænd ðə sˈɪɾi slˈoʊli kˈʌmz tə lˈaɪf."
    base = models / "kokoro"
    vocab = json.loads((base / "tokenizer.json").read_text())["model"]["vocab"]
    ids = [vocab[c] for c in phones]
    styles = np.fromfile(base / f"voices/{speaker}.bin", dtype="<f4").reshape(-1, 256)
    engine = rt.InferenceSession(str(base / "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
    wave = engine.run(None, {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
                             "style": styles[len(ids):len(ids)+1],
                             "speed": np.array([speed], dtype=np.float32)})[0].reshape(-1)
    if not np.isfinite(wave).all() or wave.size < 48000 or wave.std() < .001:
        raise RuntimeError("Référence vocale invalide")
    sf.write(folder / "voice.wav", wave, 24000)
    return text


def transcribe(folder):
    from transformers import pipeline
    import soundfile as sf

    asr = pipeline("automatic-speech-recognition", model=str(ROOT / "asr"), device=0)
    wave, sr = sf.read(folder / "voice.wav", dtype="float32")
    text = asr({"array": wave, "sampling_rate": sr}, generate_kwargs={"task": "transcribe"})["text"].strip()
    if not text:
        raise ValueError("Aucune parole détectée")
    (folder / "transcript.txt").write_text(text, encoding="utf-8")


def speech(folder, lines, ref_text, language, seed):
    from f5_tts.api import F5TTS
    import numpy as np

    french = language == "fr"
    base = ROOT / ("f5-fr" if french else "f5")
    checkpoint = "model_last_reduced.pt" if french else "model_1250000.safetensors"
    engine = F5TTS(model="F5TTS_Base" if french else "F5TTS_v1_Base",
                   ckpt_file=str(base / checkpoint), vocab_file=str(base / "vocab.txt"),
                   vocoder_local_path=str(ROOT / "vocos"), device="cuda")
    for index, line in enumerate(lines):
        if not line:
            continue
        file = folder / f"raw{index}.wav"
        wave, _, _ = engine.infer(ref_file=str(folder / "voice.wav"), ref_text=ref_text,
                                  gen_text=line, file_wave=str(file), seed=seed+index,
                                  show_info=lambda *args: None, progress=None)
        if not np.isfinite(wave).all() or np.std(wave) < .001:
            raise ValueError("Le moteur vocal n’a produit aucune parole exploitable")
        fit_speech(file, folder / f"dialogue{index}.wav")


def foley(folder, cues, seed):
    import torch
    import soundfile as sf
    from mmaudio.eval_utils import small_44k, load_video, generate
    from mmaudio.model.flow_matching import FlowMatching
    from mmaudio.model.networks import get_my_mmaudio
    from mmaudio.model.utils.features_utils import FeaturesUtils

    base = ROOT / "mmaudio"
    with torch.inference_mode():
        net = get_my_mmaudio(small_44k.model_name).to("cuda", torch.bfloat16).eval()
        net.load_weights(torch.load(base / small_44k.model_path, map_location="cpu", weights_only=True))
        features = FeaturesUtils(tod_vae_ckpt=base / small_44k.vae_path,
                                 synchformer_ckpt=base / small_44k.synchformer_ckpt,
                                 enable_conditions=True, mode="44k", need_vae_encoder=False)
        features = features.to("cuda", torch.bfloat16).eval()
        flow = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=25)
        for index, prompt in enumerate(cues):
            video = load_video(folder / f"final{index}.mp4", 5.0, load_all_frames=False)
            seq = small_44k.seq_cfg
            seq.duration = video.duration_sec
            net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
            wave = generate(video.clip_frames.unsqueeze(0), video.sync_frames.unsqueeze(0), [prompt],
                            negative_text=["music, score, singing, speech, dialogue, narration, voices"],
                            feature_utils=features, net=net, fm=flow, cfg_strength=4.5,
                            rng=torch.Generator(device="cuda").manual_seed(seed+index))
            sound = wave[0].float().cpu()
            if not torch.isfinite(sound).all():
                raise RuntimeError("Échantillons MMAudio invalides")
            sf.write(folder / f"fx{index}.wav", sound.reshape(-1, sound.shape[-1]).T.numpy(), seq.sampling_rate)


def music(folder, cue, duration, seed):
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    import soundfile as sf

    torch.manual_seed(seed)
    processor = AutoProcessor.from_pretrained(ROOT / "music", local_files_only=True)
    model = MusicgenForConditionalGeneration.from_pretrained(
        ROOT / "music", torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
    tokens = processor(text=["Original instrumental film score, no vocals, " + cue],
                       padding=True, truncation=True, max_length=240, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        audio = model.generate(**tokens, do_sample=True, guidance_scale=3,
                               max_new_tokens=min(1503, duration * 50 + 3))
    if not torch.isfinite(audio).all():
        raise RuntimeError("Échantillons MusicGen invalides")
    sf.write(folder / "music.wav", audio[0].float().cpu().numpy().T, model.config.audio_encoder.sampling_rate)


if __name__ == "__main__":
    action, path = sys.argv[1:]
    spec = Path(path)
    tempfile.tempdir = str(spec.parent)
    operations = {"speech": speech, "foley": foley, "music": music, "transcribe": transcribe}
    operations[action](spec.parent, **json.loads(spec.read_text()))
