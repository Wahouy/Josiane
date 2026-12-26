"""Index de scénarios MiniLM multilingue. Inférence sur CPU, sans envoyer les textes."""
import base64
import functools
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

HOME = Path(__file__).resolve().parents[1] / "studio_data/runtime/minilm"
BASE = "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/2c4055b12046f11709e9df2c122e59ffbdc2f900/"
FILES = {
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
    "onnx/model_quantized.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
}


def install():
    HOME.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        dest = HOME / Path(name).name
        if dest.is_file():
            with dest.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                    continue
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            part = Path(tmp) / dest.name
            sha = hashlib.sha256()
            with urlopen(BASE + name, timeout=60) as source, part.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
                    sha.update(block)
            if sha.hexdigest() != digest:
                raise ValueError("Empreinte du modèle sémantique incorrecte")
            os.replace(part, dest)


@functools.lru_cache(maxsize=1)
def model():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(HOME / "tokenizer.json"))
    tok.enable_truncation(max_length=128, stride=16)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    engine = ort.InferenceSession(str(HOME / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
    return tok, engine


@functools.lru_cache(maxsize=64)
def vector(text):
    import numpy as np
    tok, engine = model()
    first = tok.encode(text)
    parts = []
    for span in [first, *first.overflowing]:
        data = {"input_ids": [span.ids], "attention_mask": [span.attention_mask], "token_type_ids": [span.type_ids]}
        feed = {x.name: np.array(data[x.name], dtype=np.int64) for x in engine.get_inputs()}
        parts.append(engine.run(None, feed)[0][0].mean(axis=0))
    embedding = np.mean(parts, axis=0)
    return base64.b64encode((embedding / np.linalg.norm(embedding)).astype("<f4").tobytes()).decode()


def similarity(one, two):
    import numpy as np
    def unpack(value):
        return np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4")
    return float(unpack(one) @ unpack(two))


if __name__ == "__main__":
    install()
    vector("Vérification du moteur sémantique local")
