"""Point d'entrée de l'endpoint unique du studio."""
import json
import logging
from threading import Lock, Thread
import time

from director import director, validate_request
from production import create_character, produce, prompt_options
from transfers import Sessions
from warmup import prepare

GPU = Lock()
sessions = Sessions()
FILE_ACTIONS = {"begin_upload", "upload_chunk", "download_chunk", "complete", "discard"}
PRODUCTION = {"create_character", "photo", "video"}


def cleanup_loop():
    while True:
        time.sleep(30)
        with GPU:
            try:
                sessions.expire()
            except OSError:
                logging.exception("Nettoyage des transferts interrompu")


def dispatch(data, report, storage=sessions):
    if not isinstance(data, dict) or not isinstance(data.get("action"), str):
        raise ValueError("Objet input avec action obligatoire")
    action = data["action"]
    with GPU:
        storage.expire()
        if action in FILE_ACTIONS:
            return storage.route(data)
        if action == "purge":
            director.stop()
            storage.expire(all_sessions=True)
            return {"status": "released", "cache": "retained"}
        if action in PRODUCTION:
            token, folder = storage.consume(data)
            try:
                if action == "create_character":
                    files, info = create_character(folder, data, report)
                else:
                    prompt_options(data)
                    files, info = produce(folder, data, report)
                report({"stage": "export"})
                return storage.publish(token, files, info)
            except BaseException:
                storage.purge(token)
                raise
            finally:
                # Détruire les contextes multimodaux qui ont reçu des photos de la session.
                director.stop()
        if action == "warmup":
            import torch
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("Le studio nécessite un worker CUDA BF16")
            cache = prepare(progress=report)
            report({"stage": "gpu", "percent": 100})
            director.start()
            return {"status": "ready", "gpu": torch.cuda.get_device_name(0), "cache": cache}
        if action == "generate_prompt":
            validate_request(data)
            prepare({"director"}, report)
            report({"stage": "writing"})
            return director.generate(data)
        raise ValueError("Action inconnue")


def handler(job):
    import runpod

    def report(event):
        try:
            runpod.serverless.progress_update(job, json.dumps(event, ensure_ascii=False))
        except Exception as error:
            logging.warning("Progression indisponible (%s)", type(error).__name__)

    try:
        return dispatch(job.get("input"), report)
    except (ValueError, KeyError, TypeError) as error:
        return {"error": str(error)[:350]}
    except Exception as error:
        logging.error("Échec du traitement (%s)", type(error).__name__)
        return {"error": f"{type(error).__name__} — {str(error)[:350]}"}


if __name__ == "__main__":
    import runpod
    sessions.expire(all_sessions=True)
    Thread(target=cleanup_loop, daemon=True).start()
    runpod.serverless.start({"handler": handler})
