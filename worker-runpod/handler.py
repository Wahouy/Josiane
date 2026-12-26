"""Point d'entrée de l'endpoint unique du studio."""
import json
import logging
from threading import Event, Lock, Thread
import time

from director import director, validate_request
from production import create_character, produce, prompt_options
from transfers import Sessions
from warmup import prepare
from train_lora import gpu_usage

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
            cache = prepare({"director"}, progress=report)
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
    data = job.get("input")
    if not isinstance(data, dict):
        return {"error": "Objet input obligatoire"}
    active = data.get("action") in (*PRODUCTION, "warmup", "generate_prompt")
    done, mutex = Event(), Lock()
    latest, usage = {"stage": "starting"}, {}
    started = time.monotonic()

    def publish():
        event = dict(latest, **usage, pulse=int(time.monotonic()-started))
        try:
            runpod.serverless.progress_update(job, json.dumps(event, ensure_ascii=False))
        except Exception as error:
            logging.warning("Progression indisponible (%s)", type(error).__name__)

    def report(event):
        with mutex:
            latest.clear()
            latest.update(event)
            publish()

    def monitor():
        while not done.wait(10):
            sample = gpu_usage()
            with mutex:
                if done.is_set():
                    return
                usage.clear()
                usage.update(sample)
                publish()

    try:
        if active:
            Thread(target=monitor, daemon=True).start()
        return dispatch(data, report)
    except (ValueError, KeyError, TypeError) as error:
        return {"error": str(error)[:350]}
    except Exception as error:
        logging.error("Échec du traitement (%s)", type(error).__name__)
        return {"error": f"{type(error).__name__} — {str(error)[:350]}"}
    finally:
        done.set()


if __name__ == "__main__":
    import runpod
    sessions.expire(all_sessions=True)
    Thread(target=cleanup_loop, daemon=True).start()
    runpod.serverless.start({"handler": handler})
