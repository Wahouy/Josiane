# syntax=docker/dockerfile:1
# Contexte de compilation = racine du dépôt GitHub.
FROM ghcr.io/ggml-org/llama.cpp@sha256:d3ec29dc40f5b94348fe421ca02b5940ee85ad63e268d6823c587cd56d52ee65 AS llama
FROM python:3.11-slim-trixie AS build
ENV UV_HTTP_TIMEOUT=180 UV_NO_PROGRESS=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential libgl1 libglib2.0-0t64 && \
    pip install --no-cache-dir uv==0.9.17 && uv venv /opt/env
ENV VIRTUAL_ENV=/opt/env PATH="/opt/env/bin:$PATH"
COPY worker-runpod/build/requirements.lock worker-runpod/build/dependencies.sh /build/
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i 's/\r$//' /build/dependencies.sh && bash /build/dependencies.sh
COPY worker-runpod/build/sources.py /build/
RUN python /build/sources.py && \
    printf '%s\n' /opt/MMAudio /opt/F5-TTS/src > /opt/env/lib/python3.11/site-packages/studio.pth

FROM python:3.11-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates aria2 ffmpeg git tini libgl1 libglib2.0-0t64 libgomp1 libsndfile1 libcurl4t64 && \
    rm -rf /var/lib/apt/lists/* && mkdir -p /tmp/models/comfy
COPY --from=build /opt/ /opt/
COPY --from=llama /app/ /opt/llama/
ENV VIRTUAL_ENV=/opt/env PATH="/opt/env/bin:/opt/llama:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH="/opt/llama:/opt/env/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/env/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/env/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/env/lib/python3.11/site-packages/nvidia/cufft/lib:/opt/env/lib/python3.11/site-packages/nvidia/curand/lib:/opt/env/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib" \
    HF_HOME=/tmp/models HF_HUB_CACHE=/tmp/models/hub HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
    TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
WORKDIR /opt/studio
COPY worker-runpod/ ./
RUN ln -s /opt/studio/nodes /opt/ComfyUI/custom_nodes/studio && \
    python -c "import runpod, torch, f5_tts.api, mmaudio.eval_utils; from transformers import MusicgenForConditionalGeneration" && \
    (cd /opt/LatentSync && PYTHONPATH=/opt/latent-libs python -c "import scripts.inference") && \
    (cd /opt/ai-toolkit && PYTHONPATH=/opt/train-libs python -c "from extensions_built_in.sd_trainer.SDTrainer import SDTrainer") && \
    python build/check.py && python -m unittest discover -s tests && python -m unittest test_worker && du -sh /opt
ENTRYPOINT ["/usr/bin/tini","-g","--"]
CMD ["python","-u","handler.py"]
