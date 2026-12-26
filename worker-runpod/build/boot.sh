#!/bin/bash
# Démarrage depuis les sources publiques quand aucune image du studio n'est publiée.
set -eo pipefail
cd /opt/studio
export DEBIAN_FRONTEND=noninteractive UV_HTTP_TIMEOUT=180 UV_NO_PROGRESS=1 UV_NO_CACHE=1
export VIRTUAL_ENV=/opt/env PATH="/opt/env/bin:/opt/llama:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export HF_HOME=/tmp/models HF_HUB_CACHE=/tmp/models/hub HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export LD_LIBRARY_PATH="/opt/llama:$LD_LIBRARY_PATH"
for lib in cublas cuda_runtime cudnn cufft curand cuda_nvrtc; do
    export LD_LIBRARY_PATH="/opt/env/lib/python3.11/site-packages/nvidia/$lib/lib:$LD_LIBRARY_PATH"
done
mkdir -p /tmp/models/comfy
if [ ! -f /opt/studio-ready ]; then
    echo JOSIANNE_BOOT=12
    apt-get update
    apt-get install -y --no-install-recommends git build-essential libgl1 libglib2.0-0t64 libgomp1 \
        libsndfile1 tini aria2 ffmpeg ca-certificates curl
    rm -rf /var/lib/apt/lists/*
    ln -sfn /app /opt/llama
    test -x /opt/llama/llama-server
    echo JOSIANNE_BOOT=20
    curl -fsSL --retry 4 https://github.com/astral-sh/uv/releases/download/0.9.17/uv-x86_64-unknown-linux-musl.tar.gz -o /tmp/uv.tar.gz
    echo 'ab616c1851e7b1ed377a9ff3997dcee184bea7eda0b20bc8607abba6c469cbad  /tmp/uv.tar.gz' | sha256sum -c -
    tar -xzf /tmp/uv.tar.gz --strip-components=1 -C /usr/local/bin uv-x86_64-unknown-linux-musl/uv
    rm /tmp/uv.tar.gz
    uv venv --managed-python --python 3.11 /opt/env
    echo JOSIANNE_BOOT=30
    # Les dépôts publics et les bibliothèques Python sont indépendants.
    python build/sources.py &
    sources_pid=$!
    # Le cache Qwen ne dépend ni de Torch ni de ComfyUI. Réutilisé par warmup.
    python warmup.py --boot director &
    qwen_pid=$!
    sed -i 's/\r$//' build/dependencies.sh
    bash build/dependencies.sh
    echo JOSIANNE_BOOT=75
    wait "$sources_pid"
    wait "$qwen_pid"
    printf '%s\n' /opt/MMAudio /opt/F5-TTS/src > /opt/env/lib/python3.11/site-packages/studio.pth
    ln -s /opt/studio/nodes /opt/ComfyUI/custom_nodes/studio
    echo JOSIANNE_BOOT=90
    python build/check.py
    touch /opt/studio-ready
fi
echo JOSIANNE_BOOT=100
exec /usr/bin/tini -s -g -- python -u handler.py
