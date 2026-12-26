#!/bin/bash
set -euo pipefail
lock="$(dirname "$0")/requirements.lock"
uv pip install --no-deps numpy==1.26.4 setuptools==79.0.1 cython==3.2.3 wheel==0.45.1
uv pip install --no-deps --no-build-isolation-package insightface -r "$lock"
echo JOSIANNE_BOOT=60
uv pip install --no-deps facenet-pytorch==2.6.0
uv pip install --no-deps --target /opt/latent-libs diffusers==0.32.2
uv pip install --no-deps --target /opt/train-libs \
  'git+https://github.com/huggingface/diffusers.git@1448b035859dd57bbb565239dcdd79a025a85422'
