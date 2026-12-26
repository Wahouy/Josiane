#!/bin/sh
set -eu
cd "$(dirname "$0")"
base="$(pwd -P)"
runtime="$base/studio_data/runtime"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
python="$runtime/unix/bin/python"
valid_python() {
    "$1" -c 'import sys,ssl; sys.exit(sys.version_info < (3,11))' >/dev/null 2>&1
}
if ! valid_python "$python"; then
    if command -v python3 >/dev/null 2>&1 && valid_python python3; then
        python=python3
    else
        echo 'Installation locale de Python pour Josianne Studio…'
        case "$(uname -s)-$(uname -m)" in
            Darwin-arm64|Darwin-aarch64) target=aarch64-apple-darwin; hash=a1e1464aa1d04d5e5fa700aa2f2e10397d1114e835dbd56be25ba65c9a31bd99 ;;
            Darwin-x86_64) target=x86_64-apple-darwin; hash=249e7fb18d45c06ba283c48f0a8e586ecc5fbb9e8dad0923c4169a7c4db815b2 ;;
            Linux-aarch64|Linux-arm64) target=aarch64-unknown-linux-musl; hash=f6f48a301f8e855765af42ef50257af0cebc9c5439dfdcbc188142941aea45ca ;;
            Linux-x86_64) target=x86_64-unknown-linux-musl; hash=ab616c1851e7b1ed377a9ff3997dcee184bea7eda0b20bc8607abba6c469cbad ;;
            *) echo 'Python 3.11 ou supérieur requis sur cette architecture.' >&2; exit 1 ;;
        esac
        mkdir -p "$runtime"
        file="$runtime/uv.tar.gz"
        url="https://github.com/astral-sh/uv/releases/download/0.9.17/uv-$target.tar.gz"
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL --retry 3 "$url" -o "$file"
        else
            wget -O "$file" "$url"
        fi
        if command -v sha256sum >/dev/null 2>&1; then
            printf '%s  %s\n' "$hash" "$file" | sha256sum -c -
        else
            printf '%s  %s\n' "$hash" "$file" | shasum -a 256 -c -
        fi
        tar -xzf "$file" -C "$runtime" "uv-$target/uv"
        rm "$file"
        export UV_PYTHON_INSTALL_DIR="$runtime/cpython"
        "$runtime/uv-$target/uv" venv --no-config --managed-python --python 3.12 "$runtime/unix"
        valid_python "$python"
    fi
fi
if [ "$python" = python3 ]; then
    python3 -m venv "$runtime/unix"
    python="$runtime/unix/bin/python"
fi
stamp="$runtime/minilm/installed"
requirements="$base/local-studio/requirements-cpu.txt"
semantic="$base/local-studio/semantic.py"
signature="$(cksum "$requirements" "$semantic")"
if [ ! -s "$runtime/minilm/model_quantized.onnx" ] || [ ! -s "$runtime/minilm/tokenizer.json" ] ||
   [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$signature" ]; then
    if [ -x "$runtime/uv" ]; then
        "$runtime/uv" pip install --python "$python" --only-binary=:all: -r "$requirements"
    else
        "$python" -m pip install --only-binary=:all: -r "$requirements"
    fi
    "$python" "$semantic"
    printf '%s\n' "$signature" > "$stamp"
fi
exec "$python" "$base/local-studio/studio.py"
