#!/usr/bin/env bash
# All-VRAM Qwen3.5-9B Q6_K with vision (mmproj-F16), 96k context pool, and 4 parallel slots (~43-105 tok/s)
set -euo pipefail

MODEL_DIR="${1:-/home/deastl/models/Qwen3.5-9B}"
PORT="${PORT:-8081}"

docker rm -f qwen35-9b >/dev/null 2>&1 || true

docker run -d --name qwen35-9b \
  --restart unless-stopped \
  --device /dev/dri \
  -p "${PORT}:8080" \
  -v "${MODEL_DIR}:/models:ro" \
  -v llama-vulkan-cache:/root/.cache \
  --entrypoint /app/llama-server \
  ghcr.io/ggml-org/llama.cpp:full-vulkan \
  -m /models/Qwen3.5-9B-Q6_K.gguf \
  --mmproj /models/mmproj-F16.gguf \
  --alias "Qwen3.5-9B" \
  -ngl 99 \
  -fa on \
  -np 4 \
  -c 98304 \
  -ctk q8_0 -ctv q4_0 \
  --host 0.0.0.0 --port 8080
