#!/usr/bin/env bash
# 8/8 accuracy Qwen4-35B-A3B config on 12 GB RX 6700 XT (~22 tok/s decode, 67W, reasoning_effort=low default)
set -euo pipefail

MODEL_DIR="${1:-/home/deastl/models/Qwen4-35B-A3B-UD-IQ2_XXS}"
PORT="${PORT:-8081}"

docker rm -f qwen4-iq2 >/dev/null 2>&1 || true

docker run -d --name qwen4-iq2 \
  --restart unless-stopped \
  --device /dev/dri \
  -p "${PORT}:8080" \
  -v "${MODEL_DIR}:/models:ro" \
  -v llama-vulkan-cache:/root/.cache \
  --entrypoint /app/llama-server \
  ghcr.io/ggml-org/llama.cpp:full-vulkan \
  -m /models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --alias "Qwen4-35B-A3B-UD-IQ2_XXS" \
  --fit off \
  -ngl 99 \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --spec-type draft-dflash \
  -md /models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --chat-template-kwargs '{"reasoning_effort":"low"}' \
  -fa on \
  -np 1 \
  -c 32768 \
  -ctk q8_0 -ctv q4_0 \
  -t 24 \
  --numa distribute \
  --host 0.0.0.0 --port 8080
