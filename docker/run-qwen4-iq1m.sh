#!/usr/bin/env bash
# Fastest 100%-VRAM Qwen4-35B-A3B config on 12 GB RX 6700 XT (~48 tok/s decode, ~1,067 tok/s pp4096, 71W)
# Expects /home/deastl/models/Qwen4-35B-A3B-UD-IQ1_M to contain:
#   - Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf (9.08/10.08 GiB)
#   - Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf (10.73 GiB engram-IQ4_NL)
#   - dflash-Qwen4-35B-A3B-Q4_K_M.gguf (230 MiB)
set -euo pipefail

MODEL_DIR="${1:-/home/deastl/models/Qwen4-35B-A3B-UD-IQ1_M}"
PORT="${PORT:-8081}"

docker rm -f qwen4-iq1m >/dev/null 2>&1 || true

docker run -d --name qwen4-iq1m \
  --restart unless-stopped \
  --device /dev/dri \
  -p "${PORT}:8080" \
  -v "${MODEL_DIR}:/models:ro" \
  -v llama-vulkan-cache:/root/.cache \
  --entrypoint /app/llama-server \
  ghcr.io/ggml-org/llama.cpp:full-vulkan \
  -m /models/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  --alias "Qwen4-35B-A3B-UD-IQ1_M" \
  --fit off \
  -ngl 99 \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --spec-type draft-dflash \
  -md /models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --chat-template-kwargs '{"reasoning_effort":"low"}' \
  -fa on \
  -np 1 \
  -c 16384 \
  -ctk q8_0 -ctv q4_0 \
  -t 24 \
  --numa distribute \
  --host 0.0.0.0 --port 8080
