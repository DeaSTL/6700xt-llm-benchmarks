#!/usr/bin/env bash
set -euo pipefail

SHARED="/home/deastl/models/qwen4_shared"
WORK="/home/deastl/models/bench_work"
OUT="/home/deastl/models/bench_results"
BASE_URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main"

# Format: QUANT|MODE|RUN_DEFAULT (yes/no)
QUANTS=(
  "UD-IQ1_S|all-vram|yes"
  "UD-IQ1_M|all-vram|no"
  "UD-IQ2_XXS|near-vram|yes"
  "UD-IQ2_M|fit-hybrid|no"
  "UD-IQ3_XXS|fit-hybrid|no"
  "UD-IQ4_XS|fit-hybrid|yes"
  "UD-Q4_K_M|fit-hybrid|no"
)

for spec in "${QUANTS[@]}"; do
  IFS="|" read -r QUANT MODE RUN_DEFAULT <<< "$spec"
  SLUG=$(echo "$QUANT" | tr "[:upper:]-" "[:lower:]_")
  S1="$WORK/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
  S2="$WORK/Qwen4-35B-A3B-${QUANT}-00002-of-00002.gguf"
  DF="$WORK/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"

  echo ""
  echo "################################################################"
  echo "### QUANT: $QUANT | MODE: $MODE | RUN_DEFAULT: $RUN_DEFAULT"
  echo "################################################################"

  # Download shard 1 if not already present
  if [ ! -f "$S1" ]; then
    echo "Downloading shard 1 for $QUANT..."
    curl -fL -C - -sS -w "Downloaded $QUANT shard 1: %{size_download} B in %{time_total}s (%{speed_download} B/s)\n" \
      -o "$S1" "$BASE_URL/$QUANT/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
  else
    echo "Using cached shard 1: $S1"
  fi

  # Hardlink shared shard 2 & DFlash
  ln -f "$SHARED/engram-IQ4_NL.gguf" "$S2"
  ln -f "$SHARED/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" "$DF"

  docker rm -f qwen4-bench >/dev/null 2>&1 || true

  EXTRA_FLAGS=()
  if [ "$MODE" = "all-vram" ] || [ "$MODE" = "near-vram" ]; then
    EXTRA_FLAGS+=(--fit off -ngl 99)
  else
    EXTRA_FLAGS+=(--fit on --fit-target 1024 --load-mode none)
  fi

  T0=$(date +%s)
  docker run -d --name qwen4-bench \
    --device /dev/dri \
    -p 127.0.0.1:8081:8080 \
    -v "$WORK:/models:ro" \
    -v llama-vulkan-cache:/root/.cache \
    --entrypoint /app/llama-server \
    ghcr.io/ggml-org/llama.cpp:full-vulkan \
    -m "/models/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf" \
    --alias "Qwen4-35B-A3B-${QUANT}" \
    "${EXTRA_FLAGS[@]}" \
    --lazy-mode on \
    -ot per_layer_token_embd=CPU \
    --spec-type draft-dflash \
    -md /models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
    -fa on \
    -np 1 \
    -c 16384 \
    -ctk q8_0 -ctv q4_0 \
    -t 24 \
    --numa distribute \
    --host 0.0.0.0 --port 8080 >/dev/null

  READY=0
  for i in $(seq 1 120); do
    if ! docker ps -q --filter name=qwen4-bench | grep -q .; then
      echo "ERROR: container exited early for $QUANT!"
      docker logs qwen4-bench 2>&1 | tail -n 25 || true
      break
    fi
    if curl -sf http://127.0.0.1:8081/health | grep -q "ok"; then
      READY=1
      break
    fi
    sleep 2
  done
  LOAD_S=$(( $(date +%s) - T0 ))

  if [ "$READY" -eq 1 ]; then
    echo "Server ready for $QUANT in ${LOAD_S}s!"
    # Run effort=low + microbench
    python3 /home/deastl/models/bench_suite.py \
      --label "Qwen4-35B-A3B-${QUANT} (effort=low)" \
      --quant "$QUANT" \
      --launch-mode "${MODE}+dflash" \
      --load-time-s "$LOAD_S" \
      --effort low \
      --out "$OUT/qwen4_${SLUG}_low.json" || echo "WARN: low bench failed for $QUANT"

    if [ "$RUN_DEFAULT" = "yes" ]; then
      python3 /home/deastl/models/bench_suite.py \
        --label "Qwen4-35B-A3B-${QUANT} (effort=default)" \
        --quant "$QUANT" \
        --launch-mode "${MODE}+dflash" \
        --load-time-s "$LOAD_S" \
        --skip-microbench \
        --out "$OUT/qwen4_${SLUG}_default.json" || echo "WARN: default bench failed for $QUANT"
    fi
  fi

  docker rm -f qwen4-bench >/dev/null 2>&1 || true
  rm -f "$S1" "$S2" "$DF"
  sleep 2
done

echo ""
echo "=== ALL 7 QWEN4 QUANTS BENCHMARKED ==="
ls -lh "$OUT"/
