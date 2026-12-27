# AMD Radeon RX 6700 XT (12 GB) Local LLM Systems Benchmarks

> **Companion Study:** This repository focuses purely on **hardware characterization, VRAM/GTT cliffs, Vulkan `llama.cpp` systems tuning, batching, and GPU power/thermals** on a 12 GB AMD Radeon RX 6700 XT. For the companion **model quality, quantization precision, and Effective Reasoning tok/s** study, see **[DeaSTL/reasoning-quant-benchmarks](https://github.com/DeaSTL/reasoning-quant-benchmarks)**.

---

## TL;DR — What a 12 GB RX 6700 XT Can Actually Do in Late 2026

* **Measured Effective GDDR6 Bandwidth:** **~298 GB/s** in containerized Vulkan RADV `llama.cpp` (~78% of the card's 384 GB/s theoretical peak).
* **The 10.6 GiB Usable VRAM Cliff:** On a Linux desktop (~1.4 GiB compositor baseline), crossing **10.6 GiB** of active weights + KV cache triggers an **8× prefill collapse** (`1,067 → 131 tok/s`) and **2.2× decode drop** (`48.3 → 21.7 tok/s`) from just +0.9 GiB of PCIe GTT spill.
* **All-VRAM Speeds:** Up to **1,100 tok/s** `pp4096` prefill and **48.3–54.4 tok/s** decode on `Qwen4-35B-A3B` (`UD-IQ1_M` + DFlash, 71 W GPU board power), or **723 tok/s** `pp4096` / **43.1 tok/s** single-stream / **104.8 tok/s** 4× batched decode on dense `Qwen3.5-9B-Q6_K` with vision + 96k context (175 W GPU board power).
* **Key `llama.cpp` Vulkan Gotcha:** Combining manual `-ot per_layer_token_embd=CPU` with `--fit on` can cause Vulkan RADV to over-allocate excess layers into slow PCIe GTT instead of `CPU_REPACK` (halving `UD-IQ4_XS` from `14.8` to `7.2 tok/s` and triggering HTTP 500 on `UD-Q4_K_M`).

---

## 1. Hardware & Containerized Testbed

Everything was benchmarked in Docker with zero host package modifications:

| Component | Specification |
| :--- | :--- |
| **Machine / OS** | Dell Precision 7820 Tower · Ubuntu 26.04.1 LTS (Linux `7.0.0-44-generic`) |
| **GPU** | Sapphire AMD Radeon RX 6700 XT (Navi 22, 12,272 MiB GDDR6, 384 GB/s peak, **~298 GB/s measured effective**) |
| **Desktop VRAM Baseline** | ~1.4 GiB (Sway Wayland compositor + apps) → **~10.6 GiB usable VRAM** |
| **CPU** | Dual Intel Xeon Gold 6126 (24 cores / 48 threads, AVX-512, 2 NUMA nodes) |
| **System RAM** | 64 GiB DDR4 (**4 × 16 GiB DIMMs across 4 of 12 memory channels** — verified via `/sys/devices/system/edac/mc`) |
| **Storage** | 960 GB Enterprise SATA SSD (`VK0960GFDKK`) — hosts lazy-loaded Qwen 4 engrams |
| **Container Image** | `ghcr.io/ggml-org/llama.cpp:full-vulkan` (`1.2.0-dev` b13719, commit `525dba565`, digest `sha256:45b74075084c382a9993864930395633a2a5fb8d97a7d50cbd6bf8208ca7f5a2`) |
| **GPU Driver** | Linux `amdgpu` + Mesa RADV Vulkan `26.0.8` (`/dev/dri` passthrough) |

*Telemetry is sampled at 2 Hz directly from Linux `sysfs`/`hwmon` (`gpu_busy_percent`, `mem_info_vram_used`, `mem_info_gtt_used`, `power1_average`, edge/junction/mem temperatures) plus `/proc/stat` and `/proc/meminfo`.*

---

## 2. The 12 GB VRAM / GTT Spill Cliff (`Qwen4-35B-A3B` Sweep)

`Qwen4-35B-A3B` pairs a 35B MoE (~3B active/token) with a 10.73 GiB lazy-loaded n-gram engram table (`--lazy-mode on`) and a 230 MiB DFlash speculative draft head. Because every quant from `UD-IQ1_S` through `UD-Q4_K_XL` shares the exact same byte-for-byte shard 2 (`oid=419b93856e79`), sweeping shard 1 across **9.08 → 22.04 GiB** cleanly probes the exact 12 GB VRAM boundary.

![The 12 GB RX 6700 XT VRAM and GTT Cliff](charts/01_gtt_cliff_prefill_decode.png)

### Hardware Telemetry Across the 7-Quant Sweep

| Quant | Shard 1 | Launch Mode | Peak VRAM | Peak GTT | `pp1024` | `pp4096` | Decode | Avg GPU Power | Peak Junc Temp |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`UD-IQ1_S`** | 9.08 GiB | `all-vram+dflash` | 11,046 MiB | **1,508 MiB** | 536 t/s | **1,100 t/s** | **46.1 t/s** | 67.2 W | 88 °C |
| **`UD-IQ1_M`** | 10.08 GiB | `all-vram+dflash` | 12,044 MiB | **1,564 MiB** | 545 t/s | **1,067 t/s** | **48.3 t/s** | 71.2 W | 86 °C |
| **`UD-IQ2_XXS`** | 11.06 GiB | `near-vram+dflash` | 12,174 MiB | 2,450 MiB | 124 t/s | 131 t/s | 21.7 t/s | 67.1 W | 71 °C |
| `UD-IQ2_M` | 14.06 GiB | `fit-hybrid+dflash`\* | 12,181 MiB | 5,574 MiB | 45 t/s | 55 t/s | 12.9 t/s | 65.4 W | 70 °C |
| `UD-IQ3_XXS` | 16.03 GiB | `fit-hybrid+dflash`\* | 12,252 MiB | 7,499 MiB | 38 t/s | 50 t/s | 9.6 t/s | 64.1 W | — |
| `UD-IQ4_XS` | 19.11 GiB | `fit-hybrid+dflash`\* | 12,142 MiB | 10,696 MiB | 39 t/s | 49 t/s | 7.2 t/s\* | 61.4 W | 68 °C |
| `UD-Q4_K_M` | 22.04 GiB | `fit-hybrid+dflash`\* | 12,067 MiB | 13,656 MiB | *HTTP 500* | — | 3.7 t/s | 53.9 W | — |

*\*Passing manual `-ot per_layer_token_embd=CPU` alongside `--fit on` caused Vulkan RADV to spill into PCIe GTT instead of `CPU_REPACK`. Without `-ot`, `UD-IQ4_XS` stays out of GTT and runs at **14.8–15.0 tok/s** (see Section 3).*

> **Incomplete Upper-Quant Failure Modes:** `UD-IQ3_XXS` completed all microbenchmarks (`pp4096 = 50.0 tok/s`) and 4 eval prompts before exceeding the 360s HTTP timeout on prompt #5. `UD-Q4_K_M` hit `13.6 GiB` GTT spill (`3.7 tok/s` on `pp64`) and returned `HTTP 500` during `pp1024`.

---

## 3. Vulkan `llama.cpp` Optimization Ladder (Hybrid Offload Tuning)

Before running the full sweep, we benchmarked individual `llama.cpp` systems flags step-by-step on `Qwen4-35B-A3B` (logged in [`results/supplemental_runs.json`](results/supplemental_runs.json)):

![Qwen4 Hybrid Optimization Ladder](charts/02_hybrid_optimization_ladder.png)

* **`--load-mode none` (AVX-512 CPU repacking):** Switching off `mmap` for CPU-offloaded MoE experts jumped `UD-IQ4_XS` from **6.2 → 14.8 tok/s** (**2.4×**) and cut load time from 110s → 59s.
* **Dynamic MoE LRU Cache (`-ncmoe 40 --moe-cache-mib 6144`):** Cleanly kept VRAM at `10,279 MiB` and loaded in 42s, but Vulkan PCIe uploads on cache misses capped warm decode at **16.2 tok/s** (slower than pinning ~85% directly in VRAM at **22.2 tok/s**).
* **DFlash Speculative Decoding (`--spec-type draft-dflash`):** Sustained **52–59% draft acceptance** across all tested Qwen 4 quants (from 1-bit to 4-bit).
* **Dual-Xeon Channel Bottleneck:** EDAC revealed only **4 of 12 DDR4 memory channels** populated (`4 × 16 GiB`, ~85 GB/s theoretical peak), explaining why any ~10 GiB CPU-RAM spill caps hybrid MoE decode around ~15 tok/s.

---

## 4. Context + Vision VRAM Cliff & Continuous Batching (`Qwen3.5-9B-Q6_K`)

With a dense 9B model (`6.95 GiB` at `Q6_K`) fitting completely inside the RX 6700 XT, two hardware behaviors stand out:

![Context Vision Cliff and Continuous Batching Scaling](charts/03_context_vision_and_batching.png)

### Context + Vision Headroom (`mmproj-F16.gguf`, 0.86 GiB)
* **32k `Q8/Q8` (text only):** `8,556 MiB` VRAM → **41.1 tok/s** decode, **443 tok/s** prefill.
* **128k `Q8/Q8` + vision:** `11,314 MiB` idle VRAM (<1 GiB free) → image encoding overflows into GTT and collapses decode to **1.7 tok/s**.
* **96k `Q8/Q4` + vision (sweet spot):** `10,353 MiB` idle VRAM (~1.9 GiB free) → restores full **43.1 tok/s** text decode (`723 tok/s` `pp4096`) with working multimodal vision.

### Continuous Batching (`-np 4`, 4 × 24k Slots)
Because single-stream decode is memory-bandwidth bound, reading the 7.45 GB of weights once per step for 4 parallel queries scales total throughput nearly **3×**:
* **1× stream:** 35.4 tok/s decode (27.0 tok/s wall)
* **2× streams:** **65.2 tok/s** peak combined decode (39.0 tok/s wall; 32.6 tok/s/stream)
* **4× streams:** **104.8 tok/s** peak combined decode (**85.5 tok/s** end-to-end wall; 26.2 tok/s/stream)

---

## 5. GPU Board Power & Thermals

![RX 6700 XT GPU Board Power and Thermals](charts/04_gpu_board_power_and_thermals.png)

* **Dense 9B (`Qwen3.5-9B-Q6_K`):** Sustains **166–175 W** GPU board power and hits **104 °C** peak junction temp while saturating GDDR6 bandwidth.
* **3B-Active MoE (`Qwen4-35B-A3B`):** Draws only **61–71 W** GPU board power and stays **16–36 °C cooler** (**86–88 °C** peak junction on 100%-VRAM `UD-IQ1_M`/`UD-IQ1_S` at 46–48 tok/s, and **68–71 °C** on near-VRAM/hybrid quants)! *(See Limitations below regarding unmeasured CPU package power on hybrid runs.)*

---

## 6. Limitations & Threats to Validity

* **GPU board power only (no CPU/wall power):** `hwmon` measures only RX 6700 XT board power. On hybrid CPU-offloaded runs (`UD-IQ2_M`–`UD-Q4_K_M`), CPU power draw on the dual Xeon Gold 6126s is not captured and represents a substantial fraction of total wall-socket wattage.
* **Vulkan RADV only (no ROCm comparison yet):** All runs used Mesa RADV Vulkan (`--device /dev/dri`). Testing ROCm HIP (`HSA_OVERRIDE_GFX_VERSION=10.3.0`, `HSA_ENABLE_SDMA=1`) is planned next.
* **Exploratory vs. harness runs:** The hybrid optimization ladder (`6.2 → 22.2 tok/s`) and parallel batching numbers in `results/supplemental_runs.json` were recorded from standalone CLI/server runs prior to building the automated `bench_suite.py` harness.
* **OS NUMA auto-balancing:** `/proc/sys/kernel/numa_balancing` remained `1` during testing; setting it to `0` may slightly improve CPU-offloaded MoE throughput on dual-socket systems.

---

## 7. Reproducing & Ready-to-Run Docker Scripts

```text
6700xt-llm-benchmarks/
├── README.md                              # This hardware characterization report
├── LICENSE                                # MIT
├── charts/                                # 4 hardware/systems PNG charts
├── docker/
│   ├── run-qwen4-iq1m.sh                  # Fastest 100%-VRAM Qwen4 + DFlash (~48 tok/s, 71 W)
│   ├── run-qwen4-iq2xxs.sh                # Near-VRAM Qwen4 + DFlash (~22 tok/s, 67 W)
│   └── run-qwen35-9b.sh                   # Vision + 96k context + 4x batching Qwen3.5-9B
├── benchmarks/
│   ├── bench_suite.py                     # Automated microbench + 2Hz AMD DRM/hwmon sampler
│   ├── bench_parallel.py                  # 1x / 2x / 4x continuous batching benchmark
│   ├── sweep_qwen4.sh                     # Automated 7-quant Qwen4 sweep
│   └── generate_charts.py                 # Rebuilds all 4 charts from results/*.json
└── results/                               # Full raw telemetry JSONs
```

Regenerate all charts with zero host Python pollution:
```bash
uv run --with matplotlib --with numpy python3 benchmarks/generate_charts.py
```
