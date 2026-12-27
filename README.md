# Raw tok/s Lies: Reasoning Efficiency, VRAM Cliffs, and Effective Throughput on a 12 GB Radeon RX 6700 XT

> **TL;DR:** Optimizing local LLMs purely for raw `tok/s` leads you to smaller dense models (`Qwen3.5-9B` at ~43 tok/s). When measured by **time-to-correct-answer**, **effective answer tok/s**, and **Joules per passing task** across an 8-task objectively verified eval suite, **`Qwen4-35B-A3B` (`UD-IQ1_M` / `UD-IQ2_XXS` + DFlash at `reasoning_effort=low`)** beats `Qwen3.5-9B-Q6_K` by **2.6–4× effective throughput**, **higher accuracy (7/8–8/8 vs. 5/8)**, and **6–9× lower GPU energy per passing answer** — all on a 2021 consumer 12 GB AMD Radeon RX 6700 XT using containerized Vulkan `llama.cpp`.

---

## 1. Why Raw `tok/s` Is Misleading

Most local LLM benchmarks stop at raw token generation speed (`tg`). For modern reasoning models, raw `tok/s` hides the two things a human actually feels:

1. **Reasoning verbosity:** Emitting 4,096 thinking tokens at 43 tok/s still burns 95 seconds and produces zero final answer if the model hits its token cap.
2. **Correctness:** Fast wrong answers have zero utility.

To evaluate real-world usefulness alongside raw hardware throughput, this study reports two derived metrics:

$$\text{Effective Passed Answer tok/s} = \frac{\sum \text{Final-Answer Tokens (Passing Tasks only)}}{\sum \text{Total Wall-Clock Time (Prefill + Thinking + Answer, All Tasks)}}$$

$$\text{Thinking Overhead Ratio} = \frac{\sum \text{Thinking Tokens}}{\sum \text{Final-Answer Tokens}}$$

![Raw tok/s vs Effective Passed Answer tok/s](charts/01_raw_vs_effective_tps.png)

### Master Results Summary (8 Objectively Verified Tasks, 4,096 Token Cap)

| Model & Mode | Pass | Wall Time | Think Tok | Think:Ans | Raw tok/s | **Eff. Passed tok/s** | `pp4096` | Avg Power | Total Energy | **J / Pass** | Peak VRAM | Peak GTT |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4 UD-IQ1_M` (`low`)** | **7/8** | **174.6s** | 4,661 | 1.58× | **48.3** | **12.21** | **1,067** | 71.2 W | 12.2 kJ | **1,748** | 12,044 MiB | **1,564 MiB** |
| **`Qwen4 UD-IQ1_S` (`low`)** | **7/8** | **181.0s** | 5,532 | 2.51× | **46.1** | **12.16** | **1,100** | **67.2 W** | **12.0 kJ** | **1,720** | 11,046 MiB | **1,508 MiB** |
| **`Qwen4 UD-IQ2_XXS` (`low`)** | **8/8** | **308.1s** | 3,275 | 1.19× | 21.7 | **8.94** | 131 | 67.1 W | 21.2 kJ | **2,646** | 12,174 MiB | 2,450 MiB |
| `Qwen4 UD-IQ1_S` (`default`) | 5/8 | 246.9s | 7,754 | 2.61× | 46.8 | 6.03 | — | 67.3 W | 16.4 kJ | 3,281 | 11,050 MiB | 1,520 MiB |
| `Qwen4 UD-IQ2_XXS` (`default`) | 7/8 | 444.9s | 6,887 | 2.91× | 23.8 | 5.32 | — | 70.6 W | 31.4 kJ | 4,490 | 12,174 MiB | 2,441 MiB |
| `Qwen4 UD-IQ2_M` (`low`) | 7/8 | 621.3s | 3,375 | 1.09× | 12.9 | 3.91 | 55 | 65.4 W | 41.0 kJ | 5,861 | 12,181 MiB | 5,574 MiB |
| **`Qwen4 UD-IQ4_XS` (`low`)** | **8/8** | 631.7s | **1,545** | **0.66×** | 7.2\* | 3.72 | 49 | **61.4 W** | 39.0 kJ | 4,871 | 12,142 MiB | 10,696 MiB |
| `Qwen3.5-9B Q6_K` (`default`) | 5/8 | 454.8s | 18,015 | 13.02× | 43.1 | **3.04** | 723 | 174.7 W | 79.6 kJ | 15,928 | 10,468 MiB | 2,062 MiB |
| `Qwen3.5-9B Q6_K` (`off`) | 6/8 | 170.7s | 0 | 0.00× | 42.1 | 18.02 | — | 166.2 W | 29.8 kJ | 4,959 | 10,468 MiB | 2,050 MiB |

*\*See Section 3 for the `-ot` + `--fit on` Vulkan GTT interaction: without manual `-ot`, `UD-IQ4_XS` reaches **14.8–15.0 tok/s** via AVX-512 CPU repacking.*

---

## 2. Testbed & Measurement Protocol

All runs were collected on a single workstation with zero host dependency modifications (containerized `llama.cpp` over Vulkan RADV):

| Component | Specification |
| :--- | :--- |
| **Chassis / OS** | Dell Precision 7820 Tower · Ubuntu 26.04.1 LTS (Linux 7.0.0-44-generic) |
| **GPU** | Sapphire AMD Radeon RX 6700 XT (Navi 22, 12,272 MiB GDDR6, 384 GB/s peak, **~298 GB/s measured effective**) |
| **Baseline Desktop VRAM** | ~1.4 GiB (Sway Wayland compositor + desktop apps) → **~10.6 GiB usable VRAM** |
| **CPU** | Dual Intel Xeon Gold 6126 (24 cores / 48 threads, AVX-512, 2 NUMA nodes) |
| **System RAM** | 64 GiB DDR4 (**4 × 16 GiB DIMMs across 4 of 12 channels** — verified via `/sys/devices/system/edac/mc`) |
| **Storage** | 960 GB Enterprise SATA SSD (`VK0960GFDKK`) — used for Qwen 4 lazy engram lookups |
| **Runtime** | `ghcr.io/ggml-org/llama.cpp:full-vulkan` (`1.2.0-dev` b13719, commit `525dba565`, Mesa RADV 26.0.8) |
| **Qwen 4 Shared Assets** | Shared 10.73 GiB `engram-IQ4_NL` shard 2 (identical LFS OID `419b93856e79` across `UD-IQ1_S`..`UD-Q4_K_XL`) + 230 MiB `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` |

**Telemetry collection:** [`benchmarks/bench_suite.py`](benchmarks/bench_suite.py) samples AMD `sysfs`/`hwmon` sensors (`gpu_busy_percent`, `mem_info_vram_used`, `mem_info_gtt_used`, `power1_average`, edge/junction/memory temps) plus `/proc/stat` and `/proc/meminfo` at **2 Hz (every 0.5s)** during every prompt and microbenchmark. All raw JSON files (including complete reasoning & answer transcripts) are archived in [`results/`](results/).

---

## 3. Category A — The 12 GB VRAM / GTT Cliff (`Qwen4-35B-A3B`)

`Qwen4-35B-A3B` is a 35B MoE (~3B active parameters/token) paired with a ~20B n-gram "engram" table (10.73 GiB at `IQ4_NL`) and optional 230 MiB DFlash block-speculative draft head. Keeping the engram lazy-loaded on SSD (`--lazy-mode on`) lets the active core footprint scale smoothly from **9.08 GiB (`UD-IQ1_S`)** to **22.04 GiB (`UD-Q4_K_M`)**.

![The 12 GB RX 6700 XT VRAM and GTT Cliff](charts/02_gtt_cliff_prefill_decode.png)

### Key Observations

1. **The Razor-Sharp 10.6 GiB Boundary:**
   * **`UD-IQ1_S` (9.08 GiB)** and **`UD-IQ1_M` (10.08 GiB)** stay completely inside GDDR6 (`GTT ≈ 1.5 GiB` desktop baseline), delivering **1,067–1,100 tok/s** `pp4096` prefill and **46.1–48.3 tok/s** decode (peaking at **54.4 tok/s**).
   * Adding just **+0.98 GiB** to move to **`UD-IQ2_XXS` (11.06 GiB)** spills ~0.9 GiB into PCIe GTT (`2.45 GiB` total), cutting `pp4096` by **8×** (`1,067 → 131 tok/s`) and decode by **2.2×** (`48.3 → 21.7 tok/s`), while pushing accuracy from `7/8` to a **perfect `8/8`**.
2. **Upper Quants & Failure Modes:**
   * `UD-IQ3_XXS` (16.03 GiB, `7.5 GiB` GTT) ran `pp4096 = 50.0 tok/s`, `9.2–10.6 tok/s` decode, and passed 4/4 before task #5 exceeded the 360s request timeout.
   * `UD-Q4_K_M` (22.04 GiB, `13.6 GiB` GTT) dropped to `3.7 tok/s` on `pp64` and crashed with `HTTP 500` on `pp1024`.
3. **Important `llama.cpp` Vulkan Gotcha (`-ot` + `--fit on`):**
   * Passing an explicit `-ot per_layer_token_embd=CPU` alongside `--fit on` caused Vulkan RADV to over-allocate excess layers into PCIe GTT instead of `CPU_REPACK`, cutting `UD-IQ4_XS` from **14.8 tok/s** (clean `--fit on --load-mode none`) down to **7.2 tok/s**.
4. **Hybrid Optimization Progression (Pre-Sweep Tuning on `Qwen4-35B-A3B`):**

| Configuration | Load Time | Prompt Prefill | Decode Speed | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `UD-IQ4_XS` (`--load-mode mmap`) | 110s | 2.7 tok/s | **6.2 tok/s** | `mmap` disables AVX-512 CPU repacking |
| `UD-IQ4_XS` (`--load-mode none`) | 59s | 8.8 tok/s | **14.8 tok/s** | **2.4× speedup** from AVX-512 repacking |
| `UD-IQ4_XS` (repack + MTP draft) | 82s | 6.0 tok/s | **15.0 tok/s** | 75.4% MTP acceptance (`153/203`) |
| `UD-IQ2_XXS` (6 GiB MoE LRU + DFlash) | 42s | 68.6 tok/s | **16.2 tok/s** | PCIe cache-miss uploads cap Vulkan LRU |
| `UD-IQ2_XXS` (`--fit on` + repack + DFlash) | 24s | 98.3 tok/s | **19.5 tok/s** | 55% DFlash acceptance |
| `UD-IQ2_XXS` (`-ngl 99` + DFlash) | 74s | 92.0 tok/s | **22.2 tok/s** | Best 2-bit throughput |
| **`UD-IQ1_M` (all-VRAM + DFlash)** | **21s** | **1,067.5 tok/s** | **48.3 tok/s** | **Zero GTT spill — 7.8× over baseline** |

---

## 4. Category B — Precision vs. Thinking Length

One of the most striking patterns in the dataset is a **monotonic inverse relationship between quantization precision and thinking tokens** across `Qwen4-35B-A3B` (`effort=low`):

![Thinking Token Efficiency Across Quantizations](charts/03_quant_vs_thinking_tokens.png)

* **Lower-bit quants think longer to compensate for weight noise:** `UD-IQ1_S` spent **5,532 thinking tokens** (2.51× Think:Answer), `UD-IQ1_M` spent **4,661** (1.58×), `UD-IQ2_XXS` spent **3,275** (1.19×), and `UD-IQ4_XS` spent just **1,545** (**0.66×** — 3.6× fewer thinking tokens than 1-bit!).
* **Architecture matters even more than bit-width:** Even heavily quantized 1-bit `Qwen4` used **3.3–3.9× fewer thinking tokens** than near-lossless 6-bit `Qwen3.5-9B-Q6_K` (**18,015 thinking tokens**, 13.02× Think:Answer).
* **`reasoning_effort=low` acts as an anti-loop guardrail on low-bit quants:** On both `UD-IQ1_S` (7/8 vs. 5/8) and `UD-IQ2_XXS` (8/8 vs. 7/8), `effort=low` beat `default` on **both accuracy and wall-clock time** by preventing repetitive reasoning loops.

---

## 5. Category C — Power Draw & Energy per Correct Answer

Because `Qwen4-35B-A3B` only activates ~3B parameters per token (versus 9B dense parameters on `Qwen3.5-9B`), the RX 6700 XT draws **2.5× less board power** running Qwen 4 — even when Qwen 4 is generating tokens *faster*!

![Power Draw and Energy per Passing Task](charts/04_power_and_energy_per_pass.png)

* **`Qwen3.5-9B-Q6_K` (`default`):** **174.7 W avg** → **79.6 kJ** total (**15.93 kJ / passing task**).
* **`Qwen4 UD-IQ1_S` (`low`):** **67.2 W avg** → **12.0 kJ** total (**1.72 kJ / passing task** — **9.3× more energy-efficient** per correct answer).
* **`Qwen4 UD-IQ2_XXS` (`low`, 8/8 PASS):** **67.1 W avg** → **21.2 kJ** total (**2.65 kJ / passing task** — **6.0× more energy-efficient**).

---

## 6. Category D — Per-Task Breakdown, Vision Cliff & Continuous Batching

![Per-Task Pass/Fail Heatmap and Continuous Batching Scaling](charts/05_task_heatmap_and_batching.png)

### All-VRAM Vision & Context Scaling (`Qwen3.5-9B-Q6_K`)
With 10.6 GiB free VRAM on the RX 6700 XT (~298 GB/s effective bandwidth):
* **32k `Q8/Q8` (text only):** `8,556 MiB` VRAM → **41.1 tok/s** decode, **443 tok/s** prefill.
* **128k `Q8/Q8` + `mmproj-F16` (vision):** `11,314 MiB` idle VRAM → leaves <1 GiB headroom; image encoding spills into GTT and collapses decode to **1.7 tok/s**.
* **96k `Q8/Q4` + `mmproj-F16` (tuned sweet spot):** `10,353 MiB` idle VRAM → preserves full **43.1 tok/s** text decode + working vision (`723 tok/s` `pp4096`).

### Continuous Batching (`Qwen3.5-9B-Q6_K`, `-np 4`)
Reading the 7.45 GB of weights once per decode step across 4 parallel slots (`4 × 24k` context, `10,451 MiB` VRAM) scales total throughput nearly **3×**:
* **1× stream:** 35.4 tok/s decode (27.0 tok/s end-to-end wall)
* **2× streams:** **65.2 tok/s** peak combined decode (39.0 tok/s wall; 32.6 tok/s/stream)
* **4× streams:** **104.8 tok/s** peak combined decode (**85.5 tok/s** wall; 26.2 tok/s/stream)

---

## 7. Eval Suite Taxonomy & Example Prompts

Every task in [`benchmarks/bench_suite.py`](benchmarks/bench_suite.py) is graded automatically with zero subjective scoring (`seed=42`, `temperature=0.6`, `top_p=0.95`, `max_tokens=4096`):

| ID | Category | Verification Method | Example Prompt Summary |
| :--- | :--- | :--- | :--- |
| `logic_knights` | Deduction | Exact regex match (`Knave, Knave, Knight`) | 3-person Knights & Knaves puzzle with a unique solution. |
| `math_combo` | Combinatorics | Exact integer match (`126`) | Count 4-digit integers (`1000..9999`) with strictly increasing digits ($\binom{9}{4}$). |
| `sanity_overthink` | Efficiency | Exact integer match (`5`) | Classic $1.10 bat-and-ball trap — tests whether the model burns 500+ thinking tokens on elementary algebra. |
| `code_ttl_lru` | Coding | Live Python execution (7 unit tests) | Implement `TTLLRUCache(capacity)` where expired items (`expiry <= now`) must be purged *before* evicting live LRU keys. |
| `bugfix_window` | Debugging | Live Python execution (7 unit tests) | Fix two subtle bugs in `min_window_substring` (`missing = len(t)` vs `len(need)`, and off-by-one slice `s[left:right]`). |
| `strict_json` | Constraints | Exact `json.loads` equality (no fences) | Filter 5 servers by status, multi-key sort (`ram_gb` desc, `cpu` desc), return raw JSON only. |
| `sql_analytics` | SQL | Live `sqlite3` execution (9 test rows) | Single SQLite `SELECT` returning top completed-order spender per region with alphabetical tie-breaking. |
| `regex_parser` | Parsing | Live Python execution (6 unit tests) | Implement `parse_log_stats(log_text)` ignoring malformed lines and computing per-service count, 5xx errors, and nearest-rank p95 latency. |

<details>
<summary><strong>Click to expand exact prompt text for key tasks</strong></summary>

#### `logic_knights`
> Three people — Alice, Bob, and Carol — are each either a Knight (always tells the truth) or a Knave (always lies).
> Alice says: "Bob and Carol are both Knaves."
> Bob says: "Alice is a Knight."
> Carol says: "Bob is a Knave."
> Determine each person's type. End your final response with a line in exact format:
> `ANSWER: Alice=<Knight|Knave>, Bob=<Knight|Knave>, Carol=<Knight|Knave>`

#### `code_ttl_lru`
> Write a Python class `TTLLRUCache(capacity: int)` using only the Python standard library with:
> - `put(self, key, value, now: float, ttl: float)`: inserts or updates `key` with expiry `now + ttl` and marks it most-recently-used. If adding a new key exceeds `capacity`, first remove all expired entries (where `expiry <= now`); if still at capacity, evict the least-recently-used key.
> - `get(self, key, now: float)`: returns the value if `key` is present and `expiry > now` (and marks it most-recently-used); if expired, removes it and returns `None`; if absent, returns `None`.
> Provide the complete class inside a single `python` code block.

#### `sql_analytics`
> Given a SQLite table: `CREATE TABLE orders (id INT, customer TEXT, region TEXT, amount INT, status TEXT);`
> Write a single SQLite `SELECT` query that finds the single highest-spending customer in each `region` counting ONLY orders where `status = 'completed'`. Break ties in total spend by `customer` ascending (alphabetically). Return columns: `region`, `customer`, `total_spend`, ordered by `region` ascending. Put ONLY the SQL query inside a single `sql` code block.

</details>

---

## 8. Practical Recommendations for 12 GB RX 6700 XT Owners

* **Best Fast All-Rounder (100% VRAM, ~48 tok/s, 71W):** **`Qwen4-35B-A3B-UD-IQ1_M` + DFlash (`effort=low`)** — fits completely in 12 GB VRAM, 1,067 tok/s prefill, 7/8 accuracy, 1,748 J/pass.
* **Best Maximum Accuracy (8/8 PASS, ~22 tok/s, 67W):** **`Qwen4-35B-A3B-UD-IQ2_XXS` + DFlash (`effort=low`)** — 100% pass rate on the eval suite at 1/6th the energy of `Qwen3.5-9B`.
* **Best for Vision, Long Context (96k), or Parallel Batching (~105 tok/s):** **`Qwen3.5-9B-Q6_K` + `mmproj-F16`** (or `UD-Q4_K_XL` for ~50+ tok/s and up to ~192k–256k context), ideally with `thinking=off` for straightforward prompts.
* **Hardware Upgrade Math on This Chassis:**
  * A **24 GB VRAM GPU** (e.g., RX 7900 XTX / RTX 3090) keeps full 4-bit `Qwen4-35B-A3B-UD-IQ4_XS` (19.1 GiB) 100% in VRAM — combining `UD-IQ4_XS`'s tiny 0.66× thinking overhead with all-VRAM 50–90+ tok/s speed.
  * Populating the T7820's remaining **8 DDR4 channels** (4 → 12 DIMMs) roughly triples CPU-offload bandwidth for hybrid MoE workloads.

---

## 9. Reproducing These Benchmarks

```text
6700xt-llm-benchmarks/
├── README.md                              # This report
├── charts/                                # High-DPI PNG charts rendered from results/*.json
│   ├── 01_raw_vs_effective_tps.png
│   ├── 02_gtt_cliff_prefill_decode.png
│   ├── 03_quant_vs_thinking_tokens.png
│   ├── 04_power_and_energy_per_pass.png
│   └── 05_task_heatmap_and_batching.png
├── benchmarks/
│   ├── bench_suite.py                     # 8-task eval + pp/tg microbench + 2Hz AMD sysfs/hwmon telemetry
│   ├── bench_parallel.py                  # 1x / 2x / 4x continuous batching throughput harness
│   ├── sweep_qwen4.sh                     # Automated 7-quant Qwen4 sweep (hardlinks shared engram shard 2)
│   └── generate_charts.py                 # Rebuilds all 5 PNG charts directly from results/*.json
├── docker/
│   ├── run-qwen4-iq1m.sh                  # Fastest 100%-VRAM Qwen4 + DFlash server (~48 tok/s)
│   ├── run-qwen4-iq2xxs.sh                # 8/8 accuracy Qwen4 + DFlash server (~22 tok/s)
│   └── run-qwen35-9b.sh                   # Vision + 96k context + 4x parallel Qwen3.5-9B server
└── results/                               # Full raw JSON outputs + transcripts for every run
```

Regenerate all charts locally with zero host Python dependencies:
```bash
uv run --with matplotlib --with numpy python3 benchmarks/generate_charts.py
```
