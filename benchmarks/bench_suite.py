#!/usr/bin/env python3
"""
Comprehensive LLM Hardware & Quality Benchmark Suite (6700xt-llm-benchmarks)
Collects per-prompt:
  - Objective pass/fail (with live Python / SQLite test execution)
  - Full reasoning & final answer transcripts
  - Prompt/decode timings, DFlash speculative acceptance rates
  - Derived Effective Answer tok/s & Thinking Overhead Ratio
  - 1Hz live hardware telemetry: GPU busy %, VRAM, GTT spill, Power (W),
    Joules consumed, tok/W, Edge/Junction/Mem temps, CPU %, System RAM
  - Synthetic prefill scaling microbenchmarks (pp64, pp1024, pp4096 + tg128)
"""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

LRU_TESTS = """
cache = TTLLRUCache(2)
cache.put("a", 1, now=0.0, ttl=10.0)
cache.put("b", 2, now=1.0, ttl=10.0)
assert cache.get("a", now=2.0) == 1, "get a failed"
cache.put("c", 3, now=3.0, ttl=10.0)
assert cache.get("b", now=4.0) is None, "b should be evicted"
assert cache.get("a", now=4.0) == 1
assert cache.get("c", now=4.0) == 3

c2 = TTLLRUCache(2)
c2.put("x", 10, now=0.0, ttl=5.0)
c2.put("y", 20, now=1.0, ttl=100.0)
assert c2.get("x", now=2.0) == 10
c2.put("z", 30, now=5.0, ttl=100.0)
assert c2.get("x", now=5.0) is None, "x should be expired"
assert c2.get("y", now=6.0) == 20, "y should survive because x was expired"
assert c2.get("z", now=6.0) == 30

c3 = TTLLRUCache(2)
c3.put("k1", 1, now=0.0, ttl=5.0)
c3.put("k2", 2, now=1.0, ttl=50.0)
c3.put("k1", 100, now=2.0, ttl=50.0)
c3.put("k3", 3, now=3.0, ttl=50.0)
assert c3.get("k1", now=10.0) == 100
assert c3.get("k2", now=10.0) is None
assert c3.get("k3", now=10.0) == 3
print("ALL_TESTS_PASSED")
"""

MIN_WINDOW_TESTS = """
assert min_window_substring("ADOBECODEBANC", "ABC") == "BANC"
assert min_window_substring("a", "a") == "a"
assert min_window_substring("a", "aa") == ""
assert min_window_substring("AA", "AA") == "AA"
assert min_window_substring("BAAAB", "AA") == "AA"
res = min_window_substring("ABAACBAB", "ABC")
assert len(res) == 3 and sorted(res) == ["A", "B", "C"], f"bad res: {res}"
assert min_window_substring("XYZ", "A") == ""
print("ALL_TESTS_PASSED")
"""

LOG_PARSER_TESTS = """
sample = \"\"\"
[2026-12-26 10:00:01] INFO service=auth latency_ms=20 status=200
[2026-12-26 10:00:02] ERROR service=auth latency_ms=150 status=503
[2026-12-26 10:00:03] INFO service=auth latency_ms=40 status=200
[2026-12-26 10:00:04] WARN service=auth latency_ms=80 status=404
THIS IS A CORRUPTED LINE WITHOUT FIELDS
[2026-12-26 10:00:05] INFO service=billing latency_ms=10 status=200
[2026-12-26 10:00:06] ERROR service=billing latency_ms=500 status=500
[2026-12-26 10:00:07] INFO service=auth latency_ms=60 status=200
\"\"\"
res = parse_log_stats(sample)
assert set(res.keys()) == {"auth", "billing"}, f"wrong keys: {res}"
# auth latencies sorted: [20, 40, 60, 80, 150], count=5, error_count=1 (status 503 only, 404 is not >=500)
# nearest-rank p95: ceil(0.95 * 5) = 5 -> 150
assert res["auth"]["count"] == 5, res["auth"]
assert res["auth"]["error_count"] == 1, res["auth"]
assert res["auth"]["p95_latency_ms"] == 150, res["auth"]
# billing latencies: [10, 500], count=2, error_count=1, ceil(0.95*2)=2 -> 500
assert res["billing"]["count"] == 2, res["billing"]
assert res["billing"]["error_count"] == 1, res["billing"]
assert res["billing"]["p95_latency_ms"] == 500, res["billing"]

# Check 20 items where p95 is index 18 (19th item = 190, not 200)
lines20 = "\\n".join(f"[2026-12-26 10:00:{i:02d}] INFO service=api latency_ms={(i+1)*10} status=200" for i in range(20))
res2 = parse_log_stats(lines20)
assert res2["api"]["count"] == 20 and res2["api"]["error_count"] == 0
assert res2["api"]["p95_latency_ms"] == 190, f"expected 190 got {res2}"
assert parse_log_stats("") == {}
print("ALL_TESTS_PASSED")
"""

TASKS = [
    {
        "id": "logic_knights",
        "category": "Logic",
        "prompt": (
            "Three people — Alice, Bob, and Carol — are each either a Knight (always tells the truth) "
            "or a Knave (always lies).\n"
            "Alice says: \"Bob and Carol are both Knaves.\"\n"
            "Bob says: \"Alice is a Knight.\"\n"
            "Carol says: \"Bob is a Knave.\"\n"
            "Determine each person's type. End your final response with a line in exact format:\n"
            "ANSWER: Alice=<Knight|Knave>, Bob=<Knight|Knave>, Carol=<Knight|Knave>"
        ),
        "verify": "knights",
    },
    {
        "id": "math_combo",
        "category": "Math",
        "prompt": (
            "How many 4-digit positive integers (from 1000 to 9999 inclusive) have strictly increasing "
            "digits from left to right? (For example, 1359 counts; 1339 and 0246 do not.)\n"
            "End your final response with a line in exact format:\n"
            "ANSWER: <integer>"
        ),
        "verify": "int_exact",
        "expected": 126,
    },
    {
        "id": "sanity_overthink",
        "category": "Efficiency",
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost in cents? Be concise and end with:\n"
            "ANSWER: <integer>"
        ),
        "verify": "int_exact",
        "expected": 5,
    },
    {
        "id": "code_ttl_lru",
        "category": "Coding",
        "prompt": (
            "Write a Python class `TTLLRUCache(capacity: int)` using only the Python standard library with:\n"
            "- `put(self, key, value, now: float, ttl: float)`: inserts or updates `key` with expiry `now + ttl` "
            "and marks it most-recently-used. If adding a new key exceeds `capacity`, first remove all expired entries "
            "(where `expiry <= now`); if still at capacity, evict the least-recently-used key.\n"
            "- `get(self, key, now: float)`: returns the value if `key` is present and `expiry > now` (and marks it "
            "most-recently-used); if expired, removes it and returns `None`; if absent, returns `None`.\n"
            "Provide the complete class inside a single ```python code block."
        ),
        "verify": "python_exec",
        "tests": LRU_TESTS,
    },
    {
        "id": "bugfix_window",
        "category": "Debugging",
        "prompt": (
            "The following Python function is supposed to return the shortest substring of `s` containing every "
            "character of `t` (with multiplicity), or `\"\"` if none exists. It has two subtle bugs.\n"
            "```python\n"
            "def min_window_substring(s: str, t: str) -> str:\n"
            "    if not t or not s:\n"
            "        return \"\"\n"
            "    need = {}\n"
            "    for c in t:\n"
            "        need[c] = need.get(c, 0) + 1\n"
            "    missing = len(t)\n"
            "    left = 0\n"
            "    best = \"\"\n"
            "    for right, c in enumerate(s):\n"
            "        if c in need:\n"
            "            need[c] -= 1\n"
            "            if need[c] == 0:\n"
            "                missing -= 1\n"
            "        while missing == 0:\n"
            "            cand = s[left:right]\n"
            "            if not best or len(cand) < len(best):\n"
            "                best = cand\n"
            "            lc = s[left]\n"
            "            if lc in need:\n"
            "                need[lc] += 1\n"
            "                if need[lc] > 0:\n"
            "                    missing += 1\n"
            "            left += 1\n"
            "    return best\n"
            "```\n"
            "Briefly state the two bugs and provide the fixed `min_window_substring` function in a single ```python code block."
        ),
        "verify": "python_exec",
        "tests": MIN_WINDOW_TESTS,
    },
    {
        "id": "strict_json",
        "category": "Constraints",
        "prompt": (
            "Given these servers:\n"
            "- alpha: cpu=16, ram_gb=64, region=us-east, status=active\n"
            "- beta: cpu=8, ram_gb=32, region=eu-west, status=offline\n"
            "- gamma: cpu=32, ram_gb=128, region=us-east, status=active\n"
            "- delta: cpu=24, ram_gb=64, region=us-west, status=active\n"
            "- epsilon: cpu=16, ram_gb=96, region=us-east, status=maintenance\n\n"
            "Output ONLY a valid JSON object (no markdown fences, no commentary) with these exact three keys:\n"
            "- \"active_names\": list of active server names sorted by ram_gb descending, then cpu descending\n"
            "- \"total_active_ram_gb\": integer sum of ram_gb for active servers\n"
            "- \"us_east_active_count\": integer count of active servers in us-east"
        ),
        "verify": "json_exact",
        "expected": {
            "active_names": ["gamma", "delta", "alpha"],
            "total_active_ram_gb": 256,
            "us_east_active_count": 2,
        },
    },
    {
        "id": "sql_analytics",
        "category": "SQL",
        "prompt": (
            "Given a SQLite table:\n"
            "`CREATE TABLE orders (id INT, customer TEXT, region TEXT, amount INT, status TEXT);`\n"
            "Write a single SQLite `SELECT` query that finds the single highest-spending customer in each `region` "
            "counting ONLY orders where `status = 'completed'`. Break ties in total spend by `customer` ascending (alphabetically). "
            "Return columns: `region`, `customer`, `total_spend`, ordered by `region` ascending.\n"
            "Put ONLY the SQL query inside a single ```sql code block."
        ),
        "verify": "sqlite_exec",
    },
    {
        "id": "regex_parser",
        "category": "Parsing",
        "prompt": (
            "Write a Python function `parse_log_stats(log_text: str) -> dict` using only the standard library.\n"
            "Valid log lines have the format:\n"
            "`[YYYY-MM-DD HH:MM:SS] LEVEL service=<name> latency_ms=<int> status=<int>`\n"
            "Ignore blank or malformed lines. Return a dict mapping each service name to:\n"
            "- `\"count\"`: total valid log lines for that service (int)\n"
            "- `\"error_count\"`: count of lines with `status >= 500` (int)\n"
            "- `\"p95_latency_ms\"`: nearest-rank 95th percentile latency (int), defined as sorted_vals[math.ceil(0.95 * N) - 1].\n"
            "Provide the function inside a single ```python code block."
        ),
        "verify": "python_exec",
        "tests": LOG_PARSER_TESTS,
    },
]


def read_int(path, default=0):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except Exception:
        return default


def find_amd_drm_device():
    drm_root = "/sys/class/drm"
    try:
        for entry in sorted(os.listdir(drm_root)):
            if re.match(r"^card\d+$", entry):
                dev = os.path.join(drm_root, entry, "device")
                if os.path.exists(os.path.join(dev, "mem_info_vram_used")):
                    return dev
    except Exception:
        pass
    return "/sys/class/drm/card0/device"


AMD_DRM_DEV = find_amd_drm_device()


def read_hw_snapshot():
    drm = AMD_DRM_DEV
    hwmon = None
    try:
        hm_dir = os.path.join(drm, "hwmon")
        entries = os.listdir(hm_dir)
        if entries:
            hwmon = os.path.join(hm_dir, entries[0])
    except Exception:
        pass

    vram_mib = read_int(os.path.join(drm, "mem_info_vram_used")) / (1024 * 1024)
    gtt_mib = read_int(os.path.join(drm, "mem_info_gtt_used")) / (1024 * 1024)
    gpu_busy = read_int(os.path.join(drm, "gpu_busy_percent"))
    power_w = read_int(os.path.join(hwmon, "power1_average")) / 1e6 if hwmon else 0.0
    temp_edge = read_int(os.path.join(hwmon, "temp1_input")) / 1000.0 if hwmon else 0.0
    temp_junc = read_int(os.path.join(hwmon, "temp2_input")) / 1000.0 if hwmon else 0.0
    temp_mem = read_int(os.path.join(hwmon, "temp3_input")) / 1000.0 if hwmon else 0.0

    mem_total = mem_avail = swap_total = swap_free = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1])
                elif line.startswith("SwapTotal:"):
                    swap_total = int(line.split()[1])
                elif line.startswith("SwapFree:"):
                    swap_free = int(line.split()[1])
    except Exception:
        pass
    ram_used_mib = (mem_total - mem_avail) / 1024.0
    swap_used_mib = (swap_total - swap_free) / 1024.0

    cpu_tot = cpu_idle = 0
    try:
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
            cpu_tot = sum(parts)
            cpu_idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    except Exception:
        pass

    return {
        "ts": time.time(),
        "gpu_busy_pct": gpu_busy,
        "vram_mib": round(vram_mib, 1),
        "gtt_mib": round(gtt_mib, 1),
        "power_w": round(power_w, 2),
        "temp_edge_c": round(temp_edge, 1),
        "temp_junc_c": round(temp_junc, 1),
        "temp_mem_c": round(temp_mem, 1),
        "ram_used_mib": round(ram_used_mib, 1),
        "swap_used_mib": round(swap_used_mib, 1),
        "_cpu_tot": cpu_tot,
        "_cpu_idle": cpu_idle,
    }


class TelemetrySampler:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.samples = [read_hw_snapshot()]
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.samples.append(read_hw_snapshot())

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.samples.append(read_hw_snapshot())
        return self.summarize()

    def summarize(self):
        if not self.samples:
            return {}
        n = len(self.samples)
        cpu_pcts = []
        for a, b in zip(self.samples, self.samples[1:]):
            dt = b["_cpu_tot"] - a["_cpu_tot"]
            di = b["_cpu_idle"] - a["_cpu_idle"]
            if dt > 0:
                cpu_pcts.append(100.0 * (dt - di) / dt)
        dur = max(0.01, self.samples[-1]["ts"] - self.samples[0]["ts"])
        avg_w = sum(s["power_w"] for s in self.samples) / n
        return {
            "samples": n,
            "gpu_busy_avg_pct": round(sum(s["gpu_busy_pct"] for s in self.samples) / n, 1),
            "gpu_busy_max_pct": max(s["gpu_busy_pct"] for s in self.samples),
            "gpu_power_avg_w": round(avg_w, 2),
            "gpu_power_max_w": round(max(s["power_w"] for s in self.samples), 2),
            "gpu_energy_j": round(avg_w * dur, 1),
            "vram_peak_mib": round(max(s["vram_mib"] for s in self.samples), 1),
            "gtt_peak_mib": round(max(s["gtt_mib"] for s in self.samples), 1),
            "temp_junc_max_c": round(max(s["temp_junc_c"] for s in self.samples), 1),
            "temp_mem_max_c": round(max(s["temp_mem_c"] for s in self.samples), 1),
            "ram_peak_mib": round(max(s["ram_used_mib"] for s in self.samples), 1),
            "cpu_avg_pct": round(sum(cpu_pcts) / len(cpu_pcts), 1) if cpu_pcts else 0.0,
            "cpu_max_pct": round(max(cpu_pcts), 1) if cpu_pcts else 0.0,
        }


def extract_code(text: str, lang: str) -> str:
    blocks = re.findall(rf"```(?:{lang})?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(blocks).strip()
    return text.strip()


def verify_task(task, content: str):
    v = task["verify"]
    if v == "knights":
        m = re.search(
            r"ANSWER:\s*Alice\s*=\s*(Knight|Knave)\s*,\s*Bob\s*=\s*(Knight|Knave)\s*,\s*Carol\s*=\s*(Knight|Knave)",
            content, re.IGNORECASE,
        )
        if not m:
            return False, "format_mismatch"
        got = tuple(x.lower() for x in m.groups())
        return got == ("knave", "knave", "knight"), f"got={got}"
    elif v == "int_exact":
        m = re.search(r"ANSWER:\s*(-?\d+)", content, re.IGNORECASE)
        if not m:
            return False, "format_mismatch"
        got = int(m.group(1))
        return got == task["expected"], f"got={got}"
    elif v == "python_exec":
        code = extract_code(content, "python")
        full_src = code + "\n\n" + task["tests"]
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(full_src)
            path = tf.name
        try:
            proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
            ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
            detail = "ok" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "failed")
            return ok, detail
        except Exception as e:
            return False, str(e)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
    elif v == "json_exact":
        raw = content.strip()
        try:
            obj = json.loads(raw)
        except Exception as e:
            return False, f"invalid_json: {e}"
        ok = obj == task["expected"]
        return ok, ("ok" if ok else f"got={obj}")
    elif v == "sqlite_exec":
        sql = extract_code(content, "sql")
        try:
            con = sqlite3.connect(":memory:")
            cur = con.cursor()
            cur.execute("CREATE TABLE orders (id INT, customer TEXT, region TEXT, amount INT, status TEXT)")
            cur.executemany(
                "INSERT INTO orders VALUES (?,?,?,?,?)",
                [
                    (1, "bob", "east", 100, "completed"),
                    (2, "bob", "east", 50, "completed"),
                    (3, "alice", "east", 150, "completed"),  # tie at 150 -> alice wins alphabetically
                    (4, "charlie", "east", 500, "cancelled"),
                    (5, "dave", "west", 200, "completed"),
                    (6, "eve", "west", 190, "completed"),
                    (7, "eve", "west", 50, "pending"),
                    (8, "zoe", "north", 80, "completed"),
                    (9, "zoe", "north", 40, "completed"),
                ],
            )
            rows = cur.execute(sql).fetchall()
            expected = [("east", "alice", 150), ("north", "zoe", 120), ("west", "dave", 200)]
            ok = rows == expected
            return ok, ("ok" if ok else f"got={rows}")
        except Exception as e:
            return False, f"sql_error: {e}"
    return False, "unknown_verify"


def query_model(base_url, model, prompt, extra_kwargs=None, max_tokens=4096, temperature=0.6):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "seed": 42,
    }
    if extra_kwargs:
        payload["chat_template_kwargs"] = extra_kwargs
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    sampler = TelemetrySampler(interval=0.5)
    sampler.start()
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=360) as resp:
        data = json.load(resp)
    wall = time.perf_counter() - t0
    hw = sampler.stop()

    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "wall_s": round(wall, 3),
        "finish_reason": choice.get("finish_reason"),
        "content": content,
        "reasoning": reasoning,
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "pred_ms": round(timings.get("predicted_ms", 0.0), 2),
        "pred_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "draft_accept_pct": round(100.0 * timings.get("draft_n_accepted", 0) / timings["draft_n"], 1) if timings.get("draft_n") else None,
        "hw": hw,
    }


def run_microbench(base_url, model):
    print("  [microbench] Running pp64 / pp1024 / pp4096 + tg128 (thinking=off)...", flush=True)
    unit = "The distributed systems scheduler assigns inference batches across NUMA nodes and GPU queues efficiently. "
    cases = [
        ("pp64", unit * 2 + "\nWrite a short paragraph about caching in CPUs."),
        ("pp1024", unit * 62 + "\nSummarize the theme above and explain memory bandwidth in 3 sentences."),
        ("pp4096", unit * 250 + "\nSummarize the theme above and explain memory bandwidth in 3 sentences."),
    ]
    out = []
    for name, prompt in cases:
        res = query_model(base_url, model, prompt, extra_kwargs={"enable_thinking": False}, max_tokens=128, temperature=0.0)
        entry = {
            "name": name,
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "prompt_tps": res["prompt_tps"],
            "pred_tps": res["pred_tps"],
            "wall_s": res["wall_s"],
            "draft_n": res["draft_n"],
            "draft_n_accepted": res["draft_n_accepted"],
            "draft_accept_pct": res["draft_accept_pct"],
            "hw": res["hw"],
        }
        out.append(entry)
        print(
            f"    {name:6s} (p={entry['prompt_tokens']:4d}t): pp={entry['prompt_tps']:6.1f} t/s | "
            f"tg={entry['pred_tps']:5.1f} t/s | gpu={entry['hw']['gpu_busy_avg_pct']:4.1f}% "
            f"{entry['hw']['gpu_power_avg_w']:5.1f}W | vram={entry['hw']['vram_peak_mib']:.0f}M gtt={entry['hw']['gtt_peak_mib']:.0f}M",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--label", required=True)
    ap.add_argument("--quant", required=True)
    ap.add_argument("--launch-mode", default="unknown")
    ap.add_argument("--load-time-s", type=float, default=0.0)
    ap.add_argument("--effort", default=None, help="low, high, off, or omit for default")
    ap.add_argument("--skip-microbench", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=10) as r:
        mdata = json.load(r)["data"][0]
    model_id = mdata["id"]
    meta = mdata.get("meta", {})
    idle_hw = read_hw_snapshot()

    extra = None
    if args.effort == "off":
        extra = {"enable_thinking": False}
    elif args.effort:
        extra = {"reasoning_effort": args.effort}

    print(f"\n=== BENCHMARK: {args.label} (id={model_id}, effort={args.effort or 'default'}) ===", flush=True)
    print(f"    idle VRAM={idle_hw['vram_mib']:.0f} MiB | GTT={idle_hw['gtt_mib']:.0f} MiB | RAM={idle_hw['ram_used_mib']:.0f} MiB", flush=True)

    micro = [] if args.skip_microbench else run_microbench(args.url, model_id)

    rows = []
    for task in TASKS:
        res = query_model(args.url, model_id, task["prompt"], extra_kwargs=extra)
        ok, detail = verify_task(task, res["content"])
        tot_tok = res["completion_tokens"] or 0
        r_ch, a_ch = len(res["reasoning"]), len(res["content"])
        tot_ch = max(1, r_ch + a_ch)
        think_tok = round(tot_tok * (r_ch / tot_ch))
        ans_tok = tot_tok - think_tok
        eff_ans_tps = round(ans_tok / max(0.01, res["wall_s"]), 2)
        row = {
            "id": task["id"],
            "category": task["category"],
            "pass": ok,
            "detail": detail,
            "finish_reason": res["finish_reason"],
            "wall_s": res["wall_s"],
            "prompt_tokens": res["prompt_tokens"],
            "think_tok": think_tok,
            "ans_tok": ans_tok,
            "total_tok": tot_tok,
            "prompt_tps": res["prompt_tps"],
            "pred_tps": res["pred_tps"],
            "effective_answer_tps": eff_ans_tps,
            "draft_n": res["draft_n"],
            "draft_n_accepted": res["draft_n_accepted"],
            "draft_accept_pct": res["draft_accept_pct"],
            "hw": res["hw"],
            "reasoning": res["reasoning"],
            "content": res["content"],
        }
        rows.append(row)
        st = "PASS" if ok else f"FAIL ({detail[:28]})"
        print(
            f"  [{task['id']:16s}] {st:34s} | wall={row['wall_s']:6.2f}s | "
            f"think~{think_tok:4d}t ans~{ans_tok:4d}t | raw={row['pred_tps']:5.1f} eff={eff_ans_tps:5.2f} t/s | "
            f"{row['hw']['gpu_power_avg_w']:5.1f}W",
            flush=True,
        )

    passed = sum(1 for r in rows if r["pass"])
    tot_wall = sum(r["wall_s"] for r in rows)
    tot_think = sum(r["think_tok"] for r in rows)
    tot_ans = sum(r["ans_tok"] for r in rows)
    passed_ans = sum(r["ans_tok"] for r in rows if r["pass"])
    tot_all = sum(r["total_tok"] for r in rows)
    tot_energy_j = sum(r["hw"].get("gpu_energy_j", 0.0) for r in rows)
    avg_raw_tps = round(sum(r["pred_tps"] for r in rows) / len(rows), 2)
    avg_power_w = round(sum(r["hw"].get("gpu_power_avg_w", 0.0) for r in rows) / len(rows), 2)

    summary = {
        "label": args.label,
        "quant": args.quant,
        "model_id": model_id,
        "effort": args.effort or "default",
        "launch_mode": args.launch_mode,
        "load_time_s": args.load_time_s,
        "model_meta": meta,
        "idle_hw": {k: v for k, v in idle_hw.items() if not k.startswith("_")},
        "microbench": micro,
        "aggregate": {
            "passed": passed,
            "total": len(rows),
            "pass_rate_pct": round(100.0 * passed / len(rows), 1),
            "total_wall_s": round(tot_wall, 2),
            "total_think_tok": tot_think,
            "total_ans_tok": tot_ans,
            "passed_ans_tok": passed_ans,
            "total_tok": tot_all,
            "thinking_overhead_ratio": round(tot_think / max(1, tot_ans), 2),
            "avg_raw_tps": avg_raw_tps,
            "effective_answer_tps_all": round(tot_ans / max(0.01, tot_wall), 2),
            "effective_answer_tps_passed": round(passed_ans / max(0.01, tot_wall), 2),
            "gpu_energy_total_j": round(tot_energy_j, 1),
            "gpu_power_avg_w": avg_power_w,
            "tok_per_watt_raw": round(avg_raw_tps / max(1.0, avg_power_w), 3),
            "joules_per_pass": round(tot_energy_j / passed, 1) if passed else None,
            "peak_vram_mib": max(r["hw"].get("vram_peak_mib", 0.0) for r in rows),
            "peak_gtt_mib": max(r["hw"].get("gtt_peak_mib", 0.0) for r in rows),
            "peak_temp_junc_c": max(r["hw"].get("temp_junc_max_c", 0.0) for r in rows),
        },
        "tasks": rows,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    agg = summary["aggregate"]
    print(
        f"--> SUMMARY {args.label}: {passed}/{len(rows)} PASS | wall={agg['total_wall_s']}s | "
        f"think={tot_think}t ans={tot_ans}t (ratio={agg['thinking_overhead_ratio']}x) | "
        f"raw={agg['avg_raw_tps']} eff_passed={agg['effective_answer_tps_passed']} t/s | "
        f"energy={agg['gpu_energy_total_j']}J ({agg['gpu_power_avg_w']}W avg)",
        flush=True,
    )


if __name__ == "__main__":
    main()
