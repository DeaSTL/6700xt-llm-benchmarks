#!/usr/bin/env python3
"""
Generate pure hardware & systems PNG charts for 6700xt-llm-benchmarks.
Run via: uv run --with matplotlib --with numpy python3 benchmarks/generate_charts.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "text.color": "#0f172a",
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "axes.titlesize": 12.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#e2e8f0",
    "legend.fontsize": 9.0,
})

C_INDIGO = "#4f46e5"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_ROSE = "#e11d48"
C_EMERALD = "#059669"
C_SKY = "#0284c7"

SHARD1_GIB = {
    "UD-IQ1_S": 9.08,
    "UD-IQ1_M": 10.08,
    "UD-IQ2_XXS": 11.06,
    "UD-IQ2_M": 14.06,
    "UD-IQ3_XXS": 16.03,
    "UD-IQ4_XS": 19.11,
    "UD-Q4_K_M": 22.04,
}


def load_all():
    runs = {}
    for p in sorted(RESULTS.glob("*.json")):
        if p.name == "supplemental_runs.json":
            continue
        runs[p.name] = json.loads(p.read_text())
    supp = json.loads((RESULTS / "supplemental_runs.json").read_text())
    return runs, supp


def chart_01_gtt_cliff(runs, supp):
    extra_map = {e["quant"]: e for e in supp["qwen4_gtt_cliff_extra"]}
    json_map = {
        "UD-IQ1_S": runs.get("qwen4_ud_iq1_s_low.json"),
        "UD-IQ1_M": runs.get("qwen4_ud_iq1_m_low.json"),
        "UD-IQ2_XXS": runs.get("qwen4_ud_iq2_xxs_low.json"),
        "UD-IQ2_M": runs.get("qwen4_ud_iq2_m_low.json"),
        "UD-IQ4_XS": runs.get("qwen4_ud_iq4_xs_low.json"),
    }
    quants = ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_M", "UD-IQ3_XXS", "UD-IQ4_XS", "UD-Q4_K_M"]
    sizes = [SHARD1_GIB[q] for q in quants]
    gtts, decodes, pp4ks = [], [], []
    for q in quants:
        if q in json_map and json_map[q]:
            d = json_map[q]
            gtts.append(d["aggregate"]["peak_gtt_mib"] / 1024.0)
            decodes.append(d["aggregate"]["avg_raw_tps"])
            mb = {m["name"]: m for m in d.get("microbench", [])}
            pp4ks.append(mb["pp4096"]["prompt_tps"] if "pp4096" in mb else np.nan)
        else:
            e = extra_map[q]
            gtts.append(e["peak_gtt_mib"] / 1024.0)
            decodes.append(e["decode_tps"])
            pp4ks.append(e["pp4096_tps"] if e["pp4096_tps"] is not None else np.nan)

    x = np.arange(len(quants))
    xlabels = [f"{q}\n({s:.1f} GiB)" for q, s in zip(quants, sizes)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.25]})

    bar_colors = [C_EMERALD if g < 2.0 else (C_AMBER if g < 3.0 else C_ROSE) for g in gtts]
    bars = ax1.bar(x, gtts, width=0.56, color=bar_colors, alpha=0.9)
    for rect, g in zip(bars, gtts):
        ax1.text(rect.get_x() + rect.get_width() / 2, g + 0.35, f"{g:.1f} GiB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.axhline(1.5, color="#64748b", linestyle=":", linewidth=1.1, label="Idle Desktop GTT Baseline (~1.5 GiB)")
    ax1.axvline(1.5, color=C_ROSE, linestyle="--", linewidth=1.3, alpha=0.75)
    ax1.text(1.58, 12.2, "12 GB VRAM Cliff\n(10.6 GiB usable)", color=C_ROSE, fontsize=9, fontweight="bold", va="top")
    ax1.set_ylabel("Peak GTT Spill (GiB)")
    ax1.set_ylim(0, 15.8)
    ax1.set_title("The 12 GB RX 6700 XT VRAM / GTT Cliff Across Qwen4-35B-A3B Quantizations")
    ax1.legend(loc="upper left")
    ax1.grid(axis="x", visible=False)

    ax2_r = ax2.twinx()
    l1 = ax2.plot(x, decodes, marker="o", linewidth=2.5, markersize=8, color=C_INDIGO, label="Decode Speed (tok/s, left axis)")
    for xi, yi in zip(x, decodes):
        note = f"{yi:.1f}" if xi != 6 else f"{yi:.1f} (500 err)"
        if xi in (0, 1):
            ax2.text(xi, yi - 3.2, note, ha="center", va="top", fontsize=8.8, fontweight="bold", color=C_INDIGO)
        else:
            ax2.text(xi, yi + 2.4, note, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_INDIGO)

    valid_pp = [(xi, pi) for xi, pi in zip(x, pp4ks) if not np.isnan(pi)]
    l2 = ax2_r.plot([p[0] for p in valid_pp], [p[1] for p in valid_pp], marker="s", linewidth=2.2, markersize=7, linestyle="--", color=C_TEAL, label="pp4096 Prefill Speed (tok/s, right axis)")
    for xi, pi in valid_pp:
        if xi == 2:
            ax2_r.text(xi + 0.14, pi - 55, f"{pi:.0f}", ha="left", va="top", fontsize=8.5, color=C_TEAL, fontweight="bold")
        elif xi >= 3:
            ax2_r.text(xi, pi - 42, f"{pi:.0f}", ha="center", va="top", fontsize=8.5, color=C_TEAL, fontweight="bold")
        else:
            ax2_r.text(xi, pi + 45, f"{pi:.0f}", ha="center", va="bottom", fontsize=8.5, color=C_TEAL, fontweight="bold")

    ax2.axvline(1.5, color=C_ROSE, linestyle="--", linewidth=1.3, alpha=0.75)
    ax2.set_ylabel("Decode Speed (tok/s)", color=C_INDIGO)
    ax2.set_ylim(0, 62)
    ax2_r.set_ylabel("pp4096 Prompt Prefill (tok/s)", color=C_TEAL)
    ax2_r.set_ylim(-60, 1280)
    ax2_r.grid(False)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)

    ax2.annotate(
        "Vulkan -ot + --fit on gotcha:\nWithout manual -ot, UD-IQ4_XS\nhits 14.8 tok/s via CPU_REPACK",
        xy=(5, decodes[5]), xytext=(3.35, 36),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
        fontsize=8.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"),
    )

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "01_gtt_cliff_prefill_decode.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_02_optimization_ladder(supp):
    series = supp["qwen4_hybrid_optimization_series"]
    labels = [s["label"] for s in series]
    dec = [s["decode_tps"] for s in series]
    loads = [s["load_s"] for s in series]

    y = np.arange(len(series))
    colors = ["#94a3b8", C_SKY, C_SKY, C_AMBER, C_INDIGO, C_INDIGO, C_EMERALD]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.barh(y, dec, height=0.58, color=colors, alpha=0.92)
    for rect, v, ld in zip(bars, dec, loads):
        ax.text(v + 0.8, rect.get_y() + rect.get_height() / 2, f"{v:.1f} tok/s  (load: {ld}s)", va="center", fontsize=8.8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Decode Throughput (tok/s)")
    ax.set_xlim(0, max(dec) * 1.32)
    ax.set_title("Qwen4-35B-A3B Optimization Ladder on 12 GB RX 6700 XT (Vulkan llama.cpp)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(CHARTS / "02_hybrid_optimization_ladder.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_03_vision_and_batching(supp):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Context + Vision VRAM Cliff (Qwen3.5-9B-Q6_K)
    vc = supp["qwen35_context_vram_cliff"]
    vx = np.arange(len(vc))
    v_labels = ["32k Q8/Q8\n(text only)\n8.4 GiB", "96k Q8/Q4\n+ vision\n10.1 GiB", "128k Q8/Q8\n+ vision\n11.0 GiB (spill!)"]
    v_tps = [c["decode_tps"] for c in vc]
    v_cols = [C_SKY, C_EMERALD, C_ROSE]
    bars1 = ax1.bar(vx, v_tps, width=0.52, color=v_cols, alpha=0.92)
    for rect, val in zip(bars1, v_tps):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f} tok/s", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax1.set_xticks(vx)
    ax1.set_xticklabels(v_labels, fontsize=8.8)
    ax1.set_ylabel("Decode Speed (tok/s)")
    ax1.set_ylim(0, 52)
    ax1.set_title("Context + Vision VRAM Cliff\n(Qwen3.5-9B Q6_K on 12 GB Card)")
    ax1.grid(axis="x", visible=False)

    # Right: Continuous Batching Scaling
    batch = supp["qwen35_parallel_batching"]
    bx = np.arange(len(batch))
    peak = [b["peak_combined_decode_tps"] for b in batch]
    wall = [b["combined_wall_tps"] for b in batch]
    per_s = [b["avg_per_stream_tps"] for b in batch]

    w = 0.27
    r1 = ax2.bar(bx - w, peak, width=w, color=C_INDIGO, label="Peak Combined Decode")
    r2 = ax2.bar(bx, wall, width=w, color=C_TEAL, label="End-to-End Wall Combined")
    r3 = ax2.bar(bx + w, per_s, width=w, color="#94a3b8", label="Avg Per-Stream Decode")
    for bars in (r1, r2, r3):
        for rect in bars:
            v = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([f"{b['concurrency']}× Stream{'s' if b['concurrency'] > 1 else ''}" for b in batch])
    ax2.set_ylabel("Throughput (tok/s)")
    ax2.set_ylim(0, 125)
    ax2.set_title("Continuous Batching Scaling\n(Qwen3.5-9B Q6_K, -np 4, 4×24k slots)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(CHARTS / "03_context_vision_and_batching.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_04_power_and_thermals(runs):
    seq = [
        ("qwen4_ud_iq4_xs_low.json", "Qwen4 UD-IQ4_XS (hybrid)"),
        ("qwen4_ud_iq2_m_low.json", "Qwen4 UD-IQ2_M (hybrid)"),
        ("qwen4_ud_iq2_xxs_low.json", "Qwen4 UD-IQ2_XXS (near-VRAM)"),
        ("qwen4_ud_iq1_s_low.json", "Qwen4 UD-IQ1_S (all-VRAM)"),
        ("qwen4_ud_iq1_m_low.json", "Qwen4 UD-IQ1_M (all-VRAM)"),
        ("qwen35_9b_q6k_nothink.json", "Qwen3.5-9B Q6_K (no-think)"),
        ("qwen35_9b_q6k_default.json", "Qwen3.5-9B Q6_K (thinking)"),
    ]
    labels = [s[1] for s in seq]
    watts = [runs[s[0]]["aggregate"]["gpu_power_avg_w"] for s in seq]
    temps = [runs[s[0]]["aggregate"]["peak_temp_junc_c"] for s in seq]

    y = np.arange(len(seq))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)

    c1 = [C_ROSE if w > 120 else C_TEAL for w in watts]
    b1 = ax1.barh(y, watts, height=0.58, color=c1, alpha=0.92)
    for rect, v in zip(b1, watts):
        ax1.text(v + 2.5, rect.get_y() + rect.get_height() / 2, f"{v:.1f} W", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Average RX 6700 XT Board Power (Watts)")
    ax1.set_xlim(0, 212)
    ax1.set_title("Average GPU Board Power (W)")
    ax1.grid(axis="y", visible=False)

    c2 = [C_ROSE if t >= 95 else (C_AMBER if t >= 80 else C_SKY) for t in temps]
    b2 = ax2.barh(y, temps, height=0.58, color=c2, alpha=0.92)
    for rect, v in zip(b2, temps):
        ax2.text(v + 1.6, rect.get_y() + rect.get_height() / 2, f"{v:.0f} °C", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Peak GPU Junction Temperature (°C)")
    ax2.set_xlim(0, 124)
    ax2.set_title("Peak GPU Junction Temp (°C)")
    ax2.grid(axis="y", visible=False)

    fig.suptitle("RX 6700 XT GPU Board Power & Thermals: Dense 9B vs. 3B-Active MoE (GPU Board Only)", fontsize=12.0, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.12)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_gpu_board_power_and_thermals.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main():
    runs, supp = load_all()
    chart_01_gtt_cliff(runs, supp)
    chart_02_optimization_ladder(supp)
    chart_03_vision_and_batching(supp)
    chart_04_power_and_thermals(runs)
    for p in sorted(CHARTS.glob("*.png")):
        print(f"Generated 6700xt/{p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
