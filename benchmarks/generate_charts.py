#!/usr/bin/env python3
"""
Generate publication-grade PNG charts for 6700xt-llm-benchmarks directly from results/*.json.
Run via: uv run --with matplotlib --with numpy python3 benchmarks/generate_charts.py
"""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

# Clean GitHub-friendly light theme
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
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#e2e8f0",
    "legend.fontsize": 9.2,
})

C_INDIGO = "#4f46e5"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_ROSE = "#e11d48"
C_SLATE = "#64748b"
C_EMERALD = "#059669"
C_SKY = "#0284c7"

ORDERED_FILES = [
    ("qwen4_ud_iq1_m_low.json", "Qwen4 UD-IQ1_M (low)"),
    ("qwen4_ud_iq1_s_low.json", "Qwen4 UD-IQ1_S (low)"),
    ("qwen4_ud_iq2_xxs_low.json", "Qwen4 UD-IQ2_XXS (low)"),
    ("qwen4_ud_iq1_s_default.json", "Qwen4 UD-IQ1_S (default)"),
    ("qwen4_ud_iq2_xxs_default.json", "Qwen4 UD-IQ2_XXS (default)"),
    ("qwen4_ud_iq2_m_low.json", "Qwen4 UD-IQ2_M (low)"),
    ("qwen4_ud_iq4_xs_low.json", "Qwen4 UD-IQ4_XS (low)"),
    ("qwen35_9b_q6k_default.json", "Qwen3.5-9B Q6_K (default)"),
    ("qwen35_9b_q6k_nothink.json", "Qwen3.5-9B Q6_K (no-think)"),
]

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
    for fname, short in ORDERED_FILES:
        p = RESULTS / fname
        if p.exists():
            d = json.loads(p.read_text())
            d["_short"] = short
            runs[fname] = d
    supp = json.loads((RESULTS / "supplemental_runs.json").read_text())
    return runs, supp


def chart_01_raw_vs_effective(runs):
    items = [runs[f] for f, _ in ORDERED_FILES if f in runs]
    # Sort by effective_answer_tps_passed descending, putting no-think separately clearly marked
    items.sort(key=lambda d: d["aggregate"]["effective_answer_tps_passed"])

    labels = [f"{d['_short']}  [{d['aggregate']['passed']}/{d['aggregate']['total']}]" for d in items]
    raw = [d["aggregate"]["avg_raw_tps"] for d in items]
    eff = [d["aggregate"]["effective_answer_tps_passed"] for d in items]

    y = np.arange(len(items))
    h = 0.37

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    b1 = ax.barh(y + h / 2, raw, height=h, color="#94a3b8", label="Raw Decode Speed (tok/s)", edgecolor="none")
    eff_colors = [C_AMBER if "no-think" in d["_short"] else (C_EMERALD if d["aggregate"]["passed"] == 8 else C_INDIGO) for d in items]
    b2 = ax.barh(y - h / 2, eff, height=h, color=eff_colors, label="Effective Passed Answer Speed (tok/s)", edgecolor="none")

    for rect, val in zip(b1, raw):
        ax.text(val + 0.7, rect.get_y() + rect.get_height() / 2, f"{val:.1f}", va="center", ha="left", fontsize=8.8, color="#475569")
    for rect, val in zip(b2, eff):
        ax.text(val + 0.7, rect.get_y() + rect.get_height() / 2, f"{val:.2f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#0f172a")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Tokens per Second (tok/s)")
    ax.set_xlim(0, max(raw) * 1.15)
    ax.set_title("Raw tok/s vs. Effective Passed Answer tok/s (8-Task Verified Suite, RX 6700 XT)", pad=52)
    ax.grid(axis="y", visible=False)

    # Place legend cleanly above chart so it never touches any bar or title
    handles = [
        mpatches.Patch(color="#94a3b8", label="Raw Decode Speed (all emitted tokens)"),
        mpatches.Patch(color=C_EMERALD, label="Effective Answer tok/s (8/8 PASS)"),
        mpatches.Patch(color=C_INDIGO, label="Effective Answer tok/s (thinking, <8/8 PASS)"),
        mpatches.Patch(color=C_AMBER, label="Effective Answer tok/s (thinking=off, 6/8 PASS)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, framealpha=0.95)
    fig.text(
        0.01, -0.02,
        "Effective Passed Answer tok/s = (Final-Answer Tokens on Passing Tasks) / (Total Wall-Clock Time across all 8 tasks). Brackets show Pass/Total.",
        fontsize=8.3, color="#64748b",
    )
    fig.tight_layout()
    fig.savefig(CHARTS / "01_raw_vs_effective_tps.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_02_gtt_cliff(runs, supp):
    # Assemble all 7 Qwen4 quants in ascending shard1 size order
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

    # Top panel: GTT Spill
    bar_colors = [C_EMERALD if g < 2.0 else (C_AMBER if g < 3.0 else C_ROSE) for g in gtts]
    bars = ax1.bar(x, gtts, width=0.56, color=bar_colors, alpha=0.9)
    for rect, g in zip(bars, gtts):
        ax1.text(rect.get_x() + rect.get_width() / 2, g + 0.35, f"{g:.1f} GiB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.axhline(1.5, color="#64748b", linestyle=":", linewidth=1.1, label="Idle Desktop GTT Baseline (~1.5 GiB)")
    ax1.axvline(1.5, color=C_ROSE, linestyle="--", linewidth=1.3, alpha=0.75)
    ax1.text(1.56, 11.8, "12 GB VRAM Cliff\n(10.6 GiB usable)", color=C_ROSE, fontsize=9, fontweight="bold", va="top")
    ax1.set_ylabel("Peak GTT Spill (GiB)")
    ax1.set_ylim(0, 15.8)
    ax1.set_title("The 12 GB RX 6700 XT VRAM / GTT Cliff Across Qwen4-35B-A3B Quantizations")
    ax1.legend(loc="upper left")
    ax1.grid(axis="x", visible=False)

    # Bottom panel: Decode (left axis) + pp4096 Prefill (right axis)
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

    # Note clean --fit on comparison for IQ4_XS
    ax2.annotate(
        "Note: Without manual -ot flag,\nUD-IQ4_XS hits 14.8 tok/s via\nAVX-512 CPU repacking",
        xy=(5, decodes[5]), xytext=(3.45, 36),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
        fontsize=8.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"),
    )

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "02_gtt_cliff_prefill_decode.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_03_quant_vs_thinking(runs):
    seq = [
        ("qwen4_ud_iq1_s_low.json", "Qwen4\nUD-IQ1_S\n(effort=low)"),
        ("qwen4_ud_iq1_m_low.json", "Qwen4\nUD-IQ1_M\n(effort=low)"),
        ("qwen4_ud_iq2_xxs_low.json", "Qwen4\nUD-IQ2_XXS\n(effort=low)"),
        ("qwen4_ud_iq2_m_low.json", "Qwen4\nUD-IQ2_M\n(effort=low)"),
        ("qwen4_ud_iq4_xs_low.json", "Qwen4\nUD-IQ4_XS\n(effort=low)"),
        ("qwen35_9b_q6k_default.json", "Qwen3.5-9B\nQ6_K\n(default)"),
    ]
    labels = [s[1] for s in seq]
    thinks = [runs[s[0]]["aggregate"]["total_think_tok"] for s in seq]
    ans = [runs[s[0]]["aggregate"]["total_ans_tok"] for s in seq]
    ratios = [runs[s[0]]["aggregate"]["thinking_overhead_ratio"] for s in seq]
    passes = [runs[s[0]]["aggregate"]["passed"] for s in seq]

    x = np.arange(len(seq))
    fig, ax = plt.subplots(figsize=(10.2, 5.4))

    colors = [C_SKY, C_SKY, C_EMERALD, C_INDIGO, C_EMERALD, C_ROSE]
    bars = ax.bar(x, thinks, width=0.55, color=colors, alpha=0.92, label="Total Thinking Tokens (across 8 tasks)")
    ax.bar(x, ans, width=0.55, bottom=thinks, color="#cbd5e1", alpha=0.9, label="Final-Answer Tokens (across 8 tasks)")

    for i, (t, a, r, p) in enumerate(zip(thinks, ans, ratios, passes)):
        ax.text(
            i, t + a + 350,
            f"{t:,} think\n({r:.2f}x | {p}/8)",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0f172a",
        )

    # Trend arrow across Qwen4 quants
    ax.annotate(
        "Higher Qwen4 precision → 3.6× fewer thinking tokens\n(1,545 at IQ4_XS vs. 5,532 at IQ1_S)",
        xy=(4, thinks[4] + ans[4] + 2400), xytext=(0.45, 13200),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.6, connectionstyle="arc3,rad=-0.12"),
        fontsize=9.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.4", fc="#ecfdf5", ec="#6ee7b7"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total Generated Tokens (8-Task Suite)")
    ax.set_ylim(0, 22500)
    ax.set_title("Thinking Token Efficiency: Higher Precision Thinks Less — and Qwen4 Crushes Qwen3.5-9B")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS / "03_quant_vs_thinking_tokens.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_04_power_and_energy(runs):
    items = [runs[f] for f, _ in ORDERED_FILES if f in runs]
    items.sort(key=lambda d: d["aggregate"]["joules_per_pass"])

    labels = [f"{d['_short']} [{d['aggregate']['passed']}/8]" for d in items]
    watts = [d["aggregate"]["gpu_power_avg_w"] for d in items]
    j_per_pass = [d["aggregate"]["joules_per_pass"] / 1000.0 for d in items]  # kJ per passing task

    y = np.arange(len(items))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)

    # Left: Joules per Passing Task
    c1 = [C_EMERALD if j < 3.0 else (C_INDIGO if j < 6.5 else C_ROSE) for j in j_per_pass]
    b1 = ax1.barh(y, j_per_pass, height=0.6, color=c1, alpha=0.92)
    for rect, val in zip(b1, j_per_pass):
        ax1.text(val + 0.25, rect.get_y() + rect.get_height() / 2, f"{val:.2f} kJ", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("GPU Energy per Passing Task (kJ / Pass — Lower is Better)")
    ax1.set_xlim(0, max(j_per_pass) * 1.24)
    ax1.set_title("Energy Cost per Correct Answer")
    ax1.grid(axis="y", visible=False)

    # Right: Average GPU Power Draw (W)
    c2 = [C_ROSE if w > 120 else C_TEAL for w in watts]
    b2 = ax2.barh(y, watts, height=0.6, color=c2, alpha=0.92)
    for rect, val in zip(b2, watts):
        ax2.text(val + 2.5, rect.get_y() + rect.get_height() / 2, f"{val:.1f} W", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Average RX 6700 XT Power Draw (Watts)")
    ax2.set_xlim(0, max(watts) * 1.22)
    ax2.set_title("Average GPU Board Power (Dense vs. MoE)")
    ax2.grid(axis="y", visible=False)

    fig.suptitle("Power & Energy Efficiency on RX 6700 XT: Qwen4 MoE Uses 2.5× Less Power and Up to 9.3× Less Energy/Pass", fontsize=12.2, fontweight="bold", y=1.01)
    fig.subplots_adjust(wspace=0.14)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_power_and_energy_per_pass.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_05_heatmap_and_batching(runs, supp):
    items = [runs[f] for f, _ in ORDERED_FILES if f in runs]
    task_ids = [t["id"] for t in items[0]["tasks"]]
    task_labels = ["Logic\nKnights", "Math\nCombo", "Bat &\nBall", "Code\nTTL-LRU", "Bugfix\nWindow", "Strict\nJSON", "SQL\nWindow", "Regex\nParser"]
    row_labels = [d["_short"] for d in items]

    # Build matrix of wall_s and pass flags
    mat = np.zeros((len(items), len(task_ids)))
    passed_mat = np.zeros((len(items), len(task_ids)), dtype=bool)
    for i, d in enumerate(items):
        tmap = {t["id"]: t for t in d["tasks"]}
        for j, tid in enumerate(task_ids):
            mat[i, j] = tmap[tid]["wall_s"]
            passed_mat[i, j] = tmap[tid]["pass"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.85, 1.0]})

    # Heatmap: green shades for PASS (faster = richer emerald), rose/red for FAIL
    rgba = np.zeros((len(items), len(task_ids), 4))
    for i in range(len(items)):
        for j in range(len(task_ids)):
            sec = mat[i, j]
            if passed_mat[i, j]:
                # Light mint for slow pass, vibrant green for fast pass
                norm = min(1.0, np.log1p(sec) / np.log1p(240.0))
                # Interpolate from #a7f3d0 (fast) to #fef3c7 (very slow pass)
                rgba[i, j] = (0.65 + 0.33 * norm, 0.95 - 0.05 * norm, 0.82 - 0.18 * norm, 1.0)
            else:
                rgba[i, j] = (0.99, 0.80, 0.82, 1.0)

    ax1.imshow(rgba, aspect="auto")
    for i in range(len(items)):
        for j in range(len(task_ids)):
            sec = mat[i, j]
            ok = passed_mat[i, j]
            txt = f"{'PASS' if ok else 'FAIL'}\n{sec:.1f}s"
            color = "#064e3b" if ok else "#9f1239"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=color)

    ax1.set_xticks(np.arange(len(task_ids)))
    ax1.set_xticklabels(task_labels, fontsize=8.5)
    ax1.set_yticks(np.arange(len(items)))
    ax1.set_yticklabels(row_labels, fontsize=8.8)
    ax1.set_title("Per-Task Pass/Fail & Wall-Clock Time (seconds)")
    ax1.grid(False)
    for xline in np.arange(-0.5, len(task_ids), 1):
        ax1.axvline(xline, color="#ffffff", linewidth=1.5)
    for yline in np.arange(-0.5, len(items), 1):
        ax1.axhline(yline, color="#ffffff", linewidth=1.5)

    # Right panel: Continuous Batching Scaling (Qwen3.5-9B-Q6_K)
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
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([f"{b['concurrency']}× Stream{'s' if b['concurrency'] > 1 else ''}" for b in batch])
    ax2.set_ylabel("Throughput (tok/s)")
    ax2.set_ylim(0, 125)
    ax2.set_title("Continuous Batching Scaling\n(Qwen3.5-9B Q6_K, -np 4)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(CHARTS / "05_task_heatmap_and_batching.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main():
    runs, supp = load_all()
    chart_01_raw_vs_effective(runs)
    chart_02_gtt_cliff(runs, supp)
    chart_03_quant_vs_thinking(runs)
    chart_04_power_and_energy(runs)
    chart_05_heatmap_and_batching(runs, supp)
    for p in sorted(CHARTS.glob("*.png")):
        print(f"Generated {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
