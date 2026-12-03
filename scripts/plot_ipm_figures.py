from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"

# Global publication styling for standalone single-panel figures
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

COLORS = {
    "academia_small": "#1F77B4",
    "academia_medium": "#2CA02C",
    "academia_large": "#D62728",
    "industry_backed": "#6E7B8B",
}
LABELS = {
    "academia_small": "Academia Small (<=3)",
    "academia_medium": "Academia Medium (4-5)",
    "academia_large": "Academia Large (>=6)",
    "industry_backed": "Industry-Backed",
}


def load_json(name: str) -> dict:
    with open(OUT_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig01(p2: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    years = [str(y) for y in range(2020, 2027)]
    y_num = [int(y) for y in years]
    share_d = p2["stratification"]["resource_share_2020_2026"]

    for tier in ("academia_large", "academia_small", "academia_medium", "industry_backed"):
        vals = [share_d[y][tier] for y in years]
        ax.plot(
            y_num,
            vals,
            marker="o",
            linewidth=2.4,
            markersize=6,
            color=COLORS[tier],
            label=LABELS[tier],
        )
        ax.annotate(
            f"{vals[-1]:.1f}%",
            xy=(y_num[-1], vals[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=COLORS[tier],
        )

    ax.axvline(2022.85, color="#333333", linestyle=":", linewidth=1.4)
    ax.text(2022.92, 38.5, "LLM Era\n(Late 2022)", fontsize=9, color="#333333", va="top")
    ax.set_title("Figure 1. Organizational Restructuring in Flagship ACL Venues (2020–2026)", pad=12)
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Share of Top-Venue Papers (%)")
    ax.set_xlim(2019.7, 2026.85)
    ax.set_ylim(5, 41)
    ax.set_xticks(y_num)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig01_organizational_restructuring")


def plot_fig02(p2: dict, p3: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    tiers_ord = ["academia_small", "academia_medium", "academia_large", "industry_backed"]
    x = np.arange(len(tiers_ord))
    fwci_med = [p2["stratification"]["recent_2023_2026_by_resource_tier"][t]["median_fwci"] for t in tiers_ord]
    top5_hit = [p3["module1_size_normalized_novelty"]["top5_breakout_2024_2026"][t]["top5_hit_rate_pct"] for t in tiers_ord]

    bars = ax.bar(
        x - 0.17,
        fwci_med,
        width=0.33,
        color=[COLORS[t] for t in tiers_ord],
        alpha=0.88,
        label="Median FWCI (2023–2025)",
    )
    for b, v in zip(bars, fwci_med):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5)

    ax.axhline(1.0, color="#999999", linestyle="--", linewidth=1.1)
    ax.text(0.02, 1.04, "Field Avg (1.0)", fontsize=8.5, color="#666666")
    ax.set_ylabel("Median FWCI (Field-Weighted Citation Impact)")
    ax.set_ylim(0, 2.65)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    bars_r = ax_r.bar(
        x + 0.18,
        top5_hit,
        width=0.33,
        color="#FF9F1C",
        alpha=0.88,
        edgecolor="#B36B00",
        linewidth=0.9,
        label="Top-5% Novelty Hit Rate (2024–2026)",
    )
    for b, v in zip(bars_r, top5_hit):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, color="#8C5200", fontweight="bold")
    ax_r.axhline(5.0, color="#B36B00", linestyle=":", linewidth=1.1)
    ax_r.set_ylabel("Top-5% Frontier Novelty Hit Rate (%)", color="#8C5200")
    ax_r.set_ylim(0, 8.2)

    ax.set_title("Figure 2. Impact–Novelty Inversion Across Resource Tiers", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(["Academia\nSmall (<=3)", "Academia\nMedium (4–5)", "Academia\nLarge (>=6)", "Industry-\nBacked"])

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right", fontsize=9)

    fig.tight_layout()
    save_fig(fig, "fig02_impact_novelty_inversion")


def plot_fig03(p2: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    attr_d = p2["disambiguated_attrition"]
    c_years = [int(y) for y in range(2020, 2025)]
    mig_rates = [attr_d[str(y)]["small_survivor_migrated_to_large_or_industry_pct"] for y in c_years]
    bars = ax.bar(c_years, mig_rates, width=0.52, color="#1F77B4", alpha=0.88)
    for b, v in zip(bars, mig_rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Figure 3. Small-Team Survivors Absorbed into Large or Industry Teams Within Two Years", pad=12)
    ax.set_xlabel("Cohort Year (t)")
    ax.set_ylabel("Share Joining Large or Industry Teams (%)")
    ax.set_xticks(c_years)
    ax.set_ylim(0, 62)
    fig.tight_layout()
    save_fig(fig, "fig03_small_team_absorption")


def plot_fig04(p4: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    cox = p4["module_b_cox_survival"]["cox_ph_model"]["coefficients"]
    eyears = [2020, 2021, 2022, 2023, 2024]
    hrs = [1.0] + [cox[f"entry_{y}"]["hr"] for y in eyears[1:]]
    lo_err = [0.0] + [cox[f"entry_{y}"]["hr"] - cox[f"entry_{y}"]["hr_95ci"][0] for y in eyears[1:]]
    hi_err = [0.0] + [cox[f"entry_{y}"]["hr_95ci"][1] - cox[f"entry_{y}"]["hr"] for y in eyears[1:]]

    ax.errorbar(
        eyears,
        hrs,
        yerr=[lo_err, hi_err],
        fmt="-o",
        color="#D62728",
        linewidth=2.4,
        markersize=6.5,
        capsize=4.5,
    )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1.1)
    for x_v, y_v in zip(eyears, hrs):
        ax.annotate(f"{y_v:.2f}", (x_v, y_v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_title("Figure 4. Rising Attrition Hazard by Entry Cohort (Cox PH, N = 32,714 Authors)", pad=12)
    ax.set_xlabel("First ACL Top-Venue Entry Year")
    ax.set_ylabel("Hazard Ratio vs. 2020 Cohort (95% CI)")
    ax.set_xticks(eyears)
    ax.set_ylim(0.85, 1.72)
    fig.tight_layout()
    save_fig(fig, "fig04_cox_cohort_hazard")


def plot_fig05(p3: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    m3 = p3["module3_within_author_fe"]
    rt_keys = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]
    rt_names = ["Academia Medium\n(4–5 authors)", "Academia Large\n(>=6 authors)", "Industry-Backed"]
    y_pos = np.arange(len(rt_keys))

    fwci_c = [m3["model_2b_log1p_fwci_2020_2025"]["coefficients"][k]["coef"] for k in rt_keys]
    fwci_se = [m3["model_2b_log1p_fwci_2020_2025"]["coefficients"][k]["se_cluster"] for k in rt_keys]
    nov_c = [m3["model_2a_norm_novelty_2020_2026"]["coefficients"][k]["coef"] * 1000.0 for k in rt_keys]
    nov_se = [m3["model_2a_norm_novelty_2020_2026"]["coefficients"][k]["se_cluster"] * 1000.0 for k in rt_keys]

    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1)
    ax.errorbar(
        fwci_c,
        y_pos + 0.14,
        xerr=[1.96 * s for s in fwci_se],
        fmt="s",
        color="#2CA02C",
        capsize=4.5,
        markersize=7,
        linewidth=2.0,
        label="ln(1+FWCI) (Bottom Axis)",
    )
    ax.set_xlabel("Within-Author Effect on ln(1+FWCI) (95% CI)", color="#2CA02C")
    ax.set_xlim(-0.38, 0.42)

    ax_t = ax.twiny()
    ax_t.spines["right"].set_visible(False)
    ax_t.grid(False)
    ax_t.errorbar(
        nov_c,
        y_pos - 0.14,
        xerr=[1.96 * s for s in nov_se],
        fmt="o",
        color="#1F77B4",
        capsize=4.5,
        markersize=7,
        linewidth=2.0,
        label="Norm. Novelty x10^-3 (Top Axis)",
    )
    ax_t.set_xlabel("Within-Author Effect on Novelty (x10^-3, 95% CI)", color="#1F77B4", labelpad=8)
    ax_t.set_xlim(-1.25, 1.35)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(rt_names)
    ax.set_ylim(-0.6, 2.6)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_t.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, loc="lower left", fontsize=9)

    fig.suptitle(
        "Figure 5. Within-Author Fixed-Effects Estimates (Mobile Scholars, Ref = Acad. Small)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.22, right=0.96)
    save_fig(fig, "fig05_within_author_fe")


def plot_fig06(sp2: dict, p3: dict, p4: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    years = [int(y) for y in range(2018, 2027)]
    breadth_all = [sp2["yearly_breadth_2018_2026"][str(y)]["exact_pairwise_breadth"] for y in years]
    breadth_clean = [p4["module_a_style_decoupling"]["zero_strong_ai_style_yearly"][str(y)]["clean_exact_breadth"] for y in years]
    norm_nov = [p3["module1_size_normalized_novelty"]["yearly_norm_novelty_2018_2026"][str(y)]["norm_novelty_all"] for y in years]

    ax.plot(years, breadth_all, marker="o", linewidth=2.4, markersize=6, color="#1F77B4", label="Epistemic Breadth (All)")
    ax.plot(years, breadth_clean, marker="^", linestyle="--", linewidth=2.0, markersize=6, color="#17BECF", label="Breadth (Zero AI-Style)")
    ax.set_ylabel("Exact Pairwise Semantic Breadth", color="#1F77B4")
    ax.set_ylim(0.115, 0.142)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ax_r.plot(years, norm_nov, marker="s", linewidth=2.2, markersize=5.8, color="#D62728", label="Size-Norm. Novelty (M=1,500)")
    ax_r.set_ylabel("Size-Normalized Novelty (k=10)", color="#D62728")
    ax_r.set_ylim(0.054, 0.069)

    ax.axvline(2022.85, color="#333333", linestyle=":", linewidth=1.3)
    ax.set_title("Figure 6. Contraction of Semantic Breadth and Size-Normalized Novelty (2018–2026)", pad=12)
    ax.set_xlabel("Publication Year")
    ax.set_xticks(years)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, loc="lower left", fontsize=9)

    fig.tight_layout()
    save_fig(fig, "fig06_semantic_breadth_novelty")


def plot_fig07(p3: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    grow = p3["module2_topic_collapse"]["top5_fastest_growing_topics"]
    shrink = p3["module2_topic_collapse"]["top5_fastest_shrinking_topics"]
    items = shrink[::-1] + grow[::-1]
    labels_b = []
    for it in items:
        kws = ", ".join(it["keywords"].split(", ")[:3])
        labels_b.append(f"T{it['topic_id']}: {kws}")
    vals_b = [it["change_pp"] for it in items]
    cols_b = ["#4E79A7" if v < 0 else "#E15759" for v in vals_b]

    y_b = np.arange(len(items))
    ax.barh(y_b, vals_b, color=cols_b, alpha=0.88, height=0.65)
    ax.axvline(0, color="#333333", linewidth=1.1)
    for idx, v in enumerate(vals_b):
        offset = 0.16 if v > 0 else -0.16
        ha = "left" if v > 0 else "right"
        ax.text(v + offset, idx, f"{v:+.2f}", va="center", ha=ha, fontsize=9.5, fontweight="bold")
    ax.set_yticks(y_b)
    ax.set_yticklabels(labels_b, fontsize=9.5)
    ax.set_xlim(-6.5, 6.5)
    ax.set_xlabel("Share Change: 2020–2021 to 2024–2026 (pp)")
    ax.set_title("Figure 7. 40-Topic Semantic Topology Shift (Top 5 Shrinking vs. Growing Topics)", pad=12)
    fig.tight_layout()
    save_fig(fig, "fig07_topic_topology_shift")


def plot_fig08(p3: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    tiers_ord = ["academia_small", "academia_medium", "academia_large", "industry_backed"]
    tdist = p3["module2_topic_collapse"]["resource_tier_topic_allocation_2024_2026"]
    hot_s = [tdist[t]["in_top5_hot_topics_pct"] for t in tiers_ord]
    tail_s = [tdist[t]["in_longtail20_topics_pct"] for t in tiers_ord]
    x_c = np.arange(len(tiers_ord))
    b1 = ax.bar(x_c - 0.18, hot_s, width=0.35, color="#E15759", alpha=0.88, label="Top 5 Hot Topics")
    b2 = ax.bar(x_c + 0.18, tail_s, width=0.35, color="#4E79A7", alpha=0.88, label="Long-Tail 20 Topics")
    for b, v in zip(b1, hot_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5)
    for b, v in zip(b2, tail_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x_c)
    ax.set_xticklabels(["Academia\nSmall (<=3)", "Academia\nMedium (4–5)", "Academia\nLarge (>=6)", "Industry-\nBacked"])
    ax.set_ylabel("Share of 2024–2026 Papers (%)")
    ax.set_ylim(0, 44)
    ax.set_title("Figure 8. Topic Niche Specialization Across Resource Tiers (2024–2026)", pad=12)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig08_topic_niche_specialization")


def plot_fig09(p3: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    dec = p3["module1_size_normalized_novelty"]["kitagawa_team_2019_2021_vs_2024_2026"]
    cats = [
        "Total Change\n(Δ Novelty)",
        "Composition Effect\n(Team-Size Mix:\n14.51%)",
        "Within-Group Effect\n(Within-Tier Shift:\n85.49%)",
    ]
    vals = [dec["delta_novelty"] * 1000, dec["composition_effect"] * 1000, dec["behavioral_effect"] * 1000]
    cis = [dec["delta_novelty_95ci"], dec["composition_effect_95ci"], dec["behavioral_effect_95ci"]]
    lo_e = [vals[i] - cis[i][0] * 1000 for i in range(3)]
    hi_e = [cis[i][1] * 1000 - vals[i] for i in range(3)]
    cols = ["#333333", "#1F77B4", "#D62728"]

    x = np.arange(3)
    bars = ax.bar(x, vals, yerr=[lo_e, hi_e], capsize=5, width=0.50, color=cols, alpha=0.88)
    ax.axhline(0, color="#333333", linewidth=1.1)
    for b, v, le in zip(bars, vals, lo_e):
        ax.text(b.get_x() + b.get_width() / 2, v - le - 0.12, f"{v:.2f}", ha="center", va="top", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.8)
    ax.set_ylabel("Novelty Change (x10^-3, 95% Bootstrap CI)")
    ax.set_ylim(-3.65, 0.4)
    ax.set_title("Figure 9. Kitagawa Decomposition of Size-Normalized Novelty Decline (2019–2021 vs. 2024–2026)", pad=12)
    fig.tight_layout()
    save_fig(fig, "fig09_kitagawa_decomposition")


def plot_fig10(p3: dict, p4: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.8), sharey=True)
    m4a = p4["module_a_style_decoupling"]["model_4a_with_style_controls"]["coefficients"]
    m4c = p3["module4_paper_regressions"]["model_4c_log_fwci_interactions_2020_2025"]["coefficients"]

    vars_order = [
        ("has_prompt_eval", "Prompt / Benchmark"),
        ("has_compute_heavy", "Compute-Heavy / Pretrain"),
        ("has_open_llm", "Open-Weight LLM"),
        ("has_closed_api", "Closed Commercial API"),
        ("rt_industry_backed", "Industry-Backed (vs. Small)"),
        ("rt_academia_large", "Academia Large (vs. Small)"),
    ]
    y_pos = np.arange(len(vars_order))
    nov_b = [m4a[k]["coef"] for k, _ in vars_order]
    nov_err = [1.96 * m4a[k]["se_hc3"] for k, _ in vars_order]
    fwci_b = [m4c[k]["coef"] for k, _ in vars_order]
    fwci_err = [1.96 * m4c[k]["se_hc3"] for k, _ in vars_order]

    ax1.axvline(0, color="#333333", linestyle="--", linewidth=1.1)
    ax1.barh(y_pos, nov_b, xerr=nov_err, height=0.52, color="#1F77B4", alpha=0.88, capsize=3.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in vars_order], fontsize=10)
    ax1.set_xlim(-0.26, 0.04)
    ax1.set_xlabel("Semantic Novelty (z-score, Model 4A + Style)")
    ax1.set_title("Panel A. Semantic Novelty", fontsize=11, fontweight="bold")

    ax2.axvline(0, color="#333333", linestyle="--", linewidth=1.1)
    ax2.barh(y_pos, fwci_b, xerr=fwci_err, height=0.52, color="#E15759", alpha=0.88, capsize=3.5)
    ax2.set_xlim(-0.04, 0.38)
    ax2.set_xlabel("Citation Impact (ln(1+FWCI), Model 4C)")
    ax2.set_title("Panel B. Citation Impact", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Figure 10. Mirror Inversion: Opposite-Signed Associations Across Outcome Scales (95% HC3 CI)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, "fig10_mirror_inversion")


def main() -> None:
    p2 = load_json("acl_phase2_openalex_results.json")
    sp2 = load_json("acl_specter2_results.json")
    p3 = load_json("acl_phase3_deep_results.json")
    p4 = load_json("acl_phase4_style_cox_results.json")

    plot_fig01(p2)
    plot_fig02(p2, p3)
    plot_fig03(p2)
    plot_fig04(p4)
    plot_fig05(p3)
    plot_fig06(sp2, p3, p4)
    plot_fig07(p3)
    plot_fig08(p3)
    plot_fig09(p3)
    plot_fig10(p3, p4)
    print(f"[Plot] Successfully generated 10 standalone figures (20 files PNG+PDF) in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
