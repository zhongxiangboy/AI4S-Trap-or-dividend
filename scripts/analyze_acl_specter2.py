from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
EMB_NPY_PATH = BASE_DIR / "data" / "acl_top_specter2_emb.npy"
INDEX_CSV_PATH = BASE_DIR / "data" / "acl_top_specter2_index.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_specter2_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_specter2_report.md"


def assign_resource_tier(row: pd.Series) -> str:
    if int(row["oa_matched"]) != 1 or pd.isna(row["inst_types"]) or not str(row["inst_types"]).strip():
        return "unmatched_or_no_inst"
    if int(row["has_company_inst"]) == 1:
        return "industry_backed"
    ts = int(row["team_size"])
    if ts >= 6:
        return "academia_large"
    if ts >= 4:
        return "academia_medium"
    return "academia_small"


def welch_t_test(a: np.ndarray, b: np.ndarray) -> dict:
    n1, n2 = len(a), len(b)
    m1, m2 = float(a.mean()), float(b.mean())
    v1, v2 = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    t_stat = (m1 - m2) / max(se, 1e-12)
    pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(1, n1 + n2 - 2))
    cohens_d = (m1 - m2) / max(pooled_sd, 1e-12)

    try:
        from scipy import stats

        _, p_val = stats.ttest_ind(a, b, equal_var=False)
        p_val = float(p_val)
    except Exception:
        # Normal approximation for large N
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))

    return {
        "n_group1": int(n1),
        "n_group2": int(n2),
        "mean_group1": round(m1, 5),
        "mean_group2": round(m2, 5),
        "diff": round(m1 - m2, 5),
        "t_stat": round(t_stat, 3),
        "p_value": p_val,
        "cohens_d": round(cohens_d, 4),
    }


def kitagawa_with_bootstrap(
    df_pre: pd.DataFrame,
    df_post: pd.DataFrame,
    group_col: str,
    groups: tuple[str, ...],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    def single_decomp(p0: pd.DataFrame, p1: pd.DataFrame) -> tuple[float, float, float, float, float, dict]:
        n0, n1 = len(p0), len(p1)
        v0_tot = 0.0
        v1_tot = 0.0
        comp_tot = 0.0
        behav_tot = 0.0
        details = {}
        for g in groups:
            g0 = p0[p0[group_col] == g]["novelty"].to_numpy()
            g1 = p1[p1[group_col] == g]["novelty"].to_numpy()
            w0 = len(g0) / n0
            w1 = len(g1) / n1
            v0 = float(g0.mean())
            v1 = float(g1.mean())
            v0_tot += w0 * v0
            v1_tot += w1 * v1
            c_g = (w1 - w0) * v0
            b_g = w1 * (v1 - v0)
            comp_tot += c_g
            behav_tot += b_g
            details[g] = {
                "share_pre_pct": round(w0 * 100, 2),
                "share_post_pct": round(w1 * 100, 2),
                "novelty_pre": round(v0, 5),
                "novelty_post": round(v1, 5),
                "composition_contrib": round(c_g, 6),
                "behavioral_contrib": round(b_g, 6),
            }
        return v0_tot, v1_tot, v1_tot - v0_tot, comp_tot, behav_tot, details

    v0_tot, v1_tot, delta_v, comp_tot, behav_tot, details = single_decomp(df_pre, df_post)

    # Fast vectorized/array bootstrap
    rng = np.random.default_rng(seed)
    pre_g = df_pre[group_col].to_numpy()
    pre_v = df_pre["novelty"].to_numpy()
    post_g = df_post[group_col].to_numpy()
    post_v = df_post["novelty"].to_numpy()
    n0, n1 = len(pre_v), len(post_v)

    boot_delta = np.empty(n_boot, dtype=np.float64)
    boot_comp = np.empty(n_boot, dtype=np.float64)
    boot_behav = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        i0 = rng.integers(0, n0, size=n0)
        i1 = rng.integers(0, n1, size=n1)
        bg0, bv0 = pre_g[i0], pre_v[i0]
        bg1, bv1 = post_g[i1], post_v[i1]
        c_sum = 0.0
        b_sum = 0.0
        v0_s = 0.0
        v1_s = 0.0
        for g in groups:
            m0 = bg0 == g
            m1 = bg1 == g
            w0 = float(m0.mean())
            w1 = float(m1.mean())
            v0 = float(bv0[m0].mean()) if m0.any() else 0.0
            v1 = float(bv1[m1].mean()) if m1.any() else 0.0
            v0_s += w0 * v0
            v1_s += w1 * v1
            c_sum += (w1 - w0) * v0
            b_sum += w1 * (v1 - v0)
        boot_delta[b] = v1_s - v0_s
        boot_comp[b] = c_sum
        boot_behav[b] = b_sum

    def ci95(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "n_pre": int(len(df_pre)),
        "n_post": int(len(df_post)),
        "novelty_pre_weighted": round(v0_tot, 5),
        "novelty_post_weighted": round(v1_tot, 5),
        "delta_novelty": round(delta_v, 6),
        "delta_novelty_95ci": ci95(boot_delta),
        "composition_effect": round(comp_tot, 6),
        "composition_effect_95ci": ci95(boot_comp),
        "behavioral_effect": round(behav_tot, 6),
        "behavioral_effect_95ci": ci95(boot_behav),
        "composition_share_pct": round(comp_tot / delta_v * 100, 2) if abs(delta_v) > 1e-9 else None,
        "behavioral_share_pct": round(behav_tot / delta_v * 100, 2) if abs(delta_v) > 1e-9 else None,
        "by_group": details,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Analyze-SPECTER2] Computing on device: {device}", flush=True)

    emb_np = np.load(EMB_NPY_PATH)
    idx_df = pd.read_csv(INDEX_CSV_PATH)
    idx_df["resource_tier"] = idx_df.apply(assign_resource_tier, axis=1)

    emb_t = torch.from_numpy(emb_np).to(device)
    n_total = len(idx_df)
    novelties = np.full(n_total, np.nan, dtype=np.float32)

    yearly_breadth = {}
    yearly_novelty_team = {}
    yearly_novelty_resource = {}

    years = idx_df["year"].to_numpy()
    team_tiers = idx_df["team_tier"].to_numpy()
    res_tiers = idx_df["resource_tier"].to_numpy()

    for y in range(2018, 2027):
        mask_y = years == y
        idx_y = np.where(mask_y)[0]
        if len(idx_y) == 0:
            continue

        # 1. Exact pairwise cosine distance & centroid distance (zero sampling)
        E_y = emb_t[idx_y]
        n_y = len(idx_y)
        sum_vec = E_y.sum(dim=0)
        sum_norm_sq = float((sum_vec * sum_vec).sum().item())
        mean_cos_sim = (sum_norm_sq - n_y) / max(1, n_y * (n_y - 1))
        breadth_pairwise = 1.0 - mean_cos_sim

        centroid = sum_vec / (torch.norm(sum_vec) + 1e-12)
        dist_centroid = 1.0 - (E_y @ centroid)
        mean_dist_centroid = float(dist_centroid.mean().item())

        yearly_breadth[str(y)] = {
            "n_papers": int(n_y),
            "exact_pairwise_breadth": round(breadth_pairwise, 5),
            "mean_dist_to_centroid": round(mean_dist_centroid, 5),
        }

        # 2. Exact 2-year immediate novelty (k=10 nearest neighbors in t-2, t-1)
        idx_hist = np.where((years == y - 2) | (years == y - 1))[0]
        E_h = emb_t[idx_hist]
        k = min(10, len(idx_hist))
        nov_y = torch.empty(n_y, dtype=torch.float32, device=device)

        batch_size = 512
        for start in range(0, n_y, batch_size):
            end = min(start + batch_size, n_y)
            sims = E_y[start:end] @ E_h.T
            top_k_vals, _ = torch.topk(sims, k=k, dim=1)
            nov_y[start:end] = 1.0 - top_k_vals.mean(dim=1)

        nov_y_np = nov_y.cpu().numpy()
        novelties[idx_y] = nov_y_np

        tt_y = team_tiers[idx_y]
        yearly_novelty_team[str(y)] = {
            "n_papers": int(n_y),
            "novelty_all": round(float(nov_y_np.mean()), 5),
            "novelty_small": round(float(nov_y_np[tt_y == "small"].mean()), 5),
            "novelty_medium": round(float(nov_y_np[tt_y == "medium"].mean()), 5),
            "novelty_large": round(float(nov_y_np[tt_y == "large"].mean()), 5),
        }

        if y >= 2020:
            rt_y = res_tiers[idx_y]
            res_dict = {}
            for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
                m_rt = rt_y == rt
                res_dict[rt] = round(float(nov_y_np[m_rt].mean()), 5) if m_rt.any() else None
            yearly_novelty_resource[str(y)] = res_dict

    idx_df["novelty"] = novelties

    # 3. Top 5% frontier novelty breakout share & Welch's t-test (2020-2026)
    valid_res = idx_df[
        (idx_df["year"].between(2020, 2026))
        & (idx_df["resource_tier"] != "unmatched_or_no_inst")
        & (idx_df["novelty"].notna())
    ].copy()

    p95_by_year = valid_res.groupby("year")["novelty"].transform(lambda s: np.percentile(s, 95))
    valid_res["is_top5_novel"] = (valid_res["novelty"] >= p95_by_year).astype(int)

    top5_summary = {}
    for period_name, p_years in [("2020_2022", [2020, 2021, 2022]), ("2024_2026", [2024, 2025, 2026])]:
        sub_p = valid_res[valid_res["year"].isin(p_years)]
        p_dict = {}
        for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
            g = sub_p[sub_p["resource_tier"] == rt]
            hit_rate = float(g["is_top5_novel"].mean() * 100) if len(g) else 0.0
            p_dict[rt] = {
                "count": int(len(g)),
                "top5_hit_rate_pct": round(hit_rate, 2),
                "lift_vs_5pct": round(hit_rate / 5.0, 2),
                "mean_novelty": round(float(g["novelty"].mean()), 5),
            }
        top5_summary[period_name] = p_dict

    # Welch's t-test: 2024-2026 academia_small vs academia_large
    post_res = valid_res[valid_res["year"].isin([2024, 2025, 2026])]
    nov_small_post = post_res[post_res["resource_tier"] == "academia_small"]["novelty"].to_numpy()
    nov_large_post = post_res[post_res["resource_tier"] == "academia_large"]["novelty"].to_numpy()
    t_test_small_vs_large = welch_t_test(nov_small_post, nov_large_post)

    # 4. Kitagawa decompositions with 1,000x Bootstrap 95% CI
    decomp_resource = kitagawa_with_bootstrap(
        valid_res[valid_res["year"].isin([2020, 2021])],
        valid_res[valid_res["year"].isin([2024, 2025, 2026])],
        "resource_tier",
        ("industry_backed", "academia_large", "academia_medium", "academia_small"),
        n_boot=1000,
    )

    valid_team = idx_df[idx_df["novelty"].notna()].copy()
    decomp_team = kitagawa_with_bootstrap(
        valid_team[valid_team["year"].isin([2019, 2020, 2021])],
        valid_team[valid_team["year"].isin([2024, 2025, 2026])],
        "team_tier",
        ("small", "medium", "large"),
        n_boot=1000,
    )

    results = {
        "model": "allenai/specter2_base",
        "total_encoded_papers": int(n_total),
        "yearly_breadth_2018_2026": yearly_breadth,
        "yearly_novelty_by_team_2018_2026": yearly_novelty_team,
        "yearly_novelty_by_resource_2020_2026": yearly_novelty_resource,
        "top5_breakout_by_resource": top5_summary,
        "welch_t_test_2024_2026_academia_small_vs_large": t_test_small_vs_large,
        "kitagawa_resource_2020_2021_vs_2024_2026": decomp_resource,
        "kitagawa_team_2019_2021_vs_2024_2026": decomp_team,
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Write Markdown Report
    lines = [
        "# ACL Anthology `SPECTER2` 全量 GPU 语义升级实证报告 (2018–2026)",
        "",
        f"- 编码模型: **`allenai/specter2_base`** (768 维 L2 归一化，零抽样全量计算)",
        f"- 编码论文总数 (含摘要 `main_top + findings`): **{n_total:,}**",
        "",
        "## 1. 精确年度语义生态位宽度与 2 年即时新颖度 (2018–2026)",
        "| 年份 | 论文数 | 精确成对生态位宽度 | 质心平均距离 | 全体新颖度 | 小团队新颖度 | 大团队新颖度 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y in [str(yr) for yr in range(2018, 2027)]:
        b = yearly_breadth[y]
        n = yearly_novelty_team[y]
        lines.append(
            f"| {y} | {b['n_papers']:,} | {b['exact_pairwise_breadth']} | {b['mean_dist_to_centroid']} | "
            f"{n['novelty_all']} | {n['novelty_small']} | {n['novelty_large']} |"
        )

    lines.extend(
        [
            "",
            "## 2. 2024–2026 前沿突破型论文 (Top 5% 高新颖度) 命中率对比",
            "| 资源层级 | 2024–2026 样本数 | Top 5% 命中率 | 相对优势 (Lift) | 平均新颖度 |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for rt, d in top5_summary["2024_2026"].items():
        lines.append(
            f"| {rt} | {d['count']:,} | {d['top5_hit_rate_pct']}% | {d['lift_vs_5pct']}x | {d['mean_novelty']} |"
        )

    tt = t_test_small_vs_large
    lines.extend(
        [
            "",
            f"- **Welch's t-test (`academia_small` vs `academia_large`, 2024–2026)**: "
            f"diff = **{tt['diff']}**, t = **{tt['t_stat']}**, p = **{tt['p_value']:.3e}**, Cohen's d = **{tt['cohens_d']}**",
            "",
            "## 3. Kitagawa 结构分解 + 1,000 次 Bootstrap 95% 置信区间",
            "### (A) 按 4 组 OpenAlex 资源层级 (2020–2021 vs 2024–2026)",
            f"- `delta_novelty`: **{decomp_resource['delta_novelty']}** (95% CI: {decomp_resource['delta_novelty_95ci']})",
            f"- 生态结构效应 (资源集中化): **{decomp_resource['composition_effect']}** (95% CI: {decomp_resource['composition_effect_95ci']}, 占比 {decomp_resource['composition_share_pct']}%)",
            f"- 群体内行为效应 (工具同质化): **{decomp_resource['behavioral_effect']}** (95% CI: {decomp_resource['behavioral_effect_95ci']}, 占比 {decomp_resource['behavioral_share_pct']}%)",
            "",
            "### (B) 按 3 组团队规模 (2019–2021 vs 2024–2026)",
            f"- `delta_novelty`: **{decomp_team['delta_novelty']}** (95% CI: {decomp_team['delta_novelty_95ci']})",
            f"- 生态结构效应: **{decomp_team['composition_effect']}** (95% CI: {decomp_team['composition_effect_95ci']}, 占比 {decomp_team['composition_share_pct']}%)",
            f"- 群体内行为效应: **{decomp_team['behavioral_effect']}** (95% CI: {decomp_team['behavioral_effect_95ci']}, 占比 {decomp_team['behavioral_share_pct']}%)",
        ]
    )

    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Analyze-SPECTER2] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
