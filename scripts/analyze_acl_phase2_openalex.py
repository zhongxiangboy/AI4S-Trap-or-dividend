from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase2_openalex_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase2_openalex_report.md"


def compute_embeddings(texts: list[str], n_components: int = 128) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    vec = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=3,
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    emb = svd.fit_transform(X)
    return normalize(emb, norm="l2").astype(np.float32)


def assign_resource_tier(row: pd.Series) -> str:
    if int(row["has_company_inst"]) == 1:
        return "industry_backed"
    ts = int(row["team_size"])
    if ts >= 6:
        return "academia_large"
    if ts >= 4:
        return "academia_medium"
    return "academia_small"


def run_coverage_table(df: pd.DataFrame) -> dict:
    sub = df[df["year"].between(2020, 2026)]
    out = {}
    for y, g in sub.groupby("year"):
        n_total = len(g)
        n_doi = int((g["doi_norm"].fillna("") != "").sum())
        matched = g[g["oa_matched"] == 1]
        n_match = len(matched)
        n_inst = int((matched["inst_types"].fillna("") != "").sum())
        n_comp = int((matched["has_company_inst"] == 1).sum())
        n_fund = int((matched["has_funding"] == 1).sum())
        out[str(int(y))] = {
            "total_top_papers": int(n_total),
            "with_doi": n_doi,
            "oa_matched": int(n_match),
            "match_rate_of_doi_pct": round(n_match / max(1, n_doi) * 100, 2),
            "inst_complete_pct_of_matched": round(n_inst / max(1, n_match) * 100, 2),
            "company_inst_pct_of_matched": round(n_comp / max(1, n_match) * 100, 2),
            "funding_pct_of_matched": round(n_fund / max(1, n_match) * 100, 2),
        }
    return out


def run_resource_stratification(ana: pd.DataFrame) -> dict:
    tiers = ("industry_backed", "academia_large", "academia_medium", "academia_small")
    share_by_year = {}
    for y, g in ana[ana["year"].between(2020, 2026)].groupby("year"):
        n = len(g)
        share_by_year[str(int(y))] = {
            "count": int(n),
            **{t: round(float((g["resource_tier"] == t).mean() * 100), 2) for t in tiers},
        }

    recent = ana[ana["year"].between(2023, 2026)]
    recent_fwci = ana[ana["year"].between(2023, 2025)]
    recent_compare = {}
    for t in tiers:
        g = recent[recent["resource_tier"] == t]
        g_fwci = recent_fwci[recent_fwci["resource_tier"] == t]
        fwci_vals = g_fwci["fwci"].dropna()
        cites = g_fwci["cited_by_count"].dropna()
        recent_compare[t] = {
            "count": int(len(g)),
            "fwci_window": "2023-2025",
            "fwci_count": int(len(fwci_vals)),
            "has_compute_heavy_pct": round(float(g["has_compute_heavy"].mean() * 100), 2),
            "has_open_llm_pct": round(float(g["has_open_llm"].mean() * 100), 2),
            "has_closed_api_pct": round(float(g["has_closed_api"].mean() * 100), 2),
            "has_prompt_eval_pct": round(float(g["has_prompt_eval"].mean() * 100), 2),
            "mean_fwci": round(float(fwci_vals.mean()), 3) if len(fwci_vals) else None,
            "median_fwci": round(float(fwci_vals.median()), 3) if len(fwci_vals) else None,
            "mean_citations": round(float(cites.mean()), 2) if len(cites) else None,
        }

    return {
        "resource_share_2020_2026": share_by_year,
        "recent_2023_2026_by_resource_tier": recent_compare,
    }


def run_disambiguated_attrition(ana: pd.DataFrame) -> dict:
    author_years: dict[str, set[int]] = defaultdict(set)
    author_year_tiers: dict[tuple[str, int], set[str]] = defaultdict(set)

    for row in ana[["year", "resource_tier", "oa_author_ids"]].itertuples(index=False):
        y = int(row.year)
        rt = row.resource_tier
        for aid in str(row.oa_author_ids or "").split("; "):
            aid = aid.strip()
            if aid:
                author_years[aid].add(y)
                author_year_tiers[(aid, y)].add(rt)

    cohort_out = {}
    for t in range(2020, 2025):
        # Authors active in year t
        active_t = [aid for (aid, yr) in author_year_tiers.keys() if yr == t]
        small_only = [aid for aid in active_t if author_year_tiers[(aid, t)] == {"academia_small"}]
        acad_large = [aid for aid in active_t if "academia_large" in author_year_tiers[(aid, t)]]
        ind_backed = [aid for aid in active_t if "industry_backed" in author_year_tiers[(aid, t)]]

        def calc_attr(aids: list[str]) -> float:
            if not aids:
                return 0.0
            exited = sum(
                1 for a in aids if (t + 1) not in author_years[a] and (t + 2) not in author_years[a]
            )
            return round(exited / len(aids) * 100, 2)

        # Track migration of surviving academia_small authors into large/industry in t+1..t+2
        survivors_small = [
            a for a in small_only if (t + 1) in author_years[a] or (t + 2) in author_years[a]
        ]
        migrated = 0
        for a in survivors_small:
            future_tiers = author_year_tiers.get((a, t + 1), set()) | author_year_tiers.get((a, t + 2), set())
            if "academia_large" in future_tiers or "industry_backed" in future_tiers:
                migrated += 1

        s_attr = calc_attr(small_only)
        i_attr = calc_attr(ind_backed)
        cohort_out[str(t)] = {
            "academia_small_only_n": len(small_only),
            "academia_small_only_2yr_attrition_pct": s_attr,
            "academia_large_n": len(acad_large),
            "academia_large_2yr_attrition_pct": calc_attr(acad_large),
            "industry_backed_n": len(ind_backed),
            "industry_backed_2yr_attrition_pct": i_attr,
            "small_minus_industry_pp": round(s_attr - i_attr, 2),
            "small_survivor_migrated_to_large_or_industry_pct": round(
                migrated / max(1, len(survivors_small)) * 100, 2
            ),
        }

    return cohort_out


def run_resource_novelty_and_decomp(df_all_top: pd.DataFrame, ana: pd.DataFrame) -> dict:
    # Fit embeddings on all top venues with abstract (2016-2026) so history pool is complete
    pool_df = df_all_top[df_all_top["has_abstract"] == 1].copy().reset_index(drop=True)
    texts = (pool_df["title"].fillna("") + ". " + pool_df["abstract"].fillna("")).tolist()
    print(f"[Phase2] Computing TF-IDF+SVD embeddings on {len(texts):,} abstracts...")
    emb = compute_embeddings(texts, n_components=128)

    # Map id -> row index in pool_df
    id_to_idx = {pid: idx for idx, pid in enumerate(pool_df["id"])}
    ana_abs = ana[(ana["has_abstract"] == 1) & (ana["id"].isin(id_to_idx))].copy()

    rng = np.random.default_rng(42)
    tiers = ("industry_backed", "academia_large", "academia_medium", "academia_small")
    nov_records = []

    for y in range(2020, 2027):
        idx_hist = pool_df.index[pool_df["year"].isin([y - 2, y - 1])].to_numpy()
        sub_y = ana_abs[ana_abs["year"] == y]
        if len(sub_y) == 0 or len(idx_hist) == 0:
            continue
        if len(sub_y) > 3000:
            sub_y = sub_y.sample(n=3000, random_state=42)

        q_indices = np.array([id_to_idx[pid] for pid in sub_y["id"]], dtype=int)
        E_q = emb[q_indices]
        E_h = emb[idx_hist]
        k = min(10, len(idx_hist))
        novelties = np.empty(len(q_indices), dtype=np.float32)

        for start in range(0, len(q_indices), 512):
            end = min(start + 512, len(q_indices))
            sims = E_q[start:end] @ E_h.T
            top_k = np.partition(sims, -k, axis=1)[:, -k:]
            novelties[start:end] = 1.0 - top_k.mean(axis=1)

        for rt, nov in zip(sub_y["resource_tier"], novelties):
            nov_records.append((y, rt, float(nov)))

    ndf = pd.DataFrame(nov_records, columns=["year", "resource_tier", "novelty"])
    pre_nov = ndf[ndf["year"].isin([2020, 2021])]
    post_nov = ndf[ndf["year"].isin([2024, 2025, 2026])]
    pre_pop = ana[ana["year"].isin([2020, 2021])]
    post_pop = ana[ana["year"].isin([2024, 2025, 2026])]

    v0_total = 0.0
    v1_total = 0.0
    comp_total = 0.0
    behav_total = 0.0
    by_tier = {}

    for t in tiers:
        w0 = float((pre_pop["resource_tier"] == t).mean())
        w1 = float((post_pop["resource_tier"] == t).mean())
        v0 = float(pre_nov[pre_nov["resource_tier"] == t]["novelty"].mean())
        v1 = float(post_nov[post_nov["resource_tier"] == t]["novelty"].mean())
        v0_total += w0 * v0
        v1_total += w1 * v1
        c_t = (w1 - w0) * v0
        b_t = w1 * (v1 - v0)
        comp_total += c_t
        behav_total += b_t

        by_tier[t] = {
            "share_pre_2020_2021_pct": round(w0 * 100, 2),
            "share_post_2024_2026_pct": round(w1 * 100, 2),
            "novelty_pre": round(v0, 5),
            "novelty_post": round(v1, 5),
            "composition_contrib": round(c_t, 6),
            "behavioral_contrib": round(b_t, 6),
        }

    delta_v = v1_total - v0_total
    return {
        "period_pre": "2020-2021",
        "period_post": "2024-2026",
        "novelty_pre_weighted": round(v0_total, 5),
        "novelty_post_weighted": round(v1_total, 5),
        "delta_novelty": round(delta_v, 6),
        "composition_effect_total": round(comp_total, 6),
        "behavioral_effect_total": round(behav_total, 6),
        "composition_share_pct": round(comp_total / delta_v * 100, 2) if abs(delta_v) > 1e-9 else None,
        "behavioral_share_pct": round(behav_total / delta_v * 100, 2) if abs(delta_v) > 1e-9 else None,
        "by_resource_tier": by_tier,
    }


def write_report(results: dict) -> None:
    lines = [
        "# ACL Anthology Phase 2 (OpenAlex 资源分层与精准消歧) 实证报告",
        "",
        f"- 顶会核心子集总行数: **{results['overview']['total_top_rows']:,}**",
        f"- OpenAlex 匹配且含机构信息 (2020–2026 分析集): **{results['overview']['analyzed_rows_2020_2026']:,}**",
        "",
        "## 1. OpenAlex 匹配与字段覆盖度 (2020–2026)",
        "| 年份 | 顶会总数 | 有 DOI | OpenAlex 匹配率 | 机构完整率 | 含大厂 (`company`) | 含基金资助 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y, d in results["coverage_2020_2026"].items():
        lines.append(
            f"| {y} | {d['total_top_papers']:,} | {d['with_doi']:,} | {d['match_rate_of_doi_pct']}% | "
            f"{d['inst_complete_pct_of_matched']}% | {d['company_inst_pct_of_matched']}% | {d['funding_pct_of_matched']}% |"
        )

    lines.extend(
        [
            "",
            "## 2. 真实资源分层份额演化 (2020–2026)",
            "| 年份 | 样本数 | `industry_backed` | `academia_large` | `academia_medium` | `academia_small` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for y, d in results["stratification"]["resource_share_2020_2026"].items():
        lines.append(
            f"| {y} | {d['count']:,} | {d['industry_backed']}% | {d['academia_large']}% | {d['academia_medium']}% | {d['academia_small']}% |"
        )

    lines.extend(
        [
            "",
            "### 2023–2026 不同资源层级 AI 信号与影响力 (FWCI 限制在 2023–2025)",
            "| 资源层级 | 样本数 | 重算力词 | 开源 LLM | 闭源 API | Prompt/评测 | 平均 FWCI | 中位 FWCI |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for t, d in results["stratification"]["recent_2023_2026_by_resource_tier"].items():
        lines.append(
            f"| {t} | {d['count']:,} | {d['has_compute_heavy_pct']}% | {d['has_open_llm_pct']}% | "
            f"{d['has_closed_api_pct']}% | {d['has_prompt_eval_pct']}% | {d['mean_fwci']} | {d['median_fwci']} |"
        )

    lines.extend(
        [
            "",
            "## 3. 精准消歧作者 (`oa_author_ids`) 2 年顶会退出率 (2020–2024 队列)",
            "| 队列 | 纯学术小团队人数 | 小团队退出率 | 学术大团队退出率 | 工业界背景退出率 | 小团队-工业界差值 | 小团队幸存者转向大团队/工业界比例 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for y, d in results["disambiguated_attrition"].items():
        lines.append(
            f"| {y} | {d['academia_small_only_n']:,} | {d['academia_small_only_2yr_attrition_pct']}% | "
            f"{d['academia_large_2yr_attrition_pct']}% | {d['industry_backed_2yr_attrition_pct']}% | "
            f"{d['small_minus_industry_pp']} pp | {d['small_survivor_migrated_to_large_or_industry_pct']}% |"
        )

    dec = results["novelty_and_decomposition"]
    lines.extend(
        [
            "",
            "## 4. 四组资源分层下的新颖度与 Kitagawa 结构分解 (2020–2021 vs 2024–2026)",
            f"- 加权新颖度变化 `delta_novelty`: **{dec['delta_novelty']}**",
            f"- 生态结构效应 (资源集中化贡献): **{dec['composition_effect_total']}** ({dec['composition_share_pct']}%)",
            f"- 群体内行为效应 (工具同质化贡献): **{dec['behavioral_effect_total']}** ({dec['behavioral_share_pct']}%)",
            "",
            "| 资源层级 | 2020–2021 份额 | 2024–2026 份额 | 2020–2021 新颖度 | 2024–2026 新颖度 |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for t, d in dec["by_resource_tier"].items():
        lines.append(
            f"| {t} | {d['share_pre_2020_2021_pct']}% | {d['share_post_2024_2026_pct']}% | {d['novelty_pre']} | {d['novelty_post']} |"
        )

    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ENRICHED_CSV_PATH)

    coverage = run_coverage_table(df)
    ana = df[
        (df["year"].between(2020, 2026))
        & (df["oa_matched"] == 1)
        & (df["inst_types"].fillna("") != "")
    ].copy()
    ana["resource_tier"] = ana.apply(assign_resource_tier, axis=1)

    strat = run_resource_stratification(ana)
    attr = run_disambiguated_attrition(ana)
    decomp = run_resource_novelty_and_decomp(df, ana)

    results = {
        "overview": {
            "total_top_rows": int(len(df)),
            "analyzed_rows_2020_2026": int(len(ana)),
        },
        "coverage_2020_2026": coverage,
        "stratification": strat,
        "disambiguated_attrition": attr,
        "novelty_and_decomposition": decomp,
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    write_report(results)
    print(f"[Phase2] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
