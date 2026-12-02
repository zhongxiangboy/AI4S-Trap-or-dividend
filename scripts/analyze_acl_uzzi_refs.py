from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
REFS_CACHE_JSONL = BASE_DIR / "data" / "openalex_acl_refs_sample.jsonl"
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
PHASE3_FEAT_CSV = BASE_DIR / "data" / "acl_top_phase3_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase4_uzzi_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase4_uzzi_report.md"


def norm_doi(doi: str) -> str:
    if not isinstance(doi, str):
        return ""
    s = doi.strip().lower()
    if not s:
        return ""
    return re.sub(r"^https?://doi\.org/", "", s)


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
    if n1 < 2 or n2 < 2:
        return {"n_group1": int(n1), "n_group2": int(n2), "error": "insufficient_n"}
    m1, m2 = float(a.mean()), float(b.mean())
    v1, v2 = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    t_stat = (m1 - m2) / max(se, 1e-12)
    pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(1, n1 + n2 - 2))
    cohens_d = (m1 - m2) / max(pooled_sd, 1e-12)
    p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {
        "n_group1": int(n1),
        "n_group2": int(n2),
        "mean_group1": round(m1, 4),
        "mean_group2": round(m2, 4),
        "diff": round(m1 - m2, 4),
        "t_stat": round(t_stat, 3),
        "p_value": p_val,
        "cohens_d": round(cohens_d, 4),
    }


def pearson_corr(x: np.ndarray, y: np.ndarray) -> dict:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = len(xv)
    if n < 5:
        return {"n": int(n), "r": None, "p_value": None}
    xd = xv - xv.mean()
    yd = yv - yv.mean()
    r = float(np.sum(xd * yd) / max(1e-12, math.sqrt(float(np.sum(xd ** 2) * np.sum(yd ** 2)))))
    r = max(-0.999999, min(0.999999, r))
    t_val = r * math.sqrt((n - 2) / (1.0 - r * r))
    p_val = float(math.erfc(abs(t_val) / math.sqrt(2.0)))
    return {"n": int(n), "r": round(r, 4), "t_stat": round(t_val, 3), "p_value": p_val}


def load_refs_jsonl(path: Path) -> dict[str, list[str]]:
    refs_by_doi: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for w in rec.get("results") or []:
                dn = norm_doi(w.get("doi") or "")
                rw = w.get("referenced_works") or []
                if dn and rw:
                    # Deduplicate while preserving order
                    refs_by_doi[dn] = list(dict.fromkeys(rw))
    return refs_by_doi


def compute_bib_coupling_breadth(ref_lists: list[list[str]], m_draw: int = 300, r_reps: int = 20) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    n_avail = len(ref_lists)
    m = min(m_draw, n_avail)
    mean_sims = []

    for _ in range(r_reps):
        idxs = rng.choice(n_avail, size=m, replace=False)
        sub = [ref_lists[i] for i in idxs]
        # Build sparse binary normalized matrix via dict -> dense/dot
        vocab = {}
        for rl in sub:
            for ref in rl:
                if ref not in vocab:
                    vocab[ref] = len(vocab)
        # Use float32 matrix (300 x ~7000 is only ~8 MB)
        mat = np.zeros((m, len(vocab)), dtype=np.float32)
        for i, rl in enumerate(sub):
            for ref in rl:
                mat[i, vocab[ref]] = 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat /= norms
        sim_mat = mat @ mat.T
        mean_sim = float((sim_mat.sum() - m) / max(1, m * (m - 1)))
        mean_sims.append(mean_sim)

    avg_sim = float(np.mean(mean_sims))
    return avg_sim, 1.0 - avg_sim


def compute_uzzi_year(df_y: pd.DataFrame, fixed_n: int = 400) -> tuple[dict, pd.DataFrame]:
    # Sample fixed_n papers for strict cross-year comparability of hypergeometric z-scores
    if len(df_y) > fixed_n:
        sub = df_y.sample(n=fixed_n, random_state=42).copy().reset_index(drop=True)
    else:
        sub = df_y.copy().reset_index(drop=True)

    N = len(sub)
    ref_lists = sub["ref_list"].tolist()
    ref_deg = Counter()
    for rl in ref_lists:
        ref_deg.update(rl)

    # Keep references cited >= 2 times in this fixed_n pool
    eligible = {r for r, c in ref_deg.items() if c >= 2}

    co_obs: Counter[tuple[str, str]] = Counter()
    paper_pairs: list[list[tuple[str, str]]] = []
    for rl in ref_lists:
        elig_r = sorted([r for r in rl if r in eligible])
        pairs = list(combinations(elig_r, 2))
        paper_pairs.append(pairs)
        co_obs.update(pairs)

    # Hypergeometric z-score for every observed pair
    z_map: dict[tuple[str, str], float] = {}
    for pair, obs in co_obs.items():
        a, b = pair
        da = ref_deg[a]
        db = ref_deg[b]
        mu = (da * db) / N
        var = (da * db * (N - da) * (N - db)) / (N * N * max(1, N - 1))
        sd = math.sqrt(max(var, 1e-12))
        z_map[pair] = (obs - mu) / sd

    z10_vals = []
    z50_vals = []
    pop_vals = []
    n_pairs_list = []

    for rl, pairs in zip(ref_lists, paper_pairs):
        n_pairs_list.append(len(pairs))
        pop_vals.append(float(np.mean([ref_deg[r] for r in rl])) if rl else np.nan)
        if len(pairs) >= 5:
            zs = np.array([z_map[p] for p in pairs], dtype=np.float64)
            z10_vals.append(float(np.percentile(zs, 10)))
            z50_vals.append(float(np.median(zs)))
        else:
            z10_vals.append(np.nan)
            z50_vals.append(np.nan)

    sub["n_eligible_pairs"] = n_pairs_list
    sub["uzzi_z10"] = z10_vals
    sub["uzzi_z50"] = z50_vals
    sub["mean_ref_popularity"] = pop_vals

    valid = sub[sub["uzzi_z10"].notna()]
    mean_sim, cit_breadth = compute_bib_coupling_breadth(df_y["ref_list"].tolist(), m_draw=300, r_reps=20)

    year_stats = {
        "n_pool": int(N),
        "n_with_ge5_pairs": int(len(valid)),
        "valid_coverage_pct": round(len(valid) / max(1, N) * 100, 2),
        "mean_bib_coupling_sim": round(mean_sim, 5),
        "citation_breadth": round(cit_breadth, 5),
        "mean_uzzi_z10": round(float(valid["uzzi_z10"].mean()), 4) if len(valid) else None,
        "median_uzzi_z10": round(float(valid["uzzi_z10"].median()), 4) if len(valid) else None,
        "mean_uzzi_z50": round(float(valid["uzzi_z50"].mean()), 4) if len(valid) else None,
        "mean_ref_popularity": round(float(sub["mean_ref_popularity"].mean()), 4),
    }
    return year_stats, sub


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    refs_by_doi = load_refs_jsonl(REFS_CACHE_JSONL)

    enriched = pd.read_csv(ENRICHED_CSV_PATH)
    enriched["doi_norm"] = enriched["doi"].fillna("").apply(norm_doi)
    enriched["resource_tier"] = enriched.apply(assign_resource_tier, axis=1)

    p3 = pd.read_csv(PHASE3_FEAT_CSV)
    p3_map = p3[["id", "norm_novelty", "topic_id"]].drop_duplicates(subset=["id"])
    df = enriched.merge(p3_map, on="id", how="left")

    df = df[df["doi_norm"].isin(refs_by_doi) & df["year"].between(2018, 2026)].copy()
    df["ref_list"] = df["doi_norm"].map(refs_by_doi)

    yearly_summary = {}
    scored_parts = []
    for y in range(2018, 2027):
        df_y = df[df["year"] == y]
        ys, scored_y = compute_uzzi_year(df_y, fixed_n=400)
        yearly_summary[str(y)] = ys
        scored_parts.append(scored_y)

    scored_all = pd.concat(scored_parts, ignore_index=True)

    # 2024-2026 comparison by resource_tier
    post = scored_all[
        (scored_all["year"].isin([2024, 2025, 2026]))
        & (scored_all["resource_tier"] != "unmatched_or_no_inst")
        & (scored_all["uzzi_z10"].notna())
    ].copy()
    p10_thresh = post.groupby("year")["uzzi_z10"].transform(lambda s: np.percentile(s, 10))
    post["is_atypical_bottom10"] = (post["uzzi_z10"] <= p10_thresh).astype(int)

    tier_post = {}
    for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
        g = post[post["resource_tier"] == rt]
        hit = float(g["is_atypical_bottom10"].mean() * 100) if len(g) else 0.0
        tier_post[rt] = {
            "count": int(len(g)),
            "mean_uzzi_z10": round(float(g["uzzi_z10"].mean()), 4) if len(g) else None,
            "mean_uzzi_z50": round(float(g["uzzi_z50"].mean()), 4) if len(g) else None,
            "mean_ref_popularity": round(float(g["mean_ref_popularity"].mean()), 4) if len(g) else None,
            "atypical_bottom10_hit_pct": round(hit, 2),
            "lift_vs_10pct": round(hit / 10.0, 2),
        }

    t_z10_small_vs_large = welch_t_test(
        post[post["resource_tier"] == "academia_small"]["uzzi_z10"].to_numpy(),
        post[post["resource_tier"] == "academia_large"]["uzzi_z10"].to_numpy(),
    )
    t_z10_small_vs_ind = welch_t_test(
        post[post["resource_tier"] == "academia_small"]["uzzi_z10"].to_numpy(),
        post[post["resource_tier"] == "industry_backed"]["uzzi_z10"].to_numpy(),
    )

    # Bimodal correlations (all years 2018-2026 with valid uzzi_z10 and norm_novelty)
    valid_both = scored_all[scored_all["uzzi_z10"].notna() & scored_all["norm_novelty"].notna()].copy()
    corr_atypical = pearson_corr(
        valid_both["norm_novelty"].to_numpy(),
        -valid_both["uzzi_z10"].to_numpy(),
    )
    corr_antipop = pearson_corr(
        valid_both["norm_novelty"].to_numpy(),
        -np.log1p(valid_both["mean_ref_popularity"].to_numpy()),
    )

    results = {
        "yearly_citation_structure_2018_2026": yearly_summary,
        "post_2024_2026_by_resource_tier": tier_post,
        "welch_t_test_uzzi_z10_small_vs_large": t_z10_small_vs_large,
        "welch_t_test_uzzi_z10_small_vs_industry": t_z10_small_vs_ind,
        "bimodal_correlations": {
            "norm_novelty_vs_neg_uzzi_z10": corr_atypical,
            "norm_novelty_vs_neg_log_ref_popularity": corr_antipop,
        },
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = [
        "# ACL Anthology Phase 4 引文结构双模态互证报告 (Uzzi 非典型重组 + 文献耦合)",
        "",
        "## 1. 年度引文结构指标演化 (2018–2026, 每年固定池 $N=400$)",
        "| 年份 | 有效论文 (>=5对) | 覆盖率 | 文献耦合宽度 (`1-sim`) | Uzzi $z_{10}$ 均值 (越低越新颖) | Uzzi $z_{50}$ 均值 (常规性) | 所引文献均被引 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y, d in yearly_summary.items():
        lines.append(
            f"| {y} | {d['n_with_ge5_pairs']}/{d['n_pool']} | {d['valid_coverage_pct']}% | "
            f"{d['citation_breadth']} | {d['mean_uzzi_z10']} | {d['mean_uzzi_z50']} | {d['mean_ref_popularity']} |"
        )

    lines.extend(
        [
            "",
            "## 2. 2024–2026 不同资源层级引文非典型新颖度对比",
            "| 资源层级 | 有效样本 | Uzzi $z_{10}$ 均值 | Uzzi $z_{50}$ 均值 | 所引文献均被引 | 非典型突破 (Bottom 10%) 命中率 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
        d = tier_post[rt]
        lines.append(
            f"| {rt} | {d['count']} | {d['mean_uzzi_z10']} | {d['mean_uzzi_z50']} | "
            f"{d['mean_ref_popularity']} | {d['atypical_bottom10_hit_pct']}% ({d['lift_vs_10pct']}x) |"
        )

    lines.extend(
        [
            "",
            f"- **Welch's t-test (`uzzi_z10`, `academia_small` vs `academia_large`)**: diff = **{t_z10_small_vs_large.get('diff')}**, t = **{t_z10_small_vs_large.get('t_stat')}**, p = **{t_z10_small_vs_large.get('p_value'):.3e}**",
            f"- **Welch's t-test (`uzzi_z10`, `academia_small` vs `industry_backed`)**: diff = **{t_z10_small_vs_ind.get('diff')}**, t = **{t_z10_small_vs_ind.get('t_stat')}**, p = **{t_z10_small_vs_ind.get('p_value'):.3e}**",
            "",
            "## 3. 文本语义 vs 引文结构双模态一致性检验",
            f"- `SPECTER2 norm_novelty` vs `-uzzi_z10` (引文非典型重组度): **r = {corr_atypical['r']}** (N={corr_atypical['n']}, t={corr_atypical['t_stat']}, p={corr_atypical['p_value']:.3e})",
            f"- `SPECTER2 norm_novelty` vs `-log1p(ref_popularity)` (反热门跟风度): **r = {corr_antipop['r']}** (N={corr_antipop['n']}, t={corr_antipop['t_stat']}, p={corr_antipop['p_value']:.3e})",
        ]
    )
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Uzzi] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
