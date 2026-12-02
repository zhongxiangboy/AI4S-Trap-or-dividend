from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_acl_phase3_deep import (
    build_design_matrix,
    ols_hc3,
    ols_within_clustered,
    welch_t_test,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
PHASE3_FEAT_CSV = BASE_DIR / "data" / "acl_top_phase3_features.csv"
EMB_NPY_PATH = BASE_DIR / "data" / "acl_top_specter2_emb.npy"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase5_robustness_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase5_robustness_report.md"

RE_PROMPT_EVAL_STRICT = re.compile(
    r"\b(prompt(?:s|ed|ing)?|zero-shot|few-shot|in-context learning|chain-of-thought|benchmark(?:s|ing)?|leaderboard(?:s)?)\b",
    re.IGNORECASE,
)


def _cluster_meat(Xe: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, int]:
    df_c = pd.DataFrame(Xe)
    df_c["_cid"] = ids
    sums = df_c.groupby("_cid", sort=False).sum().to_numpy(dtype=np.float64)
    return sums.T @ sums, int(len(sums))


def ols_within_twoway_clustered(
    X: np.ndarray,
    y: np.ndarray,
    author_ids: np.ndarray,
    paper_ids: np.ndarray,
    col_names: list[str],
    report_cols: list[str],
) -> dict:
    """Within-author demeaning with Cameron-Gelbach-Miller (2011) two-way clustered SEs."""
    df_tmp = pd.DataFrame(X, columns=col_names)
    df_tmp["_y"] = y
    df_tmp["_aid"] = author_ids
    means = df_tmp.groupby("_aid", sort=False).transform("mean")
    X_dm = (df_tmp[col_names] - means[col_names]).to_numpy(dtype=np.float64)
    y_dm = (df_tmp["_y"] - means["_y"]).to_numpy(dtype=np.float64)

    n, k = X_dm.shape
    XtX_inv = np.linalg.pinv(X_dm.T @ X_dm)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta
    Xe = X_dm * resid[:, None]

    meat_a, n_a = _cluster_meat(Xe, author_ids)
    meat_p, n_p = _cluster_meat(Xe, paper_ids)
    ap_ids = np.char.add(author_ids.astype(str), np.char.add("|", paper_ids.astype(str)))
    meat_ap, n_ap = _cluster_meat(Xe, ap_ids)

    dof_a = (n_a / max(1, n_a - 1)) * ((n - 1) / max(1, n - k - n_a))
    dof_p = (n_p / max(1, n_p - 1)) * ((n - 1) / max(1, n - k - n_a))
    dof_ap = (n_ap / max(1, n_ap - 1)) * ((n - 1) / max(1, n - k - n_a))

    vcov_a = dof_a * (XtX_inv @ meat_a @ XtX_inv)
    vcov_p = dof_p * (XtX_inv @ meat_p @ XtX_inv)
    vcov_ap = dof_ap * (XtX_inv @ meat_ap @ XtX_inv)
    vcov_2w = vcov_a + vcov_p - vcov_ap

    se_a = np.sqrt(np.maximum(np.diag(vcov_a), 1e-18))
    se_p = np.sqrt(np.maximum(np.diag(vcov_p), 1e-18))
    se_2w = np.sqrt(np.maximum(np.diag(vcov_2w), 1e-18))

    coefs = {}
    name_to_idx = {c: i for i, c in enumerate(col_names)}
    for c in report_cols:
        if c not in name_to_idx:
            continue
        j = name_to_idx[c]
        b = float(beta[j])
        s2 = float(se_2w[j])
        t2 = b / s2
        p2 = float(math.erfc(abs(t2) / math.sqrt(2.0)))
        coefs[c] = {
            "coef": round(b, 5),
            "se_author": round(float(se_a[j]), 5),
            "se_paper": round(float(se_p[j]), 5),
            "se_twoway": round(s2, 5),
            "t_twoway": round(t2, 3),
            "p_twoway": p2,
        }
    return {"n_obs": int(n), "n_authors": n_a, "n_papers": n_p, "coefficients": coefs}


def run_r1_mature_fwci(df: pd.DataFrame) -> dict:
    """R1: Mature 4-year citation window (2020-2022) & 2020-2024 FWCI regressions."""
    print("[R1] Running Mature FWCI window robustness (2020-2022 & 2020-2024)...", flush=True)
    sub = df[(df["year"].between(2020, 2025)) & (df["resource_tier"] != "unmatched_or_no_inst") & (df["fwci"].notna())].copy()
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    sub["log_fwci"] = np.log1p(sub["fwci"].clip(lower=0))
    sub["post_2023"] = (sub["year"] >= 2023).astype(np.float64)
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub[f"rt_{rt}"] = (sub["resource_tier"] == rt).astype(np.float64)

    rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]
    ctrl_cols = ["has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]
    cols_4b = ["z_novelty"] + rt_cols + ctrl_cols

    out = {}
    for label, yr_hi in [("2020_2022_mature4yr", 2022), ("2020_2024", 2024)]:
        w = sub[sub["year"] <= yr_hi].copy()
        tier_stats = {}
        for rt in ("academia_small", "academia_medium", "academia_large", "industry_backed"):
            vals = w[w["resource_tier"] == rt]["fwci"]
            tier_stats[rt] = {
                "n": int(len(vals)),
                "median_fwci": round(float(vals.median()), 3),
                "mean_fwci": round(float(vals.mean()), 3),
            }
        X_b, names_b = build_design_matrix(w, cols_4b, ["year", "venue_tier", "topic_id"], add_intercept=True)
        res_4b = ols_hc3(X_b, w["log_fwci"].to_numpy(dtype=np.float64), names_b, cols_4b)

        # Within-author FE 2B on restricted window
        rows = []
        for r in w[["id", "year", "venue_tier", "topic_id", "resource_tier", "log_fwci", "oa_author_ids"]].itertuples(index=False):
            for aid in str(r.oa_author_ids or "").split("; "):
                aid = aid.strip()
                if aid:
                    rows.append((aid, r.id, r.year, r.venue_tier, r.topic_id, r.resource_tier, r.log_fwci))
        pan = pd.DataFrame(rows, columns=["author_id", "paper_id", "year", "venue_tier", "topic_id", "resource_tier", "log_fwci"])
        mob_aids = set(pan.groupby("author_id")["resource_tier"].nunique().loc[lambda s: s >= 2].index)
        mob = pan[pan["author_id"].isin(mob_aids)].copy()
        cnt = mob.groupby("author_id")["paper_id"].count()
        mob = mob[mob["author_id"].isin(cnt[cnt >= 2].index)].copy()
        for rt in ("academia_medium", "academia_large", "industry_backed"):
            mob[f"rt_{rt}"] = (mob["resource_tier"] == rt).astype(np.float64)
        X_fe, names_fe = build_design_matrix(mob, rt_cols, ["year", "venue_tier", "topic_id"], add_intercept=False)
        res_fe = ols_within_clustered(X_fe, mob["log_fwci"].to_numpy(dtype=np.float64), mob["author_id"].to_numpy(), names_fe, rt_cols)
        out[label] = {"tier_fwci": tier_stats, "model_4b": res_4b, "author_fe_2b": res_fe}
    return out


def run_r2_pure_education(df: pd.DataFrame) -> dict:
    """R2: Pure university (only_education) vs company_affiliated subset."""
    print("[R2] Running Pure University (only_education) subset robustness...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["oa_matched"] == 1) & (df["inst_types"].fillna("") != "")].copy()

    def pure_tier(row: pd.Series) -> str:
        if int(row["has_company_inst"]) == 1:
            return "company_affiliated"
        types = {x.strip() for x in str(row["inst_types"]).split(";") if x.strip()}
        if types != {"education"}:
            return "other_or_mixed_noncompany"
        ts = int(row["team_size"])
        if ts >= 6:
            return "edu_large"
        if ts >= 4:
            return "edu_medium"
        return "edu_small"

    sub["pure_tier"] = sub.apply(pure_tier, axis=1)
    pure = sub[sub["pure_tier"] != "other_or_mixed_noncompany"].copy()
    pure["z_novelty"] = (pure["norm_novelty"] - pure["norm_novelty"].mean()) / pure["norm_novelty"].std()
    for t in ("edu_medium", "edu_large", "company_affiliated"):
        pure[f"pt_{t}"] = (pure["pure_tier"] == t).astype(np.float64)

    pt_cols = ["pt_edu_medium", "pt_edu_large", "pt_company_affiliated"]
    ctrl_cols = ["has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]
    X_a, names_a = build_design_matrix(pure, pt_cols + ctrl_cols, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4a = ols_hc3(X_a, pure["z_novelty"].to_numpy(dtype=np.float64), names_a, pt_cols + ctrl_cols)

    pure_f = pure[(pure["year"] <= 2025) & (pure["fwci"].notna())].copy()
    pure_f["log_fwci"] = np.log1p(pure_f["fwci"].clip(lower=0))
    pure_f["post_2023"] = (pure_f["year"] >= 2023).astype(np.float64)
    pure_f["z_nov_x_post2023"] = pure_f["z_novelty"] * pure_f["post_2023"]
    pure_f["z_nov_x_edu_large"] = pure_f["z_novelty"] * pure_f["pt_edu_large"]
    pure_f["z_nov_x_company"] = pure_f["z_novelty"] * pure_f["pt_company_affiliated"]
    cols_4c = ["z_novelty"] + pt_cols + ctrl_cols + ["z_nov_x_post2023", "z_nov_x_edu_large", "z_nov_x_company"]
    X_c, names_c = build_design_matrix(pure_f, cols_4c, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4c = ols_hc3(X_c, pure_f["log_fwci"].to_numpy(dtype=np.float64), names_c, cols_4c)

    post = pure[pure["year"].between(2024, 2026)].copy()
    q95 = post.groupby("year")["norm_novelty"].transform(lambda s: s.quantile(0.95))
    post["is_top5"] = (post["norm_novelty"] >= q95).astype(int)
    hit_rates = {
        t: round(float(post[post["pure_tier"] == t]["is_top5"].mean() * 100), 2)
        for t in ("edu_small", "edu_medium", "edu_large", "company_affiliated")
    }
    welch = welch_t_test(
        post[post["pure_tier"] == "edu_small"]["norm_novelty"].to_numpy(),
        post[post["pure_tier"] == "edu_large"]["norm_novelty"].to_numpy(),
    )
    return {
        "n_pure_plus_company_2020_2026": int(len(pure)),
        "n_excluded_mixed_noncompany": int((sub["pure_tier"] == "other_or_mixed_noncompany").sum()),
        "model_4a_pure_edu": res_4a,
        "model_4c_pure_edu": res_4c,
        "top5_hit_rates_2024_2026_pct": hit_rates,
        "welch_edu_small_vs_large_2024_2026": welch,
    }


def run_r3_twoway_fe(df: pd.DataFrame) -> dict:
    """R3: Two-way clustered SEs (author + paper) for Within-Author FE Models 2A & 2B."""
    print("[R3] Running Two-Way Clustered SEs (Author + Paper) for FE Models 2A & 2B...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["log_fwci"] = np.log1p(sub["fwci"].clip(lower=0))
    rows = []
    for r in sub[["id", "year", "venue_tier", "topic_id", "resource_tier", "norm_novelty", "log_fwci", "oa_author_ids"]].itertuples(index=False):
        for aid in str(r.oa_author_ids or "").split("; "):
            aid = aid.strip()
            if aid:
                rows.append((aid, r.id, r.year, r.venue_tier, r.topic_id, r.resource_tier, r.norm_novelty, r.log_fwci))
    panel = pd.DataFrame(rows, columns=["author_id", "paper_id", "year", "venue_tier", "topic_id", "resource_tier", "norm_novelty", "log_fwci"])
    mob_aids = set(panel.groupby("author_id")["resource_tier"].nunique().loc[lambda s: s >= 2].index)
    mob = panel[panel["author_id"].isin(mob_aids)].copy()
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        mob[f"rt_{rt}"] = (mob["resource_tier"] == rt).astype(np.float64)
    rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]

    X_a, names_a = build_design_matrix(mob, rt_cols, ["year", "venue_tier", "topic_id"], add_intercept=False)
    res_2a = ols_within_twoway_clustered(
        X_a, mob["norm_novelty"].to_numpy(dtype=np.float64), mob["author_id"].to_numpy(), mob["paper_id"].to_numpy(), names_a, rt_cols
    )

    mob_f = mob[(mob["year"] <= 2025) & (mob["log_fwci"].notna())].copy()
    cnt = mob_f.groupby("author_id")["paper_id"].count()
    mob_f = mob_f[mob_f["author_id"].isin(cnt[cnt >= 2].index)].copy()
    X_b, names_b = build_design_matrix(mob_f, rt_cols, ["year", "venue_tier", "topic_id"], add_intercept=False)
    res_2b = ols_within_twoway_clustered(
        X_b, mob_f["log_fwci"].to_numpy(dtype=np.float64), mob_f["author_id"].to_numpy(), mob_f["paper_id"].to_numpy(), names_b, rt_cols
    )
    return {"model_2a_twoway": res_2a, "model_2b_twoway": res_2b}


def run_r4_strict_prompt_eval(df: pd.DataFrame) -> dict:
    """R4: Strict has_prompt_eval_strict (excluding generic 'evaluation' and 'survey')."""
    print("[R4] Running Strict has_prompt_eval_strict sensitivity...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    texts = (sub["title"].fillna("") + " " + sub["abstract"].fillna("")).tolist()
    sub["has_prompt_eval_strict"] = [int(bool(RE_PROMPT_EVAL_STRICT.search(t))) for t in texts]
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub[f"rt_{rt}"] = (sub["resource_tier"] == rt).astype(np.float64)

    rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]
    ctrl_cols = ["has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval_strict"]
    X_a, names_a = build_design_matrix(sub, rt_cols + ctrl_cols, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4a = ols_hc3(X_a, sub["z_novelty"].to_numpy(dtype=np.float64), names_a, rt_cols + ctrl_cols)

    sub_f = sub[(sub["year"] <= 2025) & (sub["fwci"].notna())].copy()
    sub_f["log_fwci"] = np.log1p(sub_f["fwci"].clip(lower=0))
    sub_f["post_2023"] = (sub_f["year"] >= 2023).astype(np.float64)
    sub_f["z_nov_x_post2023"] = sub_f["z_novelty"] * sub_f["post_2023"]
    sub_f["z_nov_x_acad_large"] = sub_f["z_novelty"] * sub_f["rt_academia_large"]
    sub_f["z_nov_x_industry"] = sub_f["z_novelty"] * sub_f["rt_industry_backed"]
    cols_4c = ["z_novelty"] + rt_cols + ctrl_cols + ["z_nov_x_post2023", "z_nov_x_acad_large", "z_nov_x_industry"]
    X_c, names_c = build_design_matrix(sub_f, cols_4c, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4c = ols_hc3(X_c, sub_f["log_fwci"].to_numpy(dtype=np.float64), names_c, cols_4c)

    return {
        "orig_prompt_eval_pct": round(float(sub["has_prompt_eval"].mean() * 100), 2),
        "strict_prompt_eval_pct": round(float(sub["has_prompt_eval_strict"].mean() * 100), 2),
        "model_4a_strict": res_4a,
        "model_4c_strict": res_4c,
    }


def run_r5_team_thresholds(df: pd.DataFrame) -> dict:
    """R5: Large academic team threshold sensitivity (>=5, >=6, >=8, >=10)."""
    print("[R5] Running Team-Size Threshold sensitivity (>=5, >=6, >=8, >=10)...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    ctrl_cols = ["has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]
    out = {}
    for L in (5, 6, 8, 10):
        def _tier(r: pd.Series) -> str:
            if int(r["has_company_inst"]) == 1:
                return "industry_backed"
            ts = int(r["team_size"])
            if ts >= L:
                return "academia_large"
            if ts >= 4:
                return "academia_medium"
            return "academia_small"

        sub["tmp_tier"] = sub.apply(_tier, axis=1)
        sh20 = round(float((sub[sub["year"] == 2020]["tmp_tier"] == "academia_large").mean() * 100), 2)
        sh26 = round(float((sub[sub["year"] == 2026]["tmp_tier"] == "academia_large").mean() * 100), 2)
        for rt in ("academia_medium", "academia_large", "industry_backed"):
            sub[f"rt_{rt}"] = (sub["tmp_tier"] == rt).astype(np.float64)
        rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]
        X_a, names_a = build_design_matrix(sub, rt_cols + ctrl_cols, ["year", "venue_tier", "topic_id"], add_intercept=True)
        res_4a = ols_hc3(X_a, sub["z_novelty"].to_numpy(dtype=np.float64), names_a, rt_cols)

        sub_f = sub[(sub["year"] <= 2025) & (sub["fwci"].notna())].copy()
        sub_f["log_fwci"] = np.log1p(sub_f["fwci"].clip(lower=0))
        X_c, names_c = build_design_matrix(sub_f, ["z_novelty"] + rt_cols + ctrl_cols, ["year", "venue_tier", "topic_id"], add_intercept=True)
        res_4b = ols_hc3(X_c, sub_f["log_fwci"].to_numpy(dtype=np.float64), names_c, rt_cols)
        out[f"ge_{L}"] = {
            "share_2020_pct": sh20,
            "share_2026_pct": sh26,
            "model_4a_acad_large": res_4a["coefficients"]["rt_academia_large"],
            "model_4b_acad_large": res_4b["coefficients"]["rt_academia_large"],
        }
    return out


def run_r6_venue_pool_topics(df: pd.DataFrame, emb_t: torch.Tensor) -> dict:
    """R6: Venue stratification (main_top vs findings), uniform M=900 pool, and Topic K in {20,30,40,50}."""
    print("[R6] Running Venue stratification, M=900 uniform pool, and Topic K sensitivity...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub[f"rt_{rt}"] = (sub["resource_tier"] == rt).astype(np.float64)
    rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]
    ctrl_cols = ["has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]

    venue_out = {}
    for vt in ("main_top", "findings"):
        v = sub[sub["venue_tier"] == vt].copy()
        X_a, names_a = build_design_matrix(v, rt_cols + ctrl_cols, ["year", "topic_id"], add_intercept=True)
        res_4a = ols_hc3(X_a, v["z_novelty"].to_numpy(dtype=np.float64), names_a, rt_cols)
        vf = v[(v["year"] <= 2025) & (v["fwci"].notna())].copy()
        vf["log_fwci"] = np.log1p(vf["fwci"].clip(lower=0))
        X_b, names_b = build_design_matrix(vf, ["z_novelty"] + rt_cols + ctrl_cols, ["year", "topic_id"], add_intercept=True)
        res_4b = ols_hc3(X_b, vf["log_fwci"].to_numpy(dtype=np.float64), names_b, rt_cols)
        vpost = v[v["year"].between(2024, 2026)]
        welch = welch_t_test(
            vpost[vpost["resource_tier"] == "academia_small"]["norm_novelty"].to_numpy(),
            vpost[vpost["resource_tier"] == "academia_large"]["norm_novelty"].to_numpy(),
        )
        venue_out[vt] = {"model_4a": res_4a, "model_4b": res_4b, "welch_2024_2026": welch}

    # Uniform M=900 historical pool across all years 2018-2026
    years = df["year"].to_numpy()
    nov_900 = np.full(len(df), np.nan, dtype=np.float32)
    rng = np.random.default_rng(42)
    for y in range(2018, 2027):
        idx_y = np.where(years == y)[0]
        idx_h = np.where((years == y - 2) | (years == y - 1))[0]
        E_y = emb_t[idx_y]
        acc = torch.zeros(len(idx_y), dtype=torch.float32)
        for _ in range(20):
            E_h = emb_t[rng.choice(idx_h, size=900, replace=False)]
            for s in range(0, len(idx_y), 512):
                e = min(s + 512, len(idx_y))
                top_k, _ = torch.topk(E_y[s:e] @ E_h.T, k=10, dim=1)
                acc[s:e] += 1.0 - top_k.mean(dim=1)
        nov_900[idx_y] = (acc / 20.0).numpy()

    valid = ~np.isnan(nov_900) & df["norm_novelty"].notna().to_numpy()
    corr_900_1500 = float(np.corrcoef(nov_900[valid], df.loc[valid, "norm_novelty"].to_numpy())[0, 1])
    yearly_900 = {str(y): round(float(np.nanmean(nov_900[years == y])), 5) for y in (2018, 2020, 2023, 2026)}

    # Topic K sensitivity in {20, 30, 40, 50}
    topic_k_out = {}
    X_np = emb_t.numpy()
    for K in (20, 30, 40, 50):
        rng_k = np.random.default_rng(42)
        centroids = X_np[rng_k.choice(len(X_np), size=K, replace=False)].copy()
        for _ in range(40):
            labels = np.argmax(X_np @ centroids.T, axis=1)
            for k in range(K):
                mask = labels == k
                if mask.any():
                    c = X_np[mask].mean(axis=0)
                    centroids[k] = c / max(float(np.linalg.norm(c)), 1e-12)
        labels = np.argmax(X_np @ centroids.T, axis=1)
        ent = {}
        top5_26 = None
        for y in (2018, 2024, 2026):
            counts = np.bincount(labels[years == y], minlength=K)
            p = counts[counts > 0] / counts.sum()
            h_norm = float(-np.sum(p * np.log(p)) / math.log(K))
            ent[str(y)] = round(h_norm, 4)
            if y == 2026:
                top5_26 = round(float(np.sort(counts / counts.sum())[-5:].sum() * 100), 2)
        topic_k_out[f"K_{K}"] = {"norm_entropy": ent, "top5_share_2026_pct": top5_26}

    return {
        "venue_stratification": venue_out,
        "uniform_pool_m900": {"pearson_r_with_m1500": round(corr_900_1500, 5), "yearly_mean": yearly_900},
        "topic_k_sensitivity": topic_k_out,
    }


def run_r8_temporal_heterogeneity(df: pd.DataFrame) -> dict:
    """R8: Temporal heterogeneity interactions (Team x Post_2023 and AI_signal x Post_2023)."""
    print("[R8] Running Temporal Heterogeneity interactions (Post-2023)...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    sub["post_2023"] = (sub["year"] >= 2023).astype(np.float64)
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub[f"rt_{rt}"] = (sub["resource_tier"] == rt).astype(np.float64)

    inter_cols = []
    for col in ("rt_academia_large", "rt_industry_backed", "has_closed_api", "has_compute_heavy", "has_prompt_eval"):
        ic = f"{col}_x_post2023"
        sub[ic] = sub[col] * sub["post_2023"]
        inter_cols.append(ic)

    base_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed", "has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]
    cols_4a = base_cols + inter_cols
    X_a, names_a = build_design_matrix(sub, cols_4a, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4a = ols_hc3(X_a, sub["z_novelty"].to_numpy(dtype=np.float64), names_a, cols_4a)

    sub_f = sub[(sub["year"] <= 2025) & (sub["fwci"].notna())].copy()
    sub_f["log_fwci"] = np.log1p(sub_f["fwci"].clip(lower=0))
    cols_4b = ["z_novelty"] + base_cols + inter_cols
    X_b, names_b = build_design_matrix(sub_f, cols_4b, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4b = ols_hc3(X_b, sub_f["log_fwci"].to_numpy(dtype=np.float64), names_b, cols_4b)
    return {"model_4a_post2023_interactions": res_4a, "model_4b_post2023_interactions": res_4b}


def run_r9_2026_balance_and_matched_window(df: pd.DataFrame, enr: pd.DataFrame) -> dict:
    """R9: 2026 OpenAlex matching balance, excluding-2026 Model 4A, and 2023-2025 novelty."""
    print("[R9] Running 2026 matching balance, 2020-2025 Model 4A, and 2023-2025 novelty...", flush=True)
    d26 = enr[enr["year"] == 2026]
    bal26 = {}
    for k, g in d26.groupby("oa_matched"):
        ts = g["team_size"]
        bal26["matched" if int(k) == 1 else "unmatched"] = {
            "n": int(len(g)),
            "median_team_size": float(ts.median()),
            "large_ge6_pct": round(float((ts >= 6).mean() * 100), 2),
            "small_le3_pct": round(float((ts <= 3).mean() * 100), 2),
        }

    sub25 = df[(df["year"].between(2020, 2025)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub25["z_novelty"] = (sub25["norm_novelty"] - sub25["norm_novelty"].mean()) / sub25["norm_novelty"].std()
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub25[f"rt_{rt}"] = (sub25["resource_tier"] == rt).astype(np.float64)
    cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed", "has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]
    X_a, names_a = build_design_matrix(sub25, cols, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4a_2025 = ols_hc3(X_a, sub25["z_novelty"].to_numpy(dtype=np.float64), names_a, cols)

    w2325 = sub25[sub25["year"].between(2023, 2025)].copy()
    q95 = w2325.groupby("year")["norm_novelty"].transform(lambda s: s.quantile(0.95))
    w2325["is_top5"] = (w2325["norm_novelty"] >= q95).astype(int)
    hits_2325 = {
        rt: round(float(w2325[w2325["resource_tier"] == rt]["is_top5"].mean() * 100), 2)
        for rt in ("academia_small", "academia_medium", "academia_large", "industry_backed")
    }
    welch_2325 = welch_t_test(
        w2325[w2325["resource_tier"] == "academia_small"]["norm_novelty"].to_numpy(),
        w2325[w2325["resource_tier"] == "academia_large"]["norm_novelty"].to_numpy(),
    )
    return {
        "matching_balance_2026": bal26,
        "model_4a_excl_2026": res_4a_2025,
        "top5_novelty_2023_2025_pct": hits_2325,
        "welch_2023_2025": welch_2325,
    }


def run_r10_fixed_2yr_entry_attrition(enr: pd.DataFrame) -> dict:
    """R10: Symmetric fixed 2-year follow-up attrition for 2020-2024 entry cohorts."""
    print("[R10] Running fixed 2-year entry-cohort attrition (2020-2024)...", flush=True)
    ana = enr[(enr["year"].between(2020, 2026)) & (enr["oa_matched"] == 1) & (enr["inst_types"].fillna("") != "")].copy()
    ana["resource_tier"] = ana.apply(
        lambda r: "industry_backed" if int(r["has_company_inst"]) == 1 else ("academia_large" if int(r["team_size"]) >= 6 else ("academia_medium" if int(r["team_size"]) >= 4 else "academia_small")),
        axis=1,
    )
    author_years: dict[str, set[int]] = {}
    first_info: dict[str, tuple[int, str]] = {}
    for r in ana.sort_values("year")[["year", "resource_tier", "oa_author_ids"]].itertuples(index=False):
        y = int(r.year)
        for aid in str(r.oa_author_ids or "").split("; "):
            aid = aid.strip()
            if not aid:
                continue
            author_years.setdefault(aid, set()).add(y)
            if aid not in first_info:
                first_info[aid] = (y, r.resource_tier)

    by_cohort = {}
    for ey in range(2020, 2025):
        ents = [a for a, (y, _) in first_info.items() if y == ey]
        no_ret = sum(1 for a in ents if (ey + 1) not in author_years[a] and (ey + 2) not in author_years[a])
        by_cohort[str(ey)] = {"n_entrants": len(ents), "fixed_2yr_nonreturn_pct": round(no_ret / max(1, len(ents)) * 100, 2)}

    by_tier = {}
    for rt in ("academia_small", "academia_medium", "academia_large", "industry_backed"):
        ents = [a for a, (y, t) in first_info.items() if 2020 <= y <= 2024 and t == rt]
        no_ret = sum(1 for a in ents if (first_info[a][0] + 1) not in author_years[a] and (first_info[a][0] + 2) not in author_years[a])
        by_tier[rt] = {"n_entrants": len(ents), "fixed_2yr_nonreturn_pct": round(no_ret / max(1, len(ents)) * 100, 2)}

    return {"by_entry_year": by_cohort, "by_entry_tier": by_tier}


def write_report(res: dict) -> None:
    r1, r2, r3, r4, r5, r6 = res["R1_mature_fwci"], res["R2_pure_education"], res["R3_twoway_fe"], res["R4_strict_prompt_eval"], res["R5_team_thresholds"], res["R6_venue_pool_topics"]
    lines = [
        "# Phase 5 Robustness & Sensitivity Battery (R1–R6)",
        "",
        "## R1. Mature 4-Year Citation Window (`2020–2022` & `2020–2024`)",
        f"- `2020–2022` Median FWCI: small={r1['2020_2022_mature4yr']['tier_fwci']['academia_small']['median_fwci']}, large={r1['2020_2022_mature4yr']['tier_fwci']['academia_large']['median_fwci']}, industry={r1['2020_2022_mature4yr']['tier_fwci']['industry_backed']['median_fwci']}",
        f"- `2020–2022` Model 4B `academia_large`: coef={r1['2020_2022_mature4yr']['model_4b']['coefficients']['rt_academia_large']['coef']}, p={r1['2020_2022_mature4yr']['model_4b']['coefficients']['rt_academia_large']['p']:.2e}",
        f"- `2020–2022` Author FE 2B `academia_large`: coef={r1['2020_2022_mature4yr']['author_fe_2b']['coefficients']['rt_academia_large']['coef']}, p={r1['2020_2022_mature4yr']['author_fe_2b']['coefficients']['rt_academia_large']['p']:.2e}",
        "",
        "## R2. Pure University (`only_education`) Subset",
        f"- Excluded mixed non-company papers: {r2['n_excluded_mixed_noncompany']:,}; Retained pure edu + company: {r2['n_pure_plus_company_2020_2026']:,}",
        f"- `Model 4A` `edu_large`: coef={r2['model_4a_pure_edu']['coefficients']['rt_edu_large']['coef'] if 'rt_edu_large' in r2['model_4a_pure_edu']['coefficients'] else r2['model_4a_pure_edu']['coefficients']['pt_edu_large']['coef']}",
        f"- `2024–2026` Top-5% hit rates: {r2['top5_hit_rates_2024_2026_pct']}",
        f"- `2024–2026` Welch `edu_small` vs `edu_large`: t={r2['welch_edu_small_vs_large_2024_2026']['t_stat']}, p={r2['welch_edu_small_vs_large_2024_2026']['p_value']:.2e}",
        "",
        "## R3. Two-Way Clustered SEs (Author + Paper) for Within-Author FE",
        f"- `Model 2A` `academia_large`: coef={r3['model_2a_twoway']['coefficients']['rt_academia_large']['coef']}, se_twoway={r3['model_2a_twoway']['coefficients']['rt_academia_large']['se_twoway']}, p_twoway={r3['model_2a_twoway']['coefficients']['rt_academia_large']['p_twoway']:.4f}",
        f"- `Model 2A` `industry_backed`: coef={r3['model_2a_twoway']['coefficients']['rt_industry_backed']['coef']}, se_twoway={r3['model_2a_twoway']['coefficients']['rt_industry_backed']['se_twoway']}, p_twoway={r3['model_2a_twoway']['coefficients']['rt_industry_backed']['p_twoway']:.2e}",
        f"- `Model 2B` `academia_large`: coef={r3['model_2b_twoway']['coefficients']['rt_academia_large']['coef']}, se_twoway={r3['model_2b_twoway']['coefficients']['rt_academia_large']['se_twoway']}, p_twoway={r3['model_2b_twoway']['coefficients']['rt_academia_large']['p_twoway']:.2e}",
        "",
        "## R4. Strict `has_prompt_eval_strict` (Excluding `evaluation` & `survey`)",
        f"- Prevalence: {r4['orig_prompt_eval_pct']}% -> {r4['strict_prompt_eval_pct']}%",
        f"- `Model 4A` `has_prompt_eval_strict`: coef={r4['model_4a_strict']['coefficients']['has_prompt_eval_strict']['coef']}, p={r4['model_4a_strict']['coefficients']['has_prompt_eval_strict']['p']:.2e}",
        f"- `Model 4C` `has_prompt_eval_strict`: coef={r4['model_4c_strict']['coefficients']['has_prompt_eval_strict']['coef']}, p={r4['model_4c_strict']['coefficients']['has_prompt_eval_strict']['p']:.2e}",
        "",
        "## R5. Large-Team Threshold Sensitivity (`>=5, >=6, >=8, >=10`)",
    ]
    for k, v in r5.items():
        lines.append(
            f"- `{k}`: share {v['share_2020_pct']}% -> {v['share_2026_pct']}%, "
            f"4A coef={v['model_4a_acad_large']['coef']} (p={v['model_4a_acad_large']['p']:.2e}), "
            f"4B coef={v['model_4b_acad_large']['coef']} (p={v['model_4b_acad_large']['p']:.2e})"
        )
    lines.extend([
        "",
        "## R6. Venue Stratification, Uniform `M=900` Pool, and Topic `K` Sensitivity",
        f"- `M=900` vs `M=1,500` Pearson r: {r6['uniform_pool_m900']['pearson_r_with_m1500']} | yearly: {r6['uniform_pool_m900']['yearly_mean']}",
        f"- Topic `K` normalized entropy: {r6['topic_k_sensitivity']}",
        f"- `main_top` Welch 2024–2026: t={r6['venue_stratification']['main_top']['welch_2024_2026']['t_stat']}, p={r6['venue_stratification']['main_top']['welch_2024_2026']['p_value']:.2e}",
        f"- `findings` Welch 2024–2026: t={r6['venue_stratification']['findings']['welch_2024_2026']['t_stat']}, p={r6['venue_stratification']['findings']['welch_2024_2026']['p_value']:.2e}",
    ])
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    enr = pd.read_csv(ENRICHED_CSV_PATH)
    p3 = pd.read_csv(PHASE3_FEAT_CSV)
    df = p3.merge(
        enr[["id", "title", "abstract", "oa_matched", "inst_types", "has_company_inst", "oa_author_ids"]],
        on="id",
        how="left",
    )
    emb_t = torch.from_numpy(np.load(EMB_NPY_PATH))

    results = {
        "R1_mature_fwci": run_r1_mature_fwci(df),
        "R2_pure_education": run_r2_pure_education(df),
        "R3_twoway_fe": run_r3_twoway_fe(df),
        "R4_strict_prompt_eval": run_r4_strict_prompt_eval(df),
        "R5_team_thresholds": run_r5_team_thresholds(df),
        "R6_venue_pool_topics": run_r6_venue_pool_topics(df, emb_t),
        "R8_temporal_heterogeneity": run_r8_temporal_heterogeneity(df),
        "R9_2026_balance_and_matched_window": run_r9_2026_balance_and_matched_window(df, enr),
        "R10_fixed_2yr_entry_attrition": run_r10_fixed_2yr_entry_attrition(enr),
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    write_report(results)
    print(f"[Phase5] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
