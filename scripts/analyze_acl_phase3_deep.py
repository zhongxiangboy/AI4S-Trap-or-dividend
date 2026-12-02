from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
EMB_NPY_PATH = BASE_DIR / "data" / "acl_top_specter2_emb.npy"
INDEX_CSV_PATH = BASE_DIR / "data" / "acl_top_specter2_index.csv"
PHASE3_FEAT_CSV = BASE_DIR / "data" / "acl_top_phase3_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase3_deep_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase3_deep_report.md"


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
    p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {
        "n_group1": int(n1),
        "n_group2": int(n2),
        "mean_group1": round(m1, 5),
        "mean_group2": round(m2, 5),
        "diff": round(m1 - m2, 5),
        "t_stat": round(t_stat, 3),
        "p_value": float(p_val),
        "cohens_d": round(cohens_d, 4),
    }


def kitagawa_with_bootstrap(
    df_pre: pd.DataFrame,
    df_post: pd.DataFrame,
    group_col: str,
    groups: tuple[str, ...],
    val_col: str = "norm_novelty",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    n0, n1 = len(df_pre), len(df_post)
    v0_tot = 0.0
    v1_tot = 0.0
    comp_tot = 0.0
    behav_tot = 0.0
    details = {}
    for g in groups:
        g0 = df_pre[df_pre[group_col] == g][val_col].to_numpy()
        g1 = df_post[df_post[group_col] == g][val_col].to_numpy()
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
    delta_v = v1_tot - v0_tot

    rng = np.random.default_rng(seed)
    pre_g = df_pre[group_col].to_numpy()
    pre_v = df_pre[val_col].to_numpy()
    post_g = df_post[group_col].to_numpy()
    post_v = df_post[val_col].to_numpy()

    boot_delta = np.empty(n_boot, dtype=np.float64)
    boot_comp = np.empty(n_boot, dtype=np.float64)
    boot_behav = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        i0 = rng.integers(0, n0, size=n0)
        i1 = rng.integers(0, n1, size=n1)
        bg0, bv0 = pre_g[i0], pre_v[i0]
        bg1, bv1 = post_g[i1], post_v[i1]
        c_sum = b_sum = v0_s = v1_s = 0.0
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
        "n_pre": int(n0),
        "n_post": int(n1),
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


def ols_hc3(X: np.ndarray, y: np.ndarray, col_names: list[str], report_cols: list[str]) -> dict:
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    # Leverage h_i = sum_j (X_i * (XtX_inv @ X_i.T))
    h = np.sum((X @ XtX_inv) * X, axis=1)
    h = np.clip(h, 0.0, 0.99)
    weights = (resid / (1.0 - h)) ** 2
    meat = (X * weights[:, None]).T @ X
    vcov = (n / max(1, n - k)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - k)

    coefs = {}
    name_to_idx = {c: i for i, c in enumerate(col_names)}
    for c in report_cols:
        if c not in name_to_idx:
            continue
        j = name_to_idx[c]
        b = float(beta[j])
        s = float(se[j])
        t_val = b / s
        p_val = float(math.erfc(abs(t_val) / math.sqrt(2.0)))
        coefs[c] = {
            "coef": round(b, 5),
            "se_hc3": round(s, 5),
            "t": round(t_val, 3),
            "p": p_val,
        }
    return {
        "n_obs": int(n),
        "n_params": int(k),
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "coefficients": coefs,
    }


def ols_within_clustered(
    X: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    col_names: list[str],
    report_cols: list[str],
) -> dict:
    # Demean X and y within cluster_ids
    df_tmp = pd.DataFrame(X, columns=col_names)
    df_tmp["_y"] = y
    df_tmp["_cid"] = cluster_ids
    means = df_tmp.groupby("_cid", sort=False).transform("mean")
    X_dm = (df_tmp[col_names] - means[col_names]).to_numpy(dtype=np.float64)
    y_dm = (df_tmp["_y"] - means["_y"]).to_numpy(dtype=np.float64)

    n, k = X_dm.shape
    n_clusters = int(pd.Series(cluster_ids).nunique())
    XtX_inv = np.linalg.pinv(X_dm.T @ X_dm)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    # Cluster-robust meat: sum_g (X_g' e_g)(X_g' e_g)'
    Xe = X_dm * resid[:, None]
    Xe_df = pd.DataFrame(Xe)
    Xe_df["_cid"] = cluster_ids
    cluster_sums = Xe_df.groupby("_cid", sort=False).sum().to_numpy(dtype=np.float64)
    meat = cluster_sums.T @ cluster_sums

    dof_scale = (n_clusters / max(1, n_clusters - 1)) * ((n - 1) / max(1, n - k - n_clusters))
    vcov = dof_scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum(y_dm ** 2))
    within_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    coefs = {}
    name_to_idx = {c: i for i, c in enumerate(col_names)}
    for c in report_cols:
        if c not in name_to_idx:
            continue
        j = name_to_idx[c]
        b = float(beta[j])
        s = float(se[j])
        t_val = b / s
        p_val = float(math.erfc(abs(t_val) / math.sqrt(2.0)))
        coefs[c] = {
            "coef": round(b, 5),
            "se_cluster": round(s, 5),
            "t": round(t_val, 3),
            "p": p_val,
        }
    return {
        "n_obs": int(n),
        "n_authors": n_clusters,
        "within_r2": round(within_r2, 4),
        "coefficients": coefs,
    }


def module1_size_normalized_novelty(
    df: pd.DataFrame,
    emb_t: torch.Tensor,
    device: torch.device,
    precomputed_norm_nov: np.ndarray | None = None,
) -> dict:
    M_POOL = 1500
    R_REPS = 20
    K_NN = 10

    if precomputed_norm_nov is not None:
        print("[Module 1] Reusing precomputed Size-Normalized Semantic Novelty...", flush=True)
        df["norm_novelty"] = precomputed_norm_nov
    else:
        print("[Module 1] Computing Size-Normalized Semantic Novelty (M=1,500 x R=20)...", flush=True)
        years = df["year"].to_numpy()
        n_total = len(df)
        norm_nov = np.full(n_total, np.nan, dtype=np.float32)

        rng = np.random.default_rng(42)

        for y in range(2018, 2027):
            idx_y = np.where(years == y)[0]
            idx_hist = np.where((years == y - 2) | (years == y - 1))[0]
            if len(idx_y) == 0 or len(idx_hist) == 0:
                continue

            E_y = emb_t[idx_y]
            n_y = len(idx_y)
            acc = torch.zeros(n_y, dtype=torch.float32, device=device)

            m_draw = min(M_POOL, len(idx_hist))
            for _ in range(R_REPS):
                sub_hist = rng.choice(idx_hist, size=m_draw, replace=False)
                E_h = emb_t[sub_hist]
                for start in range(0, n_y, 512):
                    end = min(start + 512, n_y)
                    sims = E_y[start:end] @ E_h.T
                    top_k, _ = torch.topk(sims, k=min(K_NN, m_draw), dim=1)
                    acc[start:end] += 1.0 - top_k.mean(dim=1)

            norm_nov[idx_y] = (acc / R_REPS).cpu().numpy()

        df["norm_novelty"] = norm_nov

    yearly_team = {}
    for y in range(2018, 2027):
        sub = df[df["year"] == y]
        yearly_team[str(y)] = {
            "n_papers": int(len(sub)),
            "norm_novelty_all": round(float(sub["norm_novelty"].mean()), 5),
            "norm_novelty_small": round(float(sub[sub["team_tier"] == "small"]["norm_novelty"].mean()), 5),
            "norm_novelty_medium": round(float(sub[sub["team_tier"] == "medium"]["norm_novelty"].mean()), 5),
            "norm_novelty_large": round(float(sub[sub["team_tier"] == "large"]["norm_novelty"].mean()), 5),
        }

    valid_res = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    p95 = valid_res.groupby("year")["norm_novelty"].transform(lambda s: np.percentile(s, 95))
    valid_res["is_top5_norm_novel"] = (valid_res["norm_novelty"] >= p95).astype(int)

    post_res = valid_res[valid_res["year"].isin([2024, 2025, 2026])]
    top5_post = {}
    for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
        g = post_res[post_res["resource_tier"] == rt]
        hit = float(g["is_top5_norm_novel"].mean() * 100)
        top5_post[rt] = {
            "count": int(len(g)),
            "top5_hit_rate_pct": round(hit, 2),
            "lift_vs_5pct": round(hit / 5.0, 2),
            "mean_norm_novelty": round(float(g["norm_novelty"].mean()), 5),
        }

    t_res = welch_t_test(
        post_res[post_res["resource_tier"] == "academia_small"]["norm_novelty"].to_numpy(),
        post_res[post_res["resource_tier"] == "academia_large"]["norm_novelty"].to_numpy(),
    )

    decomp_res = kitagawa_with_bootstrap(
        valid_res[valid_res["year"].isin([2020, 2021])],
        valid_res[valid_res["year"].isin([2024, 2025, 2026])],
        "resource_tier",
        ("industry_backed", "academia_large", "academia_medium", "academia_small"),
        val_col="norm_novelty",
    )
    decomp_team = kitagawa_with_bootstrap(
        df[df["year"].isin([2019, 2020, 2021])],
        df[df["year"].isin([2024, 2025, 2026])],
        "team_tier",
        ("small", "medium", "large"),
        val_col="norm_novelty",
    )

    return {
        "pool_size_M": M_POOL,
        "repeats_R": R_REPS,
        "yearly_norm_novelty_2018_2026": yearly_team,
        "top5_breakout_2024_2026": top5_post,
        "welch_t_test_2024_2026_small_vs_large": t_res,
        "kitagawa_resource_2020_2021_vs_2024_2026": decomp_res,
        "kitagawa_team_2019_2021_vs_2024_2026": decomp_team,
    }


STOPWORDS = {
    "the", "and", "of", "to", "in", "a", "for", "is", "on", "that", "with", "we", "are",
    "as", "by", "this", "an", "from", "our", "be", "can", "which", "or", "at", "it",
    "not", "using", "based", "model", "models", "language", "paper", "task", "tasks",
    "data", "training", "results", "show", "approach", "method", "methods", "performance",
    "propose", "proposed", "however", "also", "such", "more", "than", "their", "have",
    "has", "these", "two", "between", "into", "both", "while", "when", "used", "use",
    "study", "work", "evaluate", "evaluation", "experiments", "existing", "new",
}


def gpu_spherical_kmeans(emb_t: torch.Tensor, n_clusters: int = 40, n_iters: int = 40, seed: int = 42) -> np.ndarray:
    torch.manual_seed(seed)
    n = emb_t.shape[0]
    perm = torch.randperm(n, device=emb_t.device)[:n_clusters]
    centers = emb_t[perm].clone()
    labels = torch.zeros(n, dtype=torch.long, device=emb_t.device)

    for _ in range(n_iters):
        # Assign in batches
        for start in range(0, n, 8192):
            end = min(start + 8192, n)
            sims = emb_t[start:end] @ centers.T
            labels[start:end] = sims.argmax(dim=1)
        # Update centers
        new_centers = torch.zeros_like(centers)
        new_centers.index_add_(0, labels, emb_t)
        norms = torch.norm(new_centers, dim=1, keepdim=True).clamp(min=1e-12)
        centers = new_centers / norms

    return labels.cpu().numpy()


def module2_topic_collapse(
    df: pd.DataFrame,
    emb_t: torch.Tensor,
    precomputed_topics: np.ndarray | None = None,
) -> dict:
    n_topics = 40
    if precomputed_topics is not None:
        print("[Module 2] Reusing precomputed 40-Topic assignments...", flush=True)
        topics = precomputed_topics
    else:
        print("[Module 2] Running 40-Topic GPU Spherical KMeans semantic topology analysis...", flush=True)
        topics = gpu_spherical_kmeans(emb_t, n_clusters=n_topics, n_iters=40, seed=42)
    df["topic_id"] = topics

    # Lightweight c-TF-IDF keyword extraction per topic
    texts = (df["title"].fillna("") + " " + df["abstract"].fillna("")).tolist()
    topic_tokens: list[Counter] = [Counter() for _ in range(n_topics)]
    doc_freq = Counter()
    for t_id, txt in zip(topics, texts):
        toks = [w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", txt.lower()) if w not in STOPWORDS]
        topic_tokens[int(t_id)].update(toks)
        doc_freq.update(set(toks))

    n_docs = len(texts)
    topic_labels = {}
    for k in range(n_topics):
        tot_k = sum(topic_tokens[k].values()) or 1
        scored = []
        for w, cnt in topic_tokens[k].most_common(120):
            if doc_freq[w] >= 10:
                idf = math.log((1.0 + n_docs) / (1.0 + doc_freq[w]))
                scored.append(((cnt / tot_k) * idf, w))
        scored.sort(reverse=True)
        topic_labels[k] = ", ".join(w for _, w in scored[:6])

    yearly_entropy = {}
    for y in range(2018, 2027):
        sub_t = df[df["year"] == y]["topic_id"].to_numpy()
        counts = np.bincount(sub_t, minlength=n_topics)
        probs = counts / counts.sum()
        nz = probs[probs > 0]
        ent = float(-np.sum(nz * np.log(nz)))
        norm_ent = ent / math.log(n_topics)
        hhi = float(np.sum(probs ** 2))
        top5_share = float(np.sort(probs)[-5:].sum() * 100)
        yearly_entropy[str(y)] = {
            "n_papers": int(len(sub_t)),
            "shannon_entropy": round(ent, 4),
            "normalized_entropy": round(norm_ent, 4),
            "hhi": round(hhi, 5),
            "top5_topic_share_pct": round(top5_share, 2),
        }

    pre_p = np.bincount(df[df["year"].isin([2020, 2021])]["topic_id"].to_numpy(), minlength=n_topics)
    pre_p = pre_p / pre_p.sum()
    post_p = np.bincount(df[df["year"].isin([2024, 2025, 2026])]["topic_id"].to_numpy(), minlength=n_topics)
    post_p = post_p / post_p.sum()
    diff_p = (post_p - pre_p) * 100

    top5_growing = [
        {
            "topic_id": int(k),
            "keywords": topic_labels[int(k)],
            "share_2020_2021_pct": round(float(pre_p[k] * 100), 2),
            "share_2024_2026_pct": round(float(post_p[k] * 100), 2),
            "change_pp": round(float(diff_p[k]), 2),
        }
        for k in np.argsort(diff_p)[-5:][::-1]
    ]
    top5_shrinking = [
        {
            "topic_id": int(k),
            "keywords": topic_labels[int(k)],
            "share_2020_2021_pct": round(float(pre_p[k] * 100), 2),
            "share_2024_2026_pct": round(float(post_p[k] * 100), 2),
            "change_pp": round(float(diff_p[k]), 2),
        }
        for k in np.argsort(diff_p)[:5]
    ]

    # Top 5 hot topics vs Long-tail 20 topics in 2024-2026 by resource_tier
    order_post = np.argsort(post_p)
    top5_hot_ids = set(int(x) for x in order_post[-5:])
    longtail20_ids = set(int(x) for x in order_post[:20])

    post_res = df[(df["year"].isin([2024, 2025, 2026])) & (df["resource_tier"] != "unmatched_or_no_inst")]
    tier_topic_dist = {}
    for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
        g = post_res[post_res["resource_tier"] == rt]
        tier_topic_dist[rt] = {
            "count": int(len(g)),
            "in_top5_hot_topics_pct": round(float(g["topic_id"].isin(top5_hot_ids).mean() * 100), 2),
            "in_longtail20_topics_pct": round(float(g["topic_id"].isin(longtail20_ids).mean() * 100), 2),
        }

    return {
        "n_topics": n_topics,
        "yearly_topic_concentration_2018_2026": yearly_entropy,
        "top5_fastest_growing_topics": top5_growing,
        "top5_fastest_shrinking_topics": top5_shrinking,
        "resource_tier_topic_allocation_2024_2026": tier_topic_dist,
    }


def build_design_matrix(
    df_sub: pd.DataFrame,
    include_cols: list[str],
    cat_cols: list[str],
    add_intercept: bool = True,
) -> tuple[np.ndarray, list[str]]:
    parts = []
    names = []
    if add_intercept:
        parts.append(np.ones((len(df_sub), 1), dtype=np.float64))
        names.append("intercept")
    if include_cols:
        parts.append(df_sub[include_cols].to_numpy(dtype=np.float64))
        names.extend(include_cols)
    for c in cat_cols:
        dummies = pd.get_dummies(df_sub[c], prefix=c, drop_first=True, dtype=np.float64)
        if not dummies.empty:
            parts.append(dummies.to_numpy(dtype=np.float64))
            names.extend(dummies.columns.tolist())
    return np.hstack(parts), names


def module3_within_author_fe(df: pd.DataFrame) -> dict:
    print("[Module 3] Running Within-Author Fixed-Effects regressions...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["log_fwci"] = np.log1p(sub["fwci"].clip(lower=0))

    # Expand author-paper panel
    rows = []
    for r in sub[
        ["id", "year", "venue_tier", "topic_id", "resource_tier", "norm_novelty", "log_fwci", "oa_author_ids"]
    ].itertuples(index=False):
        aids = [a.strip() for a in str(r.oa_author_ids or "").split("; ") if a.strip()]
        for aid in aids:
            rows.append((aid, r.id, r.year, r.venue_tier, r.topic_id, r.resource_tier, r.norm_novelty, r.log_fwci))

    panel = pd.DataFrame(
        rows,
        columns=["author_id", "paper_id", "year", "venue_tier", "topic_id", "resource_tier", "norm_novelty", "log_fwci"],
    )

    # Filter to mobile authors switching across >=2 resource tiers
    tier_nunique = panel.groupby("author_id")["resource_tier"].nunique()
    mobile_aids = set(tier_nunique[tier_nunique >= 2].index)
    mob = panel[panel["author_id"].isin(mobile_aids)].copy()

    # Add explicit resource tier dummies with academia_small as reference
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        mob[f"rt_{rt}"] = (mob["resource_tier"] == rt).astype(np.float64)

    rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]

    # Model 2A: norm_novelty (2020-2026)
    X_a, names_a = build_design_matrix(
        mob, rt_cols, ["year", "venue_tier", "topic_id"], add_intercept=False
    )
    res_2a = ols_within_clustered(
        X_a, mob["norm_novelty"].to_numpy(dtype=np.float64), mob["author_id"].to_numpy(), names_a, rt_cols
    )

    # Model 2B: log1p(fwci) (2020-2025)
    mob_fwci = mob[(mob["year"] <= 2025) & (mob["log_fwci"].notna())].copy()
    # Keep authors with >=2 obs in 2020-2025
    cnt = mob_fwci.groupby("author_id")["paper_id"].count()
    mob_fwci = mob_fwci[mob_fwci["author_id"].isin(cnt[cnt >= 2].index)].copy()

    X_b, names_b = build_design_matrix(
        mob_fwci, rt_cols, ["year", "venue_tier", "topic_id"], add_intercept=False
    )
    res_2b = ols_within_clustered(
        X_b,
        mob_fwci["log_fwci"].to_numpy(dtype=np.float64),
        mob_fwci["author_id"].to_numpy(),
        names_b,
        rt_cols,
    )

    return {
        "reference_group": "academia_small",
        "model_2a_norm_novelty_2020_2026": res_2a,
        "model_2b_log1p_fwci_2020_2025": res_2b,
    }


def module4_paper_regressions(df: pd.DataFrame) -> dict:
    print("[Module 4] Running paper-level multivariate regressions (HC3)...", flush=True)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    sub["post_2023"] = (sub["year"] >= 2023).astype(np.float64)

    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub[f"rt_{rt}"] = (sub["resource_tier"] == rt).astype(np.float64)

    rt_cols = ["rt_academia_medium", "rt_academia_large", "rt_industry_backed"]
    ctrl_cols = ["has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval"]

    # Model 4A: z_novelty ~ resource_tier + controls + FE (2020-2026)
    cols_4a = rt_cols + ctrl_cols
    X_4a, names_4a = build_design_matrix(sub, cols_4a, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4a = ols_hc3(X_4a, sub["z_novelty"].to_numpy(dtype=np.float64), names_4a, cols_4a)

    # Models 4B & 4C: log1p(fwci) (2020-2025)
    sub_f = sub[(sub["year"] <= 2025) & (sub["fwci"].notna())].copy()
    sub_f["log_fwci"] = np.log1p(sub_f["fwci"].clip(lower=0))
    sub_f["z_nov_x_post2023"] = sub_f["z_novelty"] * sub_f["post_2023"]
    sub_f["z_nov_x_acad_large"] = sub_f["z_novelty"] * sub_f["rt_academia_large"]
    sub_f["z_nov_x_industry"] = sub_f["z_novelty"] * sub_f["rt_industry_backed"]

    cols_4b = ["z_novelty"] + rt_cols + ctrl_cols
    X_4b, names_4b = build_design_matrix(sub_f, cols_4b, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4b = ols_hc3(X_4b, sub_f["log_fwci"].to_numpy(dtype=np.float64), names_4b, cols_4b)

    cols_4c = cols_4b + ["z_nov_x_post2023", "z_nov_x_acad_large", "z_nov_x_industry"]
    X_4c, names_4c = build_design_matrix(sub_f, cols_4c, ["year", "venue_tier", "topic_id"], add_intercept=True)
    res_4c = ols_hc3(X_4c, sub_f["log_fwci"].to_numpy(dtype=np.float64), names_4c, cols_4c)

    return {
        "reference_group": "academia_small",
        "model_4a_z_novelty_2020_2026": res_4a,
        "model_4b_log_fwci_2020_2025": res_4b,
        "model_4c_log_fwci_interactions_2020_2025": res_4c,
    }


def write_report(results: dict) -> None:
    m1 = results["module1_size_normalized_novelty"]
    m2 = results["module2_topic_collapse"]
    m3 = results["module3_within_author_fe"]
    m4 = results["module4_paper_regressions"]

    lines = [
        "# ACL Anthology Phase 3 深度实证报告 (冲刺 *IP&M* 顶刊版)",
        "",
        "## 1. 等规模历史库校准 (`M=1,500, R=20`) 后的语义新颖度与分解",
        "| 年份 | 论文数 | 全体校准新颖度 | 小团队 | 大团队 | 主题香农熵 | Top 5 热门主题份额 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y in [str(yr) for yr in range(2018, 2027)]:
        d1 = m1["yearly_norm_novelty_2018_2026"][y]
        d2 = m2["yearly_topic_concentration_2018_2026"][y]
        lines.append(
            f"| {y} | {d1['n_papers']:,} | {d1['norm_novelty_all']} | {d1['norm_novelty_small']} | "
            f"{d1['norm_novelty_large']} | {d2['shannon_entropy']} | {d2['top5_topic_share_pct']}% |"
        )

    tt = m1["welch_t_test_2024_2026_small_vs_large"]
    dec_t = m1["kitagawa_team_2019_2021_vs_2024_2026"]
    lines.extend(
        [
            "",
            f"- **2024–2026 校准后 `academia_small` vs `academia_large` Welch's t-test**: "
            f"diff = **{tt['diff']}**, t = **{tt['t_stat']}**, p = **{tt['p_value']:.3e}**, Cohen's d = **{tt['cohens_d']}**",
            f"- **校准后 Kitagawa 分解 (团队规模 2019–2021 vs 2024–2026)**: `delta` = **{dec_t['delta_novelty']}** {dec_t['delta_novelty_95ci']}, "
            f"结构效应 = **{dec_t['composition_effect']}** ({dec_t['composition_share_pct']}%), "
            f"行为同质化效应 = **{dec_t['behavioral_effect']}** ({dec_t['behavioral_share_pct']}%)",
            "",
            "## 2. 40-Topic 语义拓扑坍塌：扩张最快 vs 萎缩最快主题 (2020–2021 → 2024–2026)",
            "### 扩张最快 Top 5 主题",
        ]
    )
    for t in m2["top5_fastest_growing_topics"]:
        lines.append(f"- Topic {t['topic_id']} (`{t['keywords']}`): {t['share_2020_2021_pct']}% → **{t['share_2024_2026_pct']}%** (+{t['change_pp']} pp)")

    lines.append("\n### 萎缩最快 Top 5 主题")
    for t in m2["top5_fastest_shrinking_topics"]:
        lines.append(f"- Topic {t['topic_id']} (`{t['keywords']}`): {t['share_2020_2021_pct']}% → **{t['share_2024_2026_pct']}%** ({t['change_pp']} pp)")

    lines.extend(
        [
            "",
            "### 2024–2026 不同资源层级在热门 vs 长尾主题的分布",
            "| 资源层级 | 样本数 | 落入 Top 5 热门主题 | 落入长尾 20 主题 | Top 5% 校准新颖度命中率 |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
        td = m2["resource_tier_topic_allocation_2024_2026"][rt]
        t5 = m1["top5_breakout_2024_2026"][rt]
        lines.append(
            f"| {rt} | {td['count']:,} | {td['in_top5_hot_topics_pct']}% | {td['in_longtail20_topics_pct']}% | {t5['top5_hit_rate_pct']}% ({t5['lift_vs_5pct']}x) |"
        )

    lines.extend(
        [
            "",
            "## 3. 作者个体固定效应因果检验 (Within-Author + Year + Venue + Topic FE, 参照组=`academia_small`)",
            f"- **Model 2A (`norm_novelty`)** [N={m3['model_2a_norm_novelty_2020_2026']['n_obs']:,}, 流动学者={m3['model_2a_norm_novelty_2020_2026']['n_authors']:,}]:",
        ]
    )
    for k, v in m3["model_2a_norm_novelty_2020_2026"]["coefficients"].items():
        lines.append(f"  - `{k}`: coef = **{v['coef']}** (SE={v['se_cluster']}, t={v['t']}, p={v['p']:.3e})")

    lines.append(
        f"- **Model 2B (`log1p(fwci)`, 2020–2025)** [N={m3['model_2b_log1p_fwci_2020_2025']['n_obs']:,}, 流动学者={m3['model_2b_log1p_fwci_2020_2025']['n_authors']:,}]:"
    )
    for k, v in m3["model_2b_log1p_fwci_2020_2025"]["coefficients"].items():
        lines.append(f"  - `{k}`: coef = **{v['coef']}** (SE={v['se_cluster']}, t={v['t']}, p={v['p']:.3e})")

    lines.extend(
        [
            "",
            "## 4. 论文层面多元回归 (控制 Year + Venue + Topic FE, HC3 稳健标准误)",
            f"- **Model 4A (`z_novelty` 决定因素, 2020–2026, R2={m4['model_4a_z_novelty_2020_2026']['r2']})**:",
        ]
    )
    for k, v in m4["model_4a_z_novelty_2020_2026"]["coefficients"].items():
        lines.append(f"  - `{k}`: coef = **{v['coef']}** (t={v['t']}, p={v['p']:.3e})")

    lines.append(
        f"- **Model 4C (`log1p(fwci)` 交互检验, 2020–2025, R2={m4['model_4c_log_fwci_interactions_2020_2025']['r2']})**:"
    )
    for k, v in m4["model_4c_log_fwci_interactions_2020_2025"]["coefficients"].items():
        lines.append(f"  - `{k}`: coef = **{v['coef']}** (t={v['t']}, p={v['p']:.3e})")

    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-semantic",
        action="store_true",
        help="Reuse norm_novelty and topic_id from existing acl_top_phase3_features.csv to preserve exact RNG topic IDs.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase3] Device={device}", flush=True)

    enriched = pd.read_csv(ENRICHED_CSV_PATH)
    idx_df = pd.read_csv(INDEX_CSV_PATH)
    emb_np = np.load(EMB_NPY_PATH)

    # Align enriched columns strictly in idx_df order
    enriched_sub = enriched[enriched["id"].isin(idx_df["id"])].drop_duplicates(subset=["id"])
    df = idx_df[["emb_idx", "id"]].merge(enriched_sub, on="id", how="left")
    df["resource_tier"] = df.apply(assign_resource_tier, axis=1)

    pre_norm_nov = None
    pre_topics = None
    if args.reuse_semantic and PHASE3_FEAT_CSV.exists():
        prev_p3 = pd.read_csv(PHASE3_FEAT_CSV)
        if list(prev_p3["id"]) != list(df["id"]):
            raise ValueError("ID mismatch between existing acl_top_phase3_features.csv and index alignment.")
        pre_norm_nov = prev_p3["norm_novelty"].to_numpy(dtype=np.float32)
        pre_topics = prev_p3["topic_id"].to_numpy(dtype=np.int64)

    emb_t = torch.from_numpy(emb_np).to(device)

    m1 = module1_size_normalized_novelty(df, emb_t, device, precomputed_norm_nov=pre_norm_nov)
    m2 = module2_topic_collapse(df, emb_t, precomputed_topics=pre_topics)
    m3 = module3_within_author_fe(df)
    m4 = module4_paper_regressions(df)

    # Save paper-level features for plotting
    feat_cols = [
        "emb_idx", "id", "year", "venue_tier", "team_size", "team_tier",
        "resource_tier", "norm_novelty", "topic_id", "fwci", "cited_by_count",
        "has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval",
    ]
    df[feat_cols].to_csv(PHASE3_FEAT_CSV, index=False, encoding="utf-8-sig")

    results = {
        "module1_size_normalized_novelty": m1,
        "module2_topic_collapse": m2,
        "module3_within_author_fe": m3,
        "module4_paper_regressions": m4,
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    write_report(results)
    print(f"[Phase3] Done! Saved {RESULTS_JSON_PATH}, {REPORT_MD_PATH}, and {PHASE3_FEAT_CSV}", flush=True)


if __name__ == "__main__":
    main()
