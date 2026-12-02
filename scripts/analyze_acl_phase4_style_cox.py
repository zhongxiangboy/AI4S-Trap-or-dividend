from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
PHASE3_FEAT_CSV = BASE_DIR / "data" / "acl_top_phase3_features.csv"
EMB_NPY_PATH = BASE_DIR / "data" / "acl_top_specter2_emb.npy"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase4_style_cox_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase4_style_cox_report.md"

RE_LLM_ALL = re.compile(
    r"\b("
    r"delv(?:e|es|ed|ing)|intricate|pivotal|tapestry|underscore(?:s|d|ing)?|"
    r"realm|showcas(?:e|es|ed|ing)|multifaceted|commendable|meticulous(?:ly)?|"
    r"paramount|bolster(?:s|ed|ing)?|seamless(?:ly)?|foster(?:s|ed|ing)?|"
    r"nuanced|burgeoning|comprehensive|notably|furthermore|moreover|"
    r"leverag(?:e|es|ed|ing)|crucial|vital|harness(?:es|ed|ing)?|"
    r"landscape|paradigm|unprecedented|elevat(?:e|es|ed|ing)|streamlin(?:e|es|ed|ing)|"
    r"robustness|synerg(?:y|ies)|illuminat(?:e|es|ed|ing)|empower(?:s|ed|ing)?|"
    r"overarching|testament"
    r")\b",
    re.IGNORECASE,
)

RE_LLM_STRONG = re.compile(
    r"\b("
    r"delv(?:e|es|ed|ing)|intricate|pivotal|tapestry|underscore(?:s|d|ing)?|"
    r"realm|showcas(?:e|es|ed|ing)|multifaceted|commendable|meticulous(?:ly)?|"
    r"paramount|bolster(?:s|ed|ing)?|seamless(?:ly)?|nuanced|burgeoning"
    r")\b",
    re.IGNORECASE,
)


def compute_mattr(tokens: list[str], window: int = 50) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    counts = Counter(tokens[:window])
    ttr_sum = len(counts) / window
    n_win = n - window + 1
    for i in range(window, n):
        out_tok = tokens[i - window]
        in_tok = tokens[i]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            del counts[out_tok]
        counts[in_tok] += 1
        ttr_sum += len(counts) / window
    return ttr_sum / n_win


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
        "p_value": p_val,
        "cohens_d": round(cohens_d, 4),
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


def ols_hc3(X: np.ndarray, y: np.ndarray, col_names: list[str], report_cols: list[str]) -> dict:
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    h = np.clip(h, 0.0, 0.99)
    weights = (resid / (1.0 - h)) ** 2
    meat = (X * weights[:, None]).T @ X
    vcov = (n / max(1, n - k)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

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
    return {"n_obs": int(n), "r2": round(r2, 4), "coefficients": coefs}


def run_module_a_style_decoupling(df: pd.DataFrame, emb_t: torch.Tensor) -> dict:
    print("[Module A] Computing LLM style rate & MATTR-50 on 40,312 abstracts...", flush=True)
    abstracts = df["abstract"].fillna("").astype(str).tolist()
    llm_rates = np.zeros(len(df), dtype=np.float32)
    strong_flags = np.zeros(len(df), dtype=np.int32)
    mattrs = np.zeros(len(df), dtype=np.float32)

    for i, abs_txt in enumerate(abstracts):
        toks = re.findall(r"[a-z]+", abs_txt.lower())
        n_tok = len(toks)
        n_llm = len(RE_LLM_ALL.findall(abs_txt))
        llm_rates[i] = (n_llm / max(1, n_tok)) * 100.0
        strong_flags[i] = int(bool(RE_LLM_STRONG.search(abs_txt)))
        mattrs[i] = compute_mattr(toks, window=50)

    df["llm_style_rate"] = llm_rates
    df["has_strong_llm_style"] = strong_flags
    df["mattr_50"] = mattrs

    yearly_style = {}
    for y in range(2018, 2027):
        g = df[df["year"] == y]
        yearly_style[str(y)] = {
            "n_papers": int(len(g)),
            "llm_style_rate_per_100w": round(float(g["llm_style_rate"].mean()), 3),
            "strong_llm_style_pct": round(float(g["has_strong_llm_style"].mean() * 100), 2),
            "mattr_50": round(float(g["mattr_50"].mean()), 4),
        }

    recent = df[(df["year"].between(2023, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")]
    style_by_tier = {}
    for rt in ("industry_backed", "academia_large", "academia_medium", "academia_small"):
        g = recent[recent["resource_tier"] == rt]
        style_by_tier[rt] = {
            "count": int(len(g)),
            "llm_style_rate_per_100w": round(float(g["llm_style_rate"].mean()), 3),
            "strong_llm_style_pct": round(float(g["has_strong_llm_style"].mean() * 100), 2),
            "mattr_50": round(float(g["mattr_50"].mean()), 4),
        }

    # Regression with style controls (2020-2026)
    sub = df[(df["year"].between(2020, 2026)) & (df["resource_tier"] != "unmatched_or_no_inst")].copy()
    sub["z_novelty"] = (sub["norm_novelty"] - sub["norm_novelty"].mean()) / sub["norm_novelty"].std()
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        sub[f"rt_{rt}"] = (sub["resource_tier"] == rt).astype(np.float64)

    cols = [
        "rt_academia_medium", "rt_academia_large", "rt_industry_backed",
        "llm_style_rate", "mattr_50",
        "has_funding", "has_closed_api", "has_open_llm", "has_compute_heavy", "has_prompt_eval",
    ]
    X, names = build_design_matrix(sub, cols, ["year", "venue_tier", "topic_id"], add_intercept=True)
    reg_with_style = ols_hc3(X, sub["z_novelty"].to_numpy(dtype=np.float64), names, cols)

    # Zero strong AI-style subset check (has_strong_llm_style == 0)
    clean_mask = df["has_strong_llm_style"].to_numpy() == 0
    clean_yearly = {}
    years = df["year"].to_numpy()
    norm_novs = df["norm_novelty"].to_numpy()

    for y in range(2018, 2027):
        idx_y = np.where((years == y) & clean_mask)[0]
        E_y = emb_t[idx_y]
        n_y = len(idx_y)
        sum_vec = E_y.sum(dim=0)
        mean_cos_sim = (float((sum_vec * sum_vec).sum().item()) - n_y) / max(1, n_y * (n_y - 1))
        breadth = 1.0 - mean_cos_sim
        clean_yearly[str(y)] = {
            "n_clean_papers": int(n_y),
            "clean_exact_breadth": round(breadth, 5),
            "clean_mean_norm_novelty": round(float(norm_novs[idx_y].mean()), 5),
        }

    clean_post = df[
        (df["year"].isin([2024, 2025, 2026]))
        & (df["has_strong_llm_style"] == 0)
        & (df["resource_tier"].isin(["academia_small", "academia_large"]))
    ]
    clean_t_test = welch_t_test(
        clean_post[clean_post["resource_tier"] == "academia_small"]["norm_novelty"].to_numpy(),
        clean_post[clean_post["resource_tier"] == "academia_large"]["norm_novelty"].to_numpy(),
    )

    return {
        "yearly_style_2018_2026": yearly_style,
        "style_2023_2026_by_resource_tier": style_by_tier,
        "model_4a_with_style_controls": reg_with_style,
        "zero_strong_ai_style_yearly": clean_yearly,
        "zero_strong_ai_style_2024_2026_small_vs_large": clean_t_test,
    }


def km_and_logrank(
    durations: np.ndarray, events: np.ndarray, groups: np.ndarray, ref_group: str, target_group: str
) -> dict:
    # Log-rank test between ref_group and target_group
    mask = (groups == ref_group) | (groups == target_group)
    d = durations[mask]
    e = events[mask]
    g = groups[mask] == target_group  # 1 if target, 0 if ref

    uniq_t = np.sort(np.unique(d[e == 1]))
    o1_sum = 0.0
    e1_sum = 0.0
    var_sum = 0.0
    for t in uniq_t:
        at_risk = d >= t
        n_t = float(at_risk.sum())
        n1_t = float((at_risk & g).sum())
        ev_t = (d == t) & (e == 1)
        d_t = float(ev_t.sum())
        d1_t = float((ev_t & g).sum())
        if n_t <= 1.0:
            continue
        exp1 = d_t * (n1_t / n_t)
        v = (n1_t * (n_t - n1_t) * d_t * (n_t - d_t)) / (n_t * n_t * (n_t - 1.0))
        o1_sum += d1_t
        e1_sum += exp1
        var_sum += v

    chi2 = ((o1_sum - e1_sum) ** 2) / max(var_sum, 1e-12)
    z_val = math.sqrt(chi2)
    p_val = float(math.erfc(z_val / math.sqrt(2.0)))
    return {
        "ref_group": ref_group,
        "target_group": target_group,
        "chi2": round(chi2, 3),
        "p_value": p_val,
    }


def fit_cox_breslow(
    durations: np.ndarray, events: np.ndarray, X: np.ndarray, col_names: list[str], max_iter: int = 25
) -> dict:
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    uniq_t = np.sort(np.unique(durations[events == 1]))

    for _ in range(max_iter):
        eta = np.clip(X @ beta, -20.0, 20.0)
        w = np.exp(eta)
        grad = np.zeros(p, dtype=np.float64)
        hess = np.zeros((p, p), dtype=np.float64)

        for t in uniq_t:
            risk_mask = durations >= t
            ev_mask = (durations == t) & (events == 1)
            d_t = float(ev_mask.sum())
            if d_t == 0:
                continue

            w_r = w[risk_mask]
            X_r = X[risk_mask]
            S0 = float(w_r.sum())
            wX_r = X_r * w_r[:, None]
            S1 = wX_r.sum(axis=0)  # (p,)
            S2 = wX_r.T @ X_r      # (p, p)

            x_bar = S1 / S0
            grad += X[ev_mask].sum(axis=0) - d_t * x_bar
            cov_t = (S2 / S0) - np.outer(x_bar, x_bar)
            hess += d_t * cov_t

        # Solve Newton step: hess * delta = grad
        hess_reg = hess + 1e-8 * np.eye(p)
        step = np.linalg.solve(hess_reg, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-6:
            break

    vcov = np.linalg.pinv(hess + 1e-8 * np.eye(p))
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    coefs = {}
    for j, name in enumerate(col_names):
        b = float(beta[j])
        s = float(se[j])
        z = b / s
        p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))
        hr = math.exp(b)
        ci_lo = math.exp(b - 1.96 * s)
        ci_hi = math.exp(b + 1.96 * s)
        coefs[name] = {
            "coef": round(b, 4),
            "hr": round(hr, 4),
            "hr_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "se": round(s, 4),
            "z": round(z, 3),
            "p": p_val,
        }
    return {"n_authors": int(n), "n_events": int(events.sum()), "coefficients": coefs}


def run_module_b_cox_survival(df_enriched: pd.DataFrame, df_p3: pd.DataFrame) -> dict:
    print("[Module B] Building author survival cohort (2020-2024 entry, censored 2025-2026)...", flush=True)
    # Merge topic_id from phase3 features
    topic_map = dict(zip(df_p3["id"], df_p3["topic_id"]))
    post_topics = df_p3[df_p3["year"].isin([2024, 2025, 2026])]["topic_id"].value_counts()
    top5_hot_topics = set(post_topics.head(5).index.tolist())

    sub = df_enriched[
        (df_enriched["year"].between(2020, 2026))
        & (df_enriched["oa_matched"] == 1)
        & (df_enriched["inst_types"].fillna("") != "")
    ].copy()

    tier_rank = {
        "academia_small": 1,
        "academia_medium": 2,
        "academia_large": 3,
        "industry_backed": 4,
    }
    rank_to_tier = {v: k for k, v in tier_rank.items()}

    author_records: dict[str, dict] = defaultdict(
        lambda: {
            "years": [],
            "entry_year": 9999,
            "entry_tier_rank": 0,
            "entry_papers": 0,
            "entry_in_top5_hot": 0,
        }
    )

    for r in sub[["id", "year", "has_company_inst", "team_size", "oa_author_ids"]].itertuples(index=False):
        y = int(r.year)
        if int(r.has_company_inst) == 1:
            rk = 4
        elif int(r.team_size) >= 6:
            rk = 3
        elif int(r.team_size) >= 4:
            rk = 2
        else:
            rk = 1

        in_hot = int(topic_map.get(r.id, -1) in top5_hot_topics)
        for aid in str(r.oa_author_ids or "").split("; "):
            aid = aid.strip()
            if not aid:
                continue
            rec = author_records[aid]
            rec["years"].append(y)
            if y < rec["entry_year"]:
                rec["entry_year"] = y
                rec["entry_tier_rank"] = rk
                rec["entry_papers"] = 1
                rec["entry_in_top5_hot"] = in_hot
            elif y == rec["entry_year"]:
                rec["entry_tier_rank"] = max(rec["entry_tier_rank"], rk)
                rec["entry_papers"] += 1
                rec["entry_in_top5_hot"] = max(rec["entry_in_top5_hot"], in_hot)

    cohort_rows = []
    for aid, rec in author_records.items():
        ey = rec["entry_year"]
        if ey < 2020 or ey > 2024:
            continue
        ly = max(rec["years"])
        duration = (ly - ey) + 1
        event = 1 if ly <= 2024 else 0
        cohort_rows.append(
            {
                "author_id": aid,
                "entry_year": ey,
                "entry_tier": rank_to_tier[rec["entry_tier_rank"]],
                "duration": duration,
                "event": event,
                "log_entry_papers": math.log1p(rec["entry_papers"]),
                "entry_in_top5_hot": rec["entry_in_top5_hot"],
            }
        )

    cdf = pd.DataFrame(cohort_rows)
    durations = cdf["duration"].to_numpy(dtype=np.int32)
    events = cdf["event"].to_numpy(dtype=np.int32)
    groups = cdf["entry_tier"].to_numpy()

    # Kaplan-Meier table by group
    km_table = {}
    for g_name in ("academia_small", "academia_medium", "academia_large", "industry_backed"):
        m = groups == g_name
        d_g = durations[m]
        e_g = events[m]
        s_prob = 1.0
        surv_curve = {}
        for t in range(1, 6):
            n_risk = int((d_g >= t).sum())
            d_ev = int(((d_g == t) & (e_g == 1)).sum())
            if n_risk > 0:
                s_prob *= 1.0 - (d_ev / n_risk)
            surv_curve[f"t={t}"] = round(s_prob * 100, 2)
        km_table[g_name] = {
            "n_authors": int(m.sum()),
            "n_exits": int(e_g.sum()),
            "survival_pct": surv_curve,
        }

    lr_large = km_and_logrank(durations, events, groups, "academia_small", "academia_large")
    lr_ind = km_and_logrank(durations, events, groups, "academia_small", "industry_backed")

    # Cox PH model
    for rt in ("academia_medium", "academia_large", "industry_backed"):
        cdf[f"rt_{rt}"] = (cdf["entry_tier"] == rt).astype(np.float64)
    for yr in (2021, 2022, 2023, 2024):
        cdf[f"entry_{yr}"] = (cdf["entry_year"] == yr).astype(np.float64)

    cox_cols = [
        "rt_academia_medium", "rt_academia_large", "rt_industry_backed",
        "log_entry_papers", "entry_in_top5_hot",
        "entry_2021", "entry_2022", "entry_2023", "entry_2024",
    ]
    X_cox = cdf[cox_cols].to_numpy(dtype=np.float64)
    cox_res = fit_cox_breslow(durations, events, X_cox, cox_cols)

    return {
        "cohort_summary": km_table,
        "logrank_small_vs_large": lr_large,
        "logrank_small_vs_industry": lr_ind,
        "cox_ph_model": cox_res,
    }


def write_report(results: dict) -> None:
    ma = results["module_a_style_decoupling"]
    mb = results["module_b_cox_survival"]

    lines = [
        "# ACL Anthology Phase 4 (AI 写作风格解耦 + Cox 生存分析) 实证报告",
        "",
        "## 1. 模块 A：AI 写作风格特征演化 (2018–2026) 与零 AI 腔子样本验证",
        "| 年份 | 样本数 | LLM 词密度 (/百词) | 强 AI 腔占比 | 词汇丰富度 MATTR-50 | 零 AI 腔生态位宽度 | 零 AI 腔校准新颖度 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y in [str(yr) for yr in range(2018, 2027)]:
        s = ma["yearly_style_2018_2026"][y]
        c = ma["zero_strong_ai_style_yearly"][y]
        lines.append(
            f"| {y} | {s['n_papers']:,} | {s['llm_style_rate_per_100w']} | {s['strong_llm_style_pct']}% | "
            f"{s['mattr_50']} | {c['clean_exact_breadth']} | {c['clean_mean_norm_novelty']} |"
        )

    ct = ma["zero_strong_ai_style_2024_2026_small_vs_large"]
    lines.extend(
        [
            "",
            f"- **零强 AI 腔子样本 (`has_strong_llm_style == 0`, 2024–2026) `academia_small` vs `academia_large` Welch's t-test**: "
            f"diff = **{ct['diff']}**, t = **{ct['t_stat']}**, p = **{ct['p_value']:.3e}**",
            "",
            "### 控制 AI 写作风格 (`llm_style_rate`, `mattr_50`) 后的 Model 4A 回归 (`z_novelty`)",
        ]
    )
    for k, v in ma["model_4a_with_style_controls"]["coefficients"].items():
        lines.append(f"- `{k}`: coef = **{v['coef']}** (t={v['t']}, p={v['p']:.3e})")

    lines.extend(
        [
            "",
            "## 2. 模块 B：Cox 比例风险生存分析 (2020–2024 入组队列，右删失至 2026)",
            "| 入组资源层级 | 学者数 | 退出事件数 | 1 年留存率 | 2 年留存率 | 3 年留存率 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for rt in ("academia_small", "academia_medium", "academia_large", "industry_backed"):
        d = mb["cohort_summary"][rt]
        sc = d["survival_pct"]
        lines.append(
            f"| {rt} | {d['n_authors']:,} | {d['n_exits']:,} | {sc['t=1']}% | {sc['t=2']}% | {sc['t=3']}% |"
        )

    lines.extend(
        [
            "",
            f"- **Log-Rank 检验 (`academia_small` vs `academia_large`)**: $\\chi^2$ = **{mb['logrank_small_vs_large']['chi2']}**, p = **{mb['logrank_small_vs_large']['p_value']:.3e}**",
            f"- **Log-Rank 检验 (`academia_small` vs `industry_backed`)**: $\\chi^2$ = **{mb['logrank_small_vs_industry']['chi2']}**, p = **{mb['logrank_small_vs_industry']['p_value']:.3e}**",
            "",
            "### Cox 比例风险回归 (参照组 = `academia_small`，控制入组年份/发文基线/热门主题)",
        ]
    )
    for k, v in mb["cox_ph_model"]["coefficients"].items():
        lines.append(
            f"- `{k}`: **HR = {v['hr']}** (95% CI: {v['hr_95ci']}, z={v['z']}, p={v['p']:.3e})"
        )

    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_enriched = pd.read_csv(ENRICHED_CSV_PATH)
    df_p3 = pd.read_csv(PHASE3_FEAT_CSV)
    emb_np = np.load(EMB_NPY_PATH)

    # Align enriched abstracts to phase3_features order
    abs_map = dict(zip(df_enriched["id"], df_enriched["abstract"].fillna("")))
    df_p3["abstract"] = df_p3["id"].map(abs_map).fillna("")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_t = torch.from_numpy(emb_np).to(device)

    ma = run_module_a_style_decoupling(df_p3, emb_t)
    mb = run_module_b_cox_survival(df_enriched, df_p3)

    results = {
        "module_a_style_decoupling": ma,
        "module_b_cox_survival": mb,
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    write_report(results)
    print(f"[Phase4-A/B] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
