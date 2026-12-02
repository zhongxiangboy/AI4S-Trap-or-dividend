from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MASTER_CSV_PATH = BASE_DIR / "data" / "acl_master_2016_2026.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase1_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase1_report.md"


def check_ml_env() -> dict[str, str]:
    env_info = {}
    for pkg in ("torch", "transformers", "sentence_transformers", "sklearn"):
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            env_info[pkg] = "MISSING"
        else:
            try:
                mod = __import__(pkg)
                ver = getattr(mod, "__version__", "OK")
                if pkg == "torch":
                    ver = f"{ver} (cuda={mod.cuda.is_available()})"
                env_info[pkg] = str(ver)
            except Exception as exc:
                env_info[pkg] = f"ERROR: {exc}"
    return env_info


def compute_embeddings(texts: list[str], n_components: int = 128) -> np.ndarray:
    try:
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
    except ImportError:
        # Pure numpy fallback using hashed BoW + randomized SVD
        rng = np.random.default_rng(42)
        dim_in = 8192
        mat = np.zeros((len(texts), dim_in), dtype=np.float32)
        for i, txt in enumerate(texts):
            for tok in txt.lower().split():
                mat[i, hash(tok) % dim_in] += 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        mat /= norms
        proj = rng.normal(0, 1.0 / np.sqrt(n_components), size=(dim_in, n_components)).astype(np.float32)
        emb = mat @ proj
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        return emb


def run_exp1_stratification(df: pd.DataFrame) -> dict:
    sub = df[df["year"].between(2018, 2026)].copy()
    tier_evolution = {}
    for tier in ("main_top", "findings", "workshop_other"):
        tdf = sub[sub["venue_tier"] == tier]
        yearly = {}
        for y, grp in tdf.groupby("year"):
            n = len(grp)
            yearly[str(int(y))] = {
                "count": int(n),
                "small_pct": round(float((grp["team_tier"] == "small").mean() * 100), 2),
                "medium_pct": round(float((grp["team_tier"] == "medium").mean() * 100), 2),
                "large_pct": round(float((grp["team_tier"] == "large").mean() * 100), 2),
                "median_team_size": float(grp["team_size"].median()),
            }
        tier_evolution[tier] = yearly

    # 2023-2026 top venues (main_top + findings) AI/Cost comparison by team_tier
    top_recent = sub[(sub["venue_tier"].isin(["main_top", "findings"])) & (sub["year"] >= 2023)]
    cost_by_team = {}
    for tt in ("small", "medium", "large"):
        g = top_recent[top_recent["team_tier"] == tt]
        cost_by_team[tt] = {
            "count": int(len(g)),
            "has_compute_heavy_pct": round(float(g["has_compute_heavy"].mean() * 100), 2),
            "has_open_llm_pct": round(float(g["has_open_llm"].mean() * 100), 2),
            "has_closed_api_pct": round(float(g["has_closed_api"].mean() * 100), 2),
            "has_prompt_eval_pct": round(float(g["has_prompt_eval"].mean() * 100), 2),
        }

    return {
        "tier_evolution_2018_2026": tier_evolution,
        "top_venues_2023_2026_ai_signals_by_team": cost_by_team,
    }


def run_exp2_attrition(df: pd.DataFrame) -> dict:
    # Build global active author-years across full ACL Anthology
    author_years: dict[str, set[int]] = defaultdict(set)
    for row in df[["year", "authors_norm"]].itertuples(index=False):
        y = int(row.year)
        for a in str(row.authors_norm).split("; "):
            if a:
                author_years[a].add(y)

    # Focus cohort on top venues (main_top + findings)
    top = df[df["venue_tier"].isin(["main_top", "findings"])]
    cohort_results = {}

    for t in range(2018, 2025):
        yt = top[top["year"] == t]
        author_tiers: dict[str, set[str]] = defaultdict(set)
        for row in yt[["team_tier", "authors_norm"]].itertuples(index=False):
            tt = row.team_tier
            for a in str(row.authors_norm).split("; "):
                if a:
                    author_tiers[a].add(tt)

        small_only = [a for a, ts in author_tiers.items() if ts == {"small"}]
        with_large = [a for a, ts in author_tiers.items() if "large" in ts]

        def attrition_rate(authors: list[str]) -> float:
            if not authors:
                return 0.0
            exited = sum(
                1 for a in authors if (t + 1) not in author_years[a] and (t + 2) not in author_years[a]
            )
            return round(exited / len(authors) * 100, 2)

        s_rate = attrition_rate(small_only)
        l_rate = attrition_rate(with_large)
        cohort_results[str(t)] = {
            "small_only_authors": len(small_only),
            "small_only_2yr_attrition_pct": s_rate,
            "with_large_authors": len(with_large),
            "with_large_2yr_attrition_pct": l_rate,
            "gap_pp": round(s_rate - l_rate, 2),
        }

    return cohort_results


def run_exp3_and_4_semantics(df: pd.DataFrame) -> tuple[dict, dict]:
    top = df[(df["venue_tier"].isin(["main_top", "findings"])) & (df["has_abstract"] == 1)].copy()
    top = top.reset_index(drop=True)
    texts = (top["title"].fillna("") + ". " + top["abstract"].fillna("")).tolist()
    print(f"[Analyze] Computing semantic embeddings for {len(texts):,} top-venue abstracts...")
    emb = compute_embeddings(texts, n_components=128)

    rng = np.random.default_rng(42)
    yearly_sem = {}
    paper_records = []

    for y in range(2018, 2027):
        idx_y = top.index[top["year"] == y].to_numpy()
        idx_hist = top.index[top["year"].isin([y - 2, y - 1])].to_numpy()
        if len(idx_y) == 0:
            continue

        # Epistemic breadth: sample up to 2000 papers
        if len(idx_y) > 2000:
            samp_b = rng.choice(idx_y, size=2000, replace=False)
        else:
            samp_b = idx_y
        E_b = emb[samp_b]
        sim_mat = E_b @ E_b.T
        n_b = len(samp_b)
        mean_sim = (sim_mat.sum() - n_b) / max(1, n_b * (n_b - 1))
        breadth = float(1.0 - mean_sim)

        # 2-year immediate novelty (k=10 nearest neighbors in t-2, t-1)
        if len(idx_y) > 3000:
            samp_n = rng.choice(idx_y, size=3000, replace=False)
        else:
            samp_n = idx_y
        E_q = emb[samp_n]
        E_h = emb[idx_hist]

        # Batched matmul to keep memory low
        k = min(10, len(idx_hist))
        novelties = np.empty(len(samp_n), dtype=np.float32)
        batch_size = 512
        for start in range(0, len(samp_n), batch_size):
            end = min(start + batch_size, len(samp_n))
            sims = E_q[start:end] @ E_h.T
            top_k = np.partition(sims, -k, axis=1)[:, -k:]
            novelties[start:end] = 1.0 - top_k.mean(axis=1)

        tiers_n = top.loc[samp_n, "team_tier"].to_numpy()
        nov_small = float(novelties[tiers_n == "small"].mean()) if np.any(tiers_n == "small") else None
        nov_med = float(novelties[tiers_n == "medium"].mean()) if np.any(tiers_n == "medium") else None
        nov_large = float(novelties[tiers_n == "large"].mean()) if np.any(tiers_n == "large") else None

        yearly_sem[str(y)] = {
            "n_papers_with_abs": int(len(idx_y)),
            "epistemic_breadth": round(breadth, 5),
            "novelty_all": round(float(novelties.mean()), 5),
            "novelty_small": round(nov_small, 5) if nov_small is not None else None,
            "novelty_medium": round(nov_med, 5) if nov_med is not None else None,
            "novelty_large": round(nov_large, 5) if nov_large is not None else None,
        }

        for tier_val, nov_val in zip(tiers_n, novelties):
            paper_records.append((y, tier_val, float(nov_val)))

    # Exp 4: Kitagawa decomposition (2019-2021 vs 2024-2026)
    pdf_nov = pd.DataFrame(paper_records, columns=["year", "team_tier", "novelty"])
    pre = pdf_nov[pdf_nov["year"].isin([2019, 2020, 2021])]
    post = pdf_nov[pdf_nov["year"].isin([2024, 2025, 2026])]

    # Use true population shares from top venues in those periods
    pre_pop = top[top["year"].isin([2019, 2020, 2021])]
    post_pop = top[top["year"].isin([2024, 2025, 2026])]

    comp_effect = 0.0
    behav_effect = 0.0
    group_details = {}
    v0_total = 0.0
    v1_total = 0.0

    for g in ("small", "medium", "large"):
        w0 = float((pre_pop["team_tier"] == g).mean())
        w1 = float((post_pop["team_tier"] == g).mean())
        v0 = float(pre[pre["team_tier"] == g]["novelty"].mean())
        v1 = float(post[post["team_tier"] == g]["novelty"].mean())
        v0_total += w0 * v0
        v1_total += w1 * v1

        c_g = (w1 - w0) * v0
        b_g = w1 * (v1 - v0)
        comp_effect += c_g
        behav_effect += b_g
        group_details[g] = {
            "share_pre_2019_2021": round(w0 * 100, 2),
            "share_post_2024_2026": round(w1 * 100, 2),
            "novelty_pre": round(v0, 5),
            "novelty_post": round(v1, 5),
            "composition_contrib": round(c_g, 6),
            "behavioral_contrib": round(b_g, 6),
        }

    delta_v = v1_total - v0_total
    decomp = {
        "period_pre": "2019-2021",
        "period_post": "2024-2026",
        "novelty_pre_weighted": round(v0_total, 5),
        "novelty_post_weighted": round(v1_total, 5),
        "delta_novelty": round(delta_v, 6),
        "composition_effect_total": round(comp_effect, 6),
        "behavioral_effect_total": round(behav_effect, 6),
        "composition_share_of_delta_pct": round(comp_effect / delta_v * 100, 2) if abs(delta_v) > 1e-9 else None,
        "behavioral_share_of_delta_pct": round(behav_effect / delta_v * 100, 2) if abs(delta_v) > 1e-9 else None,
        "by_team_tier": group_details,
    }
    return yearly_sem, decomp


def write_markdown_report(results: dict) -> None:
    lines = [
        "# ACL Anthology Phase 1 基线实证报告 (2016–2026)",
        "",
        f"- 主库总论文数 (2016–2026): **{results['dataset_overview']['total_rows']:,}**",
        f"- 顶会核心子集 (`main_top + findings`): **{results['dataset_overview']['top_venues_rows']:,}**",
        "",
        "## 1. 本地 ML 环境检测",
        "```json",
        json.dumps(results["ml_environment"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 2. 实验 1：顶会主会 (`main_top`) 大小团队占比演化 (2018–2026)",
        "| 年份 | 论文数 | 小团队 (<=3人) | 大团队 (>=6人) | 中位人数 |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for y, d in results["exp1_stratification"]["tier_evolution_2018_2026"]["main_top"].items():
        lines.append(
            f"| {y} | {d['count']:,} | {d['small_pct']}% | {d['large_pct']}% | {d['median_team_size']} |"
        )

    lines.extend(
        [
            "",
            "### 2023–2026 顶会不同规模团队 AI/成本信号对比",
            "| 团队规模 | 样本数 | 重算力/微调词 | 开源 LLM | 闭源 API | Prompt/评测词 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for tt, d in results["exp1_stratification"]["top_venues_2023_2026_ai_signals_by_team"].items():
        lines.append(
            f"| {tt} | {d['count']:,} | {d['has_compute_heavy_pct']}% | {d['has_open_llm_pct']}% | {d['has_closed_api_pct']}% | {d['has_prompt_eval_pct']}% |"
        )

    lines.extend(
        [
            "",
            "## 3. 实验 2：顶会作者 2 年退出率对比 (2018–2024 队列)",
            "| 队列年份 | 仅小团队作者数 | 小团队 2 年退出率 | 含大团队作者数 | 大团队 2 年退出率 | 差值 (pp) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for y, d in results["exp2_author_attrition"].items():
        lines.append(
            f"| {y} | {d['small_only_authors']:,} | {d['small_only_2yr_attrition_pct']}% | {d['with_large_authors']:,} | {d['with_large_2yr_attrition_pct']}% | {d['gap_pp']} |"
        )

    lines.extend(
        [
            "",
            "## 4. 实验 3：文本语义生态位宽度与 2 年即时新颖度 (TF-IDF+SVD 基线)",
            "| 年份 | 样本数 | 生态位宽度 | 全体新颖度 | 小团队新颖度 | 大团队新颖度 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for y, d in results["exp3_semantic_vitality"].items():
        lines.append(
            f"| {y} | {d['n_papers_with_abs']:,} | {d['epistemic_breadth']} | {d['novelty_all']} | {d['novelty_small']} | {d['novelty_large']} |"
        )

    dec = results["exp4_kitagawa_decomposition"]
    lines.extend(
        [
            "",
            "## 5. 实验 4：Kitagawa 结构分解 (2019–2021 vs 2024–2026)",
            f"- 全体加权新颖度变化 `delta_novelty`: **{dec['delta_novelty']}**",
            f"- 生态结构效应 (小团队份额萎缩贡献): **{dec['composition_effect_total']}** ({dec['composition_share_of_delta_pct']}%)",
            f"- 群体内行为效应 (工具同质化贡献): **{dec['behavioral_effect_total']}** ({dec['behavioral_share_of_delta_pct']}%)",
        ]
    )

    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MASTER_CSV_PATH)

    env_info = check_ml_env()
    exp1 = run_exp1_stratification(df)
    exp2 = run_exp2_attrition(df)
    exp3, exp4 = run_exp3_and_4_semantics(df)

    results = {
        "dataset_overview": {
            "total_rows": int(len(df)),
            "top_venues_rows": int(df["venue_tier"].isin(["main_top", "findings"]).sum()),
        },
        "ml_environment": env_info,
        "exp1_stratification": exp1,
        "exp2_author_attrition": exp2,
        "exp3_semantic_vitality": exp3,
        "exp4_kitagawa_decomposition": exp4,
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    write_markdown_report(results)
    print(f"[Analyze] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
