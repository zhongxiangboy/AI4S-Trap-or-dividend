from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
CACHE_JSONL_PATH = BASE_DIR / "data" / "openalex_exited_authors.jsonl"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase4_true_exit_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase4_true_exit_report.md"

USER_AGENT = "AI4S-Vitality-Probe/0.4 (mailto:research@example.org)"
BATCH_SIZE = 50


def strip_oa_prefix(val: str) -> str:
    if not val:
        return ""
    return re.sub(r"^https?://openalex\.org/", "", str(val).strip())


def load_cache(path: Path) -> tuple[set[str], dict[str, dict]]:
    queried = set()
    authors_by_id: dict[str, dict] = {}
    if not path.exists():
        return queried, authors_by_id
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for aid in rec.get("queried_ids") or []:
                queried.add(aid)
            for a in rec.get("results") or []:
                aid = strip_oa_prefix(a.get("id") or "")
                if aid:
                    authors_by_id[aid] = a
    return queried, authors_by_id


def fetch_authors_batch(batch_ids: list[str]) -> tuple[str, dict | None]:
    filter_val = "|".join(f"https://openalex.org/{aid}" for aid in batch_ids)
    params = urllib.parse.urlencode(
        {
            "filter": f"ids.openalex:{filter_val}",
            "per-page": "50",
            "select": "id,works_count,cited_by_count,counts_by_year",
        }
    )
    url = f"https://api.openalex.org/authors?{params}"
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            time.sleep(0.35)
            return "OK", {"queried_ids": batch_ids, "results": data.get("results") or []}
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    ra_sec = float(ra) if ra else 0.0
                except ValueError:
                    ra_sec = 0.0
                if ra_sec > 60:
                    return f"QUOTA_COOLDOWN:{ra_sec:.0f}s", None
                time.sleep(max(3.0, ra_sec))
            elif exc.code in (500, 502, 503, 504):
                time.sleep(2.0 * attempt)
            else:
                err_body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"OpenAlex HTTP {exc.code}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            time.sleep(2.0 * attempt)
    return "FAILED_RETRIES", None


def two_prop_z_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    p1 = k1 / max(1, n1)
    p2 = k2 / max(1, n2)
    p_pool = (k1 + k2) / max(1, n1 + n2)
    se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    z = (p1 - p2) / se
    p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {
        "p1_pct": round(p1 * 100, 2),
        "p2_pct": round(p2 * 100, 2),
        "diff_pp": round((p1 - p2) * 100, 2),
        "z": round(z, 3),
        "p_value": p_val,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ENRICHED_CSV_PATH)
    sub = df[
        (df["year"].between(2020, 2026))
        & (df["oa_matched"] == 1)
        & (df["inst_types"].fillna("") != "")
    ].copy()

    tier_rank = {
        "academia_small": 1,
        "academia_medium": 2,
        "academia_large": 3,
        "industry_backed": 4,
    }
    rank_to_tier = {v: k for k, v in tier_rank.items()}

    author_last: dict[str, dict] = defaultdict(lambda: {"last_year": 0, "last_tier_rank": 0})
    for r in sub[["year", "has_company_inst", "team_size", "oa_author_ids"]].itertuples(index=False):
        y = int(r.year)
        if int(r.has_company_inst) == 1:
            rk = 4
        elif int(r.team_size) >= 6:
            rk = 3
        elif int(r.team_size) >= 4:
            rk = 2
        else:
            rk = 1
        for aid in str(r.oa_author_ids or "").split("; "):
            aid = aid.strip()
            if not aid:
                continue
            rec = author_last[aid]
            if y > rec["last_year"]:
                rec["last_year"] = y
                rec["last_tier_rank"] = rk
            elif y == rec["last_year"]:
                rec["last_tier_rank"] = max(rec["last_tier_rank"], rk)

    # Filter authors whose last ACL top paper was in 2020..2023 (stopped ACL >= 2 years)
    candidates: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for aid, rec in author_last.items():
        ly = rec["last_year"]
        if 2020 <= ly <= 2023:
            tname = rank_to_tier[rec["last_tier_rank"]]
            if tname in ("academia_small", "academia_large", "industry_backed"):
                candidates[tname].append((aid, ly))

    rng = random.Random(42)
    sampled = []
    for tname in ("academia_small", "academia_large", "industry_backed"):
        pool = sorted(candidates[tname], key=lambda x: x[0])
        chosen = rng.sample(pool, min(1000, len(pool)))
        for aid, ly in chosen:
            sampled.append((aid, tname, ly))

    unique_ids = sorted({aid for aid, _, _ in sampled})
    queried, authors_by_id = load_cache(CACHE_JSONL_PATH)
    remaining = [aid for aid in unique_ids if aid not in queried]
    print(
        f"[TrueExit] Sampled={len(sampled):,}, unique={len(unique_ids):,}, "
        f"cached={len(queried):,}, remaining={len(remaining):,}",
        flush=True,
    )

    if remaining:
        batches = [remaining[i : i + BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
        CACHE_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_JSONL_PATH, "a", encoding="utf-8") as out_f:
            for idx, b in enumerate(batches, start=1):
                status, res = fetch_authors_batch(b)
                if status != "OK" or res is None:
                    print(f"[TrueExit] Stopped at batch {idx}/{len(batches)}: {status}", flush=True)
                    return
                out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                out_f.flush()
                for a in res["results"]:
                    aid = strip_oa_prefix(a.get("id") or "")
                    if aid:
                        authors_by_id[aid] = a
                if idx % 15 == 0 or idx == len(batches):
                    print(f"[TrueExit] Progress: {idx}/{len(batches)} batches", flush=True)

    # Analyze global publication activity in [last_acl_year+1, last_acl_year+2]
    group_stats = {}
    raw_counts = {}
    for tname in ("academia_small", "academia_large", "industry_backed"):
        sub_s = [(aid, ly) for aid, tn, ly in sampled if tn == tname]
        matched = 0
        true_exits = 0
        migrated = 0
        works_counts = []
        early_career_n = 0
        migrated_post_works = []

        for aid, ly in sub_s:
            aobj = authors_by_id.get(aid)
            if not aobj:
                continue
            matched += 1
            wc = int(aobj.get("works_count") or 0)
            works_counts.append(wc)
            if wc <= 5:
                early_career_n += 1

            cby = {
                int(item["year"]): int(item.get("works_count") or 0)
                for item in (aobj.get("counts_by_year") or [])
                if item.get("year") is not None
            }
            post_2yr = cby.get(ly + 1, 0) + cby.get(ly + 2, 0)
            if post_2yr == 0:
                true_exits += 1
            else:
                migrated += 1
                migrated_post_works.append(post_2yr)

        raw_counts[tname] = (true_exits, matched)
        group_stats[tname] = {
            "sampled": len(sub_s),
            "oa_matched": matched,
            "true_academic_exit_n": true_exits,
            "true_academic_exit_pct": round(true_exits / max(1, matched) * 100, 2),
            "venue_migrated_n": migrated,
            "venue_migrated_pct": round(migrated / max(1, matched) * 100, 2),
            "median_total_works_count": float(np.median(works_counts)) if works_counts else 0.0,
            "early_career_le5_works_pct": round(early_career_n / max(1, matched) * 100, 2),
            "migrated_median_2yr_global_works": (
                float(np.median(migrated_post_works)) if migrated_post_works else 0.0
            ),
        }

    tests = {
        "small_vs_large": two_prop_z_test(
            raw_counts["academia_small"][0],
            raw_counts["academia_small"][1],
            raw_counts["academia_large"][0],
            raw_counts["academia_large"][1],
        ),
        "small_vs_industry": two_prop_z_test(
            raw_counts["academia_small"][0],
            raw_counts["academia_small"][1],
            raw_counts["industry_backed"][0],
            raw_counts["industry_backed"][1],
        ),
    }

    results = {
        "definition": "Authors last seen in ACL top venues in 2020-2023 (absent 2024-2026); true_academic_exit = 0 global OpenAlex works in [ly+1, ly+2].",
        "by_last_resource_tier": group_stats,
        "two_proportion_z_tests_true_exit": tests,
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = [
        "# ACL 退圈学者全学术界追踪报告 (跨会转场 vs. 彻底退出学术发表)",
        "",
        "| 末次 ACL 资源层级 | 匹配学者数 | 彻底退出学术界 (`0 篇`) | 跨会/跨领域转场 (`>=1 篇`) | 历史总发文数中位数 | 早期学者 (`<=5 篇`) 占比 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rt in ("academia_small", "academia_large", "industry_backed"):
        d = group_stats[rt]
        lines.append(
            f"| {rt} | {d['oa_matched']:,} | **{d['true_academic_exit_pct']}%** ({d['true_academic_exit_n']}) | "
            f"{d['venue_migrated_pct']}% ({d['venue_migrated_n']}) | {d['median_total_works_count']} | "
            f"{d['early_career_le5_works_pct']}% |"
        )
    lines.extend(
        [
            "",
            f"- **双样本比例检验 (`academia_small` vs `academia_large` 彻底退出率)**: "
            f"diff = **{tests['small_vs_large']['diff_pp']} pp**, z = **{tests['small_vs_large']['z']}**, p = **{tests['small_vs_large']['p_value']:.3e}**",
            f"- **双样本比例检验 (`academia_small` vs `industry_backed` 彻底退出率)**: "
            f"diff = **{tests['small_vs_industry']['diff_pp']} pp**, z = **{tests['small_vs_industry']['z']}**, p = **{tests['small_vs_industry']['p_value']:.3e}**",
        ]
    )
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[TrueExit] Saved {RESULTS_JSON_PATH} and {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
