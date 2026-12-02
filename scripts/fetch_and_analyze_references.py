from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MASTER_CSV_PATH = BASE_DIR / "data" / "acl_master_2016_2026.csv"
REFS_CACHE_JSONL = BASE_DIR / "data" / "openalex_acl_refs_sample.jsonl"
OUTPUT_DIR = BASE_DIR / "outputs"
REFS_RESULTS_JSON = OUTPUT_DIR / "acl_phase4_refs_results.json"
REFS_REPORT_MD = OUTPUT_DIR / "acl_phase4_refs_report.md"

USER_AGENT = "AI4S-Vitality-Probe/0.3 (mailto:research@example.org)"
BATCH_SIZE = 35


def norm_doi(doi: str) -> str:
    if not isinstance(doi, str):
        return ""
    s = doi.strip().lower()
    if not s:
        return ""
    return re.sub(r"^https?://doi\.org/", "", s)


def load_cache(path: Path) -> tuple[set[str], dict[str, dict]]:
    queried = set()
    works_by_doi: dict[str, dict] = {}
    if not path.exists():
        return queried, works_by_doi
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for d in rec.get("queried_dois") or []:
                queried.add(d)
            for w in rec.get("results") or []:
                dn = norm_doi(w.get("doi") or "")
                if dn:
                    works_by_doi[dn] = w
    return queried, works_by_doi


def fetch_refs_batch(batch_dois: list[str]) -> tuple[str, dict | None]:
    filter_val = "|".join(f"https://doi.org/{d}" for d in batch_dois)
    params = urllib.parse.urlencode(
        {
            "filter": f"doi:{filter_val}",
            "per-page": "50",
            "select": "id,doi,publication_year,referenced_works",
        }
    )
    url = f"https://api.openalex.org/works?{params}"
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            time.sleep(0.35)
            return "OK", {"queried_dois": batch_dois, "results": data.get("results") or []}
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
                raise
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            time.sleep(2.0 * attempt)
    return "FAILED_RETRIES", None


def analyze_refs(sample_df: pd.DataFrame, works_by_doi: dict[str, dict]) -> dict:
    rng = np.random.default_rng(42)
    yearly = {}
    M_PAPERS = 300
    R_REPS = 20

    for y in range(2018, 2027):
        sub_y = sample_df[sample_df["year"] == y]
        ref_lists = []
        for dn in sub_y["doi_norm"]:
            w = works_by_doi.get(dn)
            if w and (w.get("referenced_works") or []):
                ref_lists.append(w["referenced_works"])

        if len(ref_lists) < 50:
            yearly[str(y)] = {"n_papers_with_refs": len(ref_lists)}
            continue

        ents = []
        cr50s = []
        hhis = []
        m_draw = min(M_PAPERS, len(ref_lists))
        for _ in range(R_REPS):
            idxs = rng.choice(len(ref_lists), size=m_draw, replace=False)
            cnt = Counter()
            for idx in idxs:
                cnt.update(ref_lists[idx])
            tot = sum(cnt.values())
            probs = np.array(list(cnt.values()), dtype=np.float64) / tot
            ents.append(float(-np.sum(probs * np.log(probs))))
            hhis.append(float(np.sum(probs ** 2)))
            top50 = sum(v for _, v in cnt.most_common(50))
            cr50s.append(top50 / tot * 100.0)

        yearly[str(y)] = {
            "n_papers_with_refs": len(ref_lists),
            "mean_refs_per_paper": round(float(np.mean([len(r) for r in ref_lists])), 2),
            "resampled_ref_entropy": round(float(np.mean(ents)), 4),
            "resampled_top50_cr_pct": round(float(np.mean(cr50s)), 2),
            "resampled_ref_hhi": round(float(np.mean(hhis)), 6),
        }

    return {"sample_per_year_target": 450, "resampling_M": M_PAPERS, "yearly_refs": yearly}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MASTER_CSV_PATH)
    top = df[(df["venue_tier"].isin(["main_top", "findings"])) & (df["year"].between(2018, 2026))].copy()
    top["doi_norm"] = top["doi"].fillna("").apply(norm_doi)
    top = top[top["doi_norm"] != ""].copy()

    sample_parts = []
    for y in range(2018, 2027):
        gy = top[top["year"] == y]
        sample_parts.append(gy.sample(n=min(450, len(gy)), random_state=42))
    sample_df = pd.concat(sample_parts, ignore_index=True)

    unique_dois = sorted(set(sample_df["doi_norm"]))
    queried, works_by_doi = load_cache(REFS_CACHE_JSONL)
    remaining = [d for d in unique_dois if d not in queried]

    print(
        f"[Refs] Stratified sample={len(sample_df):,}, unique_dois={len(unique_dois):,}, "
        f"cached={len(queried):,}, remaining={len(remaining):,}",
        flush=True,
    )

    if remaining:
        batches = [remaining[i : i + BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
        REFS_CACHE_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with open(REFS_CACHE_JSONL, "a", encoding="utf-8") as out_f:
            for idx, b in enumerate(batches, start=1):
                status, res = fetch_refs_batch(b)
                if status != "OK" or res is None:
                    print(
                        f"[Refs] Stopped early at batch {idx}/{len(batches)} due to {status}. "
                        f"Cache preserved; rerun after OpenAlex daily quota reset.",
                        flush=True,
                    )
                    return
                out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                out_f.flush()
                for w in res["results"]:
                    dn = norm_doi(w.get("doi") or "")
                    if dn:
                        works_by_doi[dn] = w
                if idx % 20 == 0 or idx == len(batches):
                    print(f"[Refs] Progress: {idx}/{len(batches)} batches", flush=True)

    results = analyze_refs(sample_df, works_by_doi)
    with open(REFS_RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = [
        "# ACL Anthology Phase 4 参考文献集中度报告 (2018–2026)",
        "",
        "| 年份 | 含参考文献论文数 | 篇均参考文献数 | 重抽样参考文献香农熵 | Top 50 文献集中度 (CR50) | 参考文献 HHI |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y, d in results["yearly_refs"].items():
        if "resampled_ref_entropy" in d:
            lines.append(
                f"| {y} | {d['n_papers_with_refs']} | {d['mean_refs_per_paper']} | "
                f"{d['resampled_ref_entropy']} | {d['resampled_top50_cr_pct']}% | {d['resampled_ref_hhi']} |"
            )
    REFS_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Refs] Saved {REFS_RESULTS_JSON} and {REFS_REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
