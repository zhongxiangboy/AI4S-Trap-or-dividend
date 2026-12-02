from __future__ import annotations

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MASTER_CSV_PATH = BASE_DIR / "data" / "acl_master_2016_2026.csv"
CACHE_JSONL_PATH = BASE_DIR / "data" / "openalex_acl_top_works.jsonl"
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
FETCH_SUMMARY_PATH = BASE_DIR / "outputs" / "openalex_fetch_summary.json"

USER_AGENT = "AI4S-Vitality-Probe/0.2 (mailto:research@example.org)"
BATCH_SIZE = 35
MAX_WORKERS = 1
WRITE_LOCK = threading.Lock()


def norm_doi(doi: str) -> str:
    if not isinstance(doi, str):
        return ""
    s = doi.strip().lower()
    if not s:
        return ""
    return re.sub(r"^https?://doi\.org/", "", s)


def strip_oa_prefix(val: str) -> str:
    if not val:
        return ""
    return re.sub(r"^https?://openalex\.org/", "", str(val).strip())


def fetch_batch(batch_dois: list[str], retries: int = 5) -> dict:
    filter_val = "|".join(f"https://doi.org/{d}" for d in batch_dois)
    params = urllib.parse.urlencode(
        {
            "filter": f"doi:{filter_val}",
            "per-page": "50",
            "select": "id,doi,publication_year,cited_by_count,fwci,authorships,awards,funders",
        }
    )
    url = f"https://api.openalex.org/works?{params}"

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            time.sleep(0.5)
            return {
                "queried_dois": batch_dois,
                "results": data.get("results") or [],
            }
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    ra = float(retry_after) if retry_after else 0.0
                except ValueError:
                    ra = 0.0
                backoff = max(ra, (2 ** attempt) * 2.0)
                print(f"[OpenAlex] HTTP {exc.code}, sleeping {backoff:.1f}s (attempt {attempt}/{retries})", flush=True)
                time.sleep(backoff)
                continue
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAlex HTTP {exc.code}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            backoff = (2 ** attempt) + 0.5
            print(f"[OpenAlex] Network error {exc}, sleeping {backoff:.1f}s (attempt {attempt}/{retries})")
            time.sleep(backoff)

    raise RuntimeError(f"OpenAlex batch failed after {retries} attempts: {last_err}")


def load_cache(cache_path: Path) -> tuple[set[str], dict[str, dict]]:
    queried = set()
    works_by_doi: dict[str, dict] = {}
    if not cache_path.exists():
        return queried, works_by_doi

    with open(cache_path, "r", encoding="utf-8") as f:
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
                d_norm = norm_doi(w.get("doi") or "")
                if d_norm:
                    works_by_doi[d_norm] = w
    return queried, works_by_doi


def extract_work_features(w: dict) -> dict:
    authorships = w.get("authorships") or []
    author_ids = []
    inst_types = set()
    countries = set()
    has_company = 0

    for a in authorships:
        aid = strip_oa_prefix((a.get("author") or {}).get("id") or "")
        if aid:
            author_ids.append(aid)
        for inst in a.get("institutions") or []:
            itype = (inst.get("type") or "").strip().lower()
            if itype:
                inst_types.add(itype)
                if itype == "company":
                    has_company = 1
            cc = (inst.get("country_code") or "").strip().upper()
            if cc:
                countries.add(cc)

    awards = w.get("awards") or []
    funders = w.get("funders") or []
    has_funding = int(bool(awards or funders))

    return {
        "oa_matched": 1,
        "openalex_id": strip_oa_prefix(w.get("id") or ""),
        "cited_by_count": w.get("cited_by_count"),
        "fwci": w.get("fwci"),
        "oa_author_ids": "; ".join(author_ids),
        "has_company_inst": has_company,
        "inst_types": "; ".join(sorted(inst_types)),
        "countries": "; ".join(sorted(countries)),
        "has_funding": has_funding,
        "n_funders": len(funders),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-only", action="store_true", help="Skip HTTP fetch and merge existing cache")
    args = parser.parse_args()

    df = pd.read_csv(MASTER_CSV_PATH)
    top = df[df["venue_tier"].isin(["main_top", "findings"])].copy()
    top["doi_norm"] = top["doi"].fillna("").apply(norm_doi)

    unique_dois = sorted({d for d in top["doi_norm"] if d})
    queried_set, works_by_doi = load_cache(CACHE_JSONL_PATH)
    remaining_dois = [d for d in unique_dois if d not in queried_set]

    print(
        f"[OpenAlex] Top venues rows={len(top):,}, unique DOIs={len(unique_dois):,}, "
        f"cached_queried={len(queried_set):,}, remaining={len(remaining_dois):,}"
    )

    if remaining_dois and not args.merge_only:
        batches = [
            remaining_dois[i : i + BATCH_SIZE]
            for i in range(0, len(remaining_dois), BATCH_SIZE)
        ]
        total_batches = len(batches)
        completed = 0

        CACHE_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_JSONL_PATH, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = {pool.submit(fetch_batch, b): idx for idx, b in enumerate(batches)}
                for fut in as_completed(futures):
                    res = fut.result()
                    with WRITE_LOCK:
                        out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        out_f.flush()
                    for w in res["results"]:
                        d_norm = norm_doi(w.get("doi") or "")
                        if d_norm:
                            works_by_doi[d_norm] = w
                    completed += 1
                    if completed % 50 == 0 or completed == total_batches:
                        print(
                            f"[OpenAlex] Progress: {completed}/{total_batches} batches "
                            f"(matched works in cache: {len(works_by_doi):,})"
                        )

    # Merge back onto top-venue dataframe
    feat_rows = []
    empty_feat = {
        "oa_matched": 0,
        "openalex_id": "",
        "cited_by_count": None,
        "fwci": None,
        "oa_author_ids": "",
        "has_company_inst": 0,
        "inst_types": "",
        "countries": "",
        "has_funding": 0,
        "n_funders": 0,
    }
    for d_norm in top["doi_norm"]:
        w = works_by_doi.get(d_norm)
        if w is not None:
            feat_rows.append(extract_work_features(w))
        else:
            feat_rows.append(empty_feat)

    feat_df = pd.DataFrame(feat_rows, index=top.index)
    enriched = pd.concat([top, feat_df], axis=1)
    ENRICHED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(ENRICHED_CSV_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "top_venues_rows": int(len(enriched)),
        "rows_with_doi": int((enriched["doi_norm"] != "").sum()),
        "oa_matched_rows": int((enriched["oa_matched"] == 1).sum()),
        "match_rate_of_doi_pct": round(
            float((enriched["oa_matched"] == 1).sum() / max(1, (enriched["doi_norm"] != "").sum()) * 100),
            2,
        ),
        "enriched_csv_path": str(ENRICHED_CSV_PATH),
    }
    FETCH_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FETCH_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
