from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BIB_GZ_PATH = BASE_DIR / "downloads" / "acl" / "anthology+abstracts.bib.gz"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MASTER_CSV_PATH = DATA_DIR / "acl_master_2016_2026.csv"
BUILD_SUMMARY_PATH = OUTPUT_DIR / "acl_master_summary.json"

RE_CLOSED_API = re.compile(
    r"(gpt-4|gpt-3\.5|chatgpt|claude|gemini|o1-preview|o1-mini|o3-mini|openai api)",
    re.IGNORECASE,
)
RE_OPEN_LLM = re.compile(
    r"(llama|qwen|mistral|deepseek|gemma|falcon|bloom|pythia|olmo|vicuna)",
    re.IGNORECASE,
)
RE_COMPUTE_HEAVY = re.compile(
    r"(a100|h100|v100|gpu|tpu|pre-?train|rlhf|\bdpo\b|billion parameter|\b70b\b|\b7b\b|\b13b\b|\b32b\b)",
    re.IGNORECASE,
)
RE_PROMPT_EVAL = re.compile(
    r"(prompt|zero-shot|few-shot|in-context learning|benchmark|evaluation|survey)",
    re.IGNORECASE,
)

RE_NEW_TOP_ID = re.compile(r"^\d{4}\.(acl|emnlp|naacl|eacl)-(long|short|main)\.", re.IGNORECASE)
RE_OLD_TOP_ID = re.compile(r"^[PDNE](16|17|18|19)-[12]\d{3}$", re.IGNORECASE)
RE_FRONTMATTER_ID = re.compile(r"(\.0$|-0$|-000$|000$)")


def clean_latex(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_braces(text: str) -> str:
    return re.sub(r"[{}]", "", text or "").strip()


def normalize_author(name: str) -> str:
    s = strip_braces(name).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_bibtex_fields(body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        key_start = i
        while i < n and (body[i].isalnum() or body[i] in "_-"):
            i += 1
        key = body[key_start:i].strip().lower()
        while i < n and body[i] in " \t\r\n":
            i += 1
        if i >= n or body[i] != "=":
            while i < n and body[i] != ",":
                i += 1
            continue
        i += 1
        while i < n and body[i] in " \t\r\n":
            i += 1
        if i >= n:
            break

        val = ""
        if body[i] == "{":
            depth = 1
            i += 1
            val_start = i
            while i < n and depth > 0:
                ch = body[i]
                if ch == "\\":
                    i += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        val = body[val_start:i]
                        i += 1
                        break
                i += 1
        elif body[i] == '"':
            i += 1
            val_start = i
            while i < n:
                ch = body[i]
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    val = body[val_start:i]
                    i += 1
                    break
                i += 1
        else:
            val_start = i
            while i < n and body[i] not in ",\r\n":
                i += 1
            val = body[val_start:i].strip()

        if key in {"title", "author", "year", "booktitle", "journal", "doi", "url", "abstract"}:
            fields[key] = clean_latex(val)
    return fields


def iter_bibtex_entries(gz_path: Path):
    entry_start_re = re.compile(r"^@(inproceedings|article)\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
    current_type = None
    current_id = None
    buf = []
    brace_depth = 0
    in_entry = False

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not in_entry:
                m = entry_start_re.match(line)
                if m:
                    in_entry = True
                    current_type = m.group(1).lower()
                    current_id = m.group(2).strip()
                    rest = line[m.end():]
                    brace_depth = 1 + rest.count("{") - rest.count("}")
                    buf = [rest]
                    if brace_depth <= 0:
                        body = "".join(buf)
                        yield current_type, current_id, body.rsplit("}", 1)[0]
                        in_entry = False
                        buf = []
                continue

            brace_depth += line.count("{") - line.count("}")
            buf.append(line)
            if brace_depth <= 0:
                body = "".join(buf)
                yield current_type, current_id, body.rsplit("}", 1)[0]
                in_entry = False
                buf = []


def classify_venue_tier(entry_type: str, entry_id: str, venue: str) -> str:
    eid = entry_id.lower()
    v = venue.lower()

    if "findings" in eid or "findings" in v:
        return "findings"

    if entry_type == "article":
        if (
            "transactions of the association for computational linguistics" in v
            or v.strip() == "computational linguistics"
            or ".tacl-" in eid
            or ".cl-" in eid
            or eid.startswith(("q1", "j1"))
        ):
            return "main_top"

    if RE_NEW_TOP_ID.match(entry_id) or RE_OLD_TOP_ID.match(entry_id):
        return "main_top"

    is_main_conf_title = (
        "annual meeting of the association for computational linguistics" in v
        or "conference on empirical methods in natural language processing" in v
        or "north american chapter of the association for computational linguistics" in v
        or "european chapter of the association for computational linguistics" in v
    )
    if is_main_conf_title and not any(
        bad in v for bad in ("workshop", "tutorial", "demonstration", "student research", "industry")
    ):
        return "main_top"

    return "workshop_other"


def main() -> None:
    if not BIB_GZ_PATH.exists():
        raise FileNotFoundError(f"Missing {BIB_GZ_PATH}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    dropped_frontmatter = 0
    year_tier_counts: dict[str, Counter] = defaultdict(Counter)

    for entry_type, entry_id, body in iter_bibtex_entries(BIB_GZ_PATH):
        fields = parse_bibtex_fields(body)
        m_year = re.search(r"(20\d{2})", fields.get("year", ""))
        if not m_year:
            continue
        year = int(m_year.group(1))
        if year < 2016 or year > 2026:
            continue

        title_clean = strip_braces(fields.get("title", ""))
        author_raw = fields.get("author", "").strip()
        if not title_clean or not author_raw:
            continue

        if title_clean.lower().startswith("proceedings of") or RE_FRONTMATTER_ID.search(entry_id):
            dropped_frontmatter += 1
            continue

        authors = [normalize_author(a) for a in re.split(r"\s+and\s+", author_raw) if normalize_author(a)]
        if not authors:
            continue

        team_size = len(authors)
        if team_size <= 3:
            team_tier = "small"
        elif team_size <= 5:
            team_tier = "medium"
        else:
            team_tier = "large"

        venue = strip_braces(fields.get("booktitle") or fields.get("journal") or "")
        venue_tier = classify_venue_tier(entry_type, entry_id, venue)
        abstract = strip_braces(fields.get("abstract", ""))
        text = f"{title_clean} {abstract}"

        rows.append(
            {
                "id": entry_id,
                "entry_type": entry_type,
                "year": year,
                "venue_tier": venue_tier,
                "venue": venue,
                "title": title_clean,
                "abstract": abstract,
                "has_abstract": int(bool(abstract)),
                "authors_norm": "; ".join(authors),
                "team_size": team_size,
                "team_tier": team_tier,
                "doi": fields.get("doi", ""),
                "url": fields.get("url", ""),
                "has_closed_api": int(bool(RE_CLOSED_API.search(text))),
                "has_open_llm": int(bool(RE_OPEN_LLM.search(text))),
                "has_compute_heavy": int(bool(RE_COMPUTE_HEAVY.search(text))),
                "has_prompt_eval": int(bool(RE_PROMPT_EVAL.search(text))),
            }
        )
        year_tier_counts[str(year)][venue_tier] += 1

    fieldnames = [
        "id",
        "entry_type",
        "year",
        "venue_tier",
        "venue",
        "title",
        "abstract",
        "has_abstract",
        "authors_norm",
        "team_size",
        "team_tier",
        "doi",
        "url",
        "has_closed_api",
        "has_open_llm",
        "has_compute_heavy",
        "has_prompt_eval",
    ]
    with open(MASTER_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_rows_2016_2026": len(rows),
        "dropped_frontmatter_or_proceedings": dropped_frontmatter,
        "master_csv_path": str(MASTER_CSV_PATH),
        "by_year_and_tier": {
            y: dict(year_tier_counts[y]) for y in sorted(year_tier_counts.keys())
        },
    }
    with open(BUILD_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
