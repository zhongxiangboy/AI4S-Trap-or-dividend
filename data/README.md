# Datasets

To comply with GitHub's 100 MB file-size limit without requiring Git LFS, the three largest text datasets are stored as `.gz` archives.

## Included Files

| File | Description | Format |
| :--- | :--- | :--- |
| `acl_master_2016_2026.csv.gz` | Cleaned master corpus of 94,026 ACL Anthology papers (2016–2026) | Gzip CSV |
| `acl_top_enriched_openalex.csv.gz` | 41,790 flagship papers (`main_top + findings`) linked to OpenAlex metadata | Gzip CSV |
| `openalex_acl_top_works.jsonl.gz` | Raw cached OpenAlex API responses for matched flagship DOIs | Gzip JSONL |
| `acl_top_phase3_features.csv` | Paper-level semantic novelty, 40-topic IDs, and resource tiers (40,312 papers) | CSV |
| `acl_top_specter2_index.csv` | Row-index alignment table for `SPECTER2` embeddings | CSV |
| `openalex_acl_refs_sample.jsonl` | Stratified OpenAlex `referenced_works` sample (2018–2026) | JSONL |
| `openalex_exited_authors.jsonl` | Global OpenAlex career-tracking cache for 3,000 departed authors | JSONL |

## Decompression

Before running analysis scripts, extract the compressed files:

```bash
python scripts/decompress_data.py
```

To verify archive integrity without extracting:

```bash
python scripts/decompress_data.py --check
```

## Regenerating `SPECTER2` Embeddings

`acl_top_specter2_emb.npy` (40,312 x 768 `float32`, ~118 MB) exceeds GitHub's 100 MB limit and is excluded from version control. After decompressing `acl_top_enriched_openalex.csv`, regenerate it deterministically using:

```bash
python scripts/encode_acl_specter2.py
```
