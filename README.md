# Prosperity Without Epistemic Vitality? Academic Team Consolidation and the Citation–Novelty Divide in AI-Era NLP

Reproduction repository (`https://github.com/zhongxiangboy/AI4S-Trap-or-dividend`) containing datasets, analysis pipeline, aggregated empirical outputs, and publication figures for the study investigating organizational consolidation, researcher mobility, and epistemic vitality in flagship NLP publishing (ACL Anthology, 2016–2026).

*(Anonymized for double-blind peer review.)*

## Repository Structure

```text
.
├── data/                   # Cleaned datasets (.csv.gz / .jsonl.gz / .csv / .jsonl)
├── figures/                # Publication-ready figures (PNG 300 dpi + vector PDF)
├── outputs/                # JSON statistical results and Markdown empirical reports
├── scripts/                # End-to-end data processing, embedding, econometric, and plotting scripts
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
└── README.md
```

## Quick Start & Reproduction

1. **Install dependencies** (Python 3.8+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Decompress datasets**:
   ```bash
   python scripts/decompress_data.py
   ```

3. **Run analysis scripts** (without re-querying OpenAlex APIs):
   ```bash
   # Phase 1 & Phase 2 organizational stratification and cohort attrition
   python scripts/analyze_acl_baseline.py
   python scripts/analyze_acl_phase2_openalex.py

   # Optional: regenerate 40,312 x 768 SPECTER2 embeddings (~118 MB, requires GPU)
   python scripts/encode_acl_specter2.py

   # Phase 3 & Phase 4 semantic vitality, within-author FE, style decoupling, Cox PH, and Uzzi checks
   python scripts/analyze_acl_specter2.py
   python scripts/analyze_acl_phase3_deep.py --reuse-semantic
   python scripts/analyze_acl_phase4_style_cox.py
   python scripts/analyze_acl_uzzi_refs.py

   # Phase 5 comprehensive robustness checks (R1-R10, including SPECTER2 proximity adapter)
   python scripts/analyze_acl_phase5_robustness.py
   python scripts/verify_specter2_proximity_adapter.py

   # Regenerate all 10 publication figures
   python scripts/plot_ipm_figures.py
   ```

## Figures Mapping

- `figures/fig01_organizational_restructuring.{png,pdf}` — Organizational restructuring in flagship ACL venues (2020–2026)
- `figures/fig02_impact_novelty_inversion.{png,pdf}` — Impact–novelty inversion across resource tiers
- `figures/fig03_small_team_absorption.{png,pdf}` — Small-team survivors absorbed into large or industry teams within two years
- `figures/fig04_cox_cohort_hazard.{png,pdf}` — Rising attrition hazard by entry cohort (Cox PH)
- `figures/fig05_within_author_fe.{png,pdf}` — Within-author fixed-effects estimates for mobile scholars
- `figures/fig06_semantic_breadth_novelty.{png,pdf}` — Contraction of semantic breadth and size-normalized novelty (2018–2026)
- `figures/fig07_topic_topology_shift.{png,pdf}` — 40-topic semantic topology shift (Top 5 shrinking vs. growing)
- `figures/fig08_topic_niche_specialization.{png,pdf}` — Topic niche specialization across resource tiers (2024–2026)
- `figures/fig09_kitagawa_decomposition.{png,pdf}` — Kitagawa decomposition of size-normalized novelty decline
- `figures/fig10_mirror_inversion.{png,pdf}` — Mirror inversion: drivers of citation impact penalize semantic novelty

## License

Released under the [MIT License](LICENSE). Primary publication records originate from the ACL Anthology and OpenAlex.
