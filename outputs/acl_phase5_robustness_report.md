# Phase 5 Robustness & Sensitivity Battery (R1–R6)

## R1. Mature 4-Year Citation Window (`2020–2022` & `2020–2024`)
- `2020–2022` Median FWCI: small=1.335, large=2.099, industry=1.7
- `2020–2022` Model 4B `academia_large`: coef=0.24322, p=2.70e-13
- `2020–2022` Author FE 2B `academia_large`: coef=0.25275, p=2.02e-21

## R2. Pure University (`only_education`) Subset
- Excluded mixed non-company papers: 5,114; Retained pure edu + company: 26,480
- `Model 4A` `edu_large`: coef=-0.09138
- `2024–2026` Top-5% hit rates: {'edu_small': 6.24, 'edu_medium': 5.61, 'edu_large': 5.09, 'company_affiliated': 3.19}
- `2024–2026` Welch `edu_small` vs `edu_large`: t=7.349, p=2.00e-13

## R3. Two-Way Clustered SEs (Author + Paper) for Within-Author FE
- `Model 2A` `academia_large`: coef=-0.00031, se_twoway=0.0002, p_twoway=0.1221
- `Model 2A` `industry_backed`: coef=-0.00078, se_twoway=0.00021, p_twoway=1.42e-04
- `Model 2B` `academia_large`: coef=0.28977, se_twoway=0.02207, p_twoway=2.16e-39

## R4. Strict `has_prompt_eval_strict` (Excluding `evaluation` & `survey`)
- Prevalence: 57.76% -> 46.52%
- `Model 4A` `has_prompt_eval_strict`: coef=-0.22388, p=3.12e-126
- `Model 4C` `has_prompt_eval_strict`: coef=0.13344, p=9.94e-31

## R5. Large-Team Threshold Sensitivity (`>=5, >=6, >=8, >=10`)
- `ge_5`: share 18.47% -> 45.79%, 4A coef=-0.07807 (p=2.86e-10), 4B coef=0.24488 (p=1.04e-63)
- `ge_6`: share 8.67% -> 34.09%, 4A coef=-0.09612 (p=1.37e-12), 4B coef=0.30862 (p=8.64e-76)
- `ge_8`: share 1.66% -> 16.15%, 4A coef=-0.11753 (p=6.54e-11), 4B coef=0.41275 (p=8.17e-60)
- `ge_10`: share 0.36% -> 7.32%, 4A coef=-0.11564 (p=4.58e-06), 4B coef=0.54443 (p=1.46e-40)

## R6. Venue Stratification, Uniform `M=900` Pool, and Topic `K` Sensitivity
- `M=900` vs `M=1,500` Pearson r: 0.99023 | yearly: {'2018': 0.06737, '2020': 0.06517, '2023': 0.06443, '2026': 0.06144}
- Topic `K` normalized entropy: {'K_20': {'norm_entropy': {'2018': 0.8835, '2024': 0.96, '2026': 0.9342}, 'top5_share_2026_pct': 49.06}, 'K_30': {'norm_entropy': {'2018': 0.9094, '2024': 0.967, '2026': 0.9202}, 'top5_share_2026_pct': 39.54}, 'K_40': {'norm_entropy': {'2018': 0.8973, '2024': 0.9521, '2026': 0.9131}, 'top5_share_2026_pct': 35.53}, 'K_50': {'norm_entropy': {'2018': 0.8945, '2024': 0.9706, '2026': 0.9228}, 'top5_share_2026_pct': 28.58}}
- `main_top` Welch 2024–2026: t=8.337, p=7.61e-17
- `findings` Welch 2024–2026: t=4.646, p=3.39e-06