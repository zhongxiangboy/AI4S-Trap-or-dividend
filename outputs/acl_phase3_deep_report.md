# ACL Anthology Phase 3 深度实证报告 (冲刺 *IP&M* 顶刊版)

## 1. 等规模历史库校准 (`M=1,500, R=20`) 后的语义新颖度与分解
| 年份 | 论文数 | 全体校准新颖度 | 小团队 | 大团队 | 主题香农熵 | Top 5 热门主题份额 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2018 | 1,341 | 0.06673 | 0.06753 | 0.06673 | 3.2941 | 35.2% |
| 2019 | 1,839 | 0.06166 | 0.06204 | 0.06075 | 3.3394 | 32.79% |
| 2020 | 2,064 | 0.0608 | 0.06167 | 0.06037 | 3.432 | 31.83% |
| 2021 | 2,921 | 0.0608 | 0.06197 | 0.0592 | 3.476 | 27.56% |
| 2022 | 3,241 | 0.05961 | 0.06069 | 0.05855 | 3.4993 | 26.75% |
| 2023 | 4,703 | 0.06019 | 0.06154 | 0.05886 | 3.557 | 24.24% |
| 2024 | 5,490 | 0.05959 | 0.061 | 0.05875 | 3.5756 | 23.77% |
| 2025 | 6,903 | 0.05799 | 0.05979 | 0.05689 | 3.5269 | 26.35% |
| 2026 | 10,845 | 0.05778 | 0.05905 | 0.05697 | 3.4262 | 31.61% |

- **2024–2026 校准后 `academia_small` vs `academia_large` Welch's t-test**: diff = **0.00226**, t = **9.348**, p = **8.912e-21**, Cohen's d = **0.1888**
- **校准后 Kitagawa 分解 (团队规模 2019–2021 vs 2024–2026)**: `delta` = **-0.002761** [-0.003137, -0.002436], 结构效应 = **-0.000401** (14.51%), 行为同质化效应 = **-0.00236** (85.49%)

## 2. 40-Topic 语义拓扑坍塌：扩张最快 vs 萎缩最快主题 (2020–2021 → 2024–2026)
### 扩张最快 Top 5 主题
- Topic 38 (`reasoning, mathematical, cot, llms, math, problems`): 0.88% → **5.86%** (+4.98 pp)
- Topic 2 (`agents, agent, memory, planning, tool, multi-agent`): 0.12% → **4.87%** (+4.75 pp)
- Topic 39 (`reward, reinforcement, policy, reasoning, rewards, optimization`): 0.32% → **3.98%** (+3.66 pp)
- Topic 18 (`prompt, llms, instruction, prompts, instructions, in-context`): 1.0% → **4.45%** (+3.45 pp)
- Topic 21 (`attacks, attack, adversarial, safety, privacy, jailbreak`): 1.91% → **5.17%** (+3.27 pp)

### 萎缩最快 Top 5 主题
- Topic 0 (`dialogue, dialog, conversation, conversational, response, dialogues`): 7.28% → **2.27%** (-5.01 pp)
- Topic 17 (`translation, machine, nmt, neural, multilingual, bleu`): 5.82% → **1.04%** (-4.78 pp)
- Topic 37 (`parsing, dependency, parser, semantic, syntactic, parsers`): 5.12% → **0.54%** (-4.57 pp)
- Topic 10 (`entity, ner, named, entities, recognition, linking`): 4.29% → **0.82%** (-3.48 pp)
- Topic 20 (`word, embeddings, embedding, semantic, sentence, similarity`): 4.35% → **0.92%** (-3.43 pp)

### 2024–2026 不同资源层级在热门 vs 长尾主题的分布
| 资源层级 | 样本数 | 落入 Top 5 热门主题 | 落入长尾 20 主题 | Top 5% 校准新颖度命中率 |
| :---: | :---: | :---: | :---: | :---: |
| industry_backed | 3,955 | 30.27% | 19.67% | 3.19% (0.64x) |
| academia_large | 5,996 | 26.55% | 24.4% | 4.9% (0.98x) |
| academia_medium | 5,069 | 23.08% | 31.43% | 5.46% (1.09x) |
| academia_small | 4,138 | 19.09% | 38.67% | 6.33% (1.27x) |

## 3. 作者个体固定效应因果检验 (Within-Author + Year + Venue + Topic FE, 参照组=`academia_small`)
- **Model 2A (`norm_novelty`)** [N=86,676, 流动学者=15,176]:
  - `rt_academia_medium`: coef = **-7e-05** (SE=0.00013, t=-0.563, p=5.733e-01)
  - `rt_academia_large`: coef = **-0.00031** (SE=0.00014, t=-2.279, p=2.268e-02)
  - `rt_industry_backed`: coef = **-0.00078** (SE=0.00014, t=-5.515, p=3.482e-08)
- **Model 2B (`log1p(fwci)`, 2020–2025)** [N=69,346, 流动学者=11,608]:
  - `rt_academia_medium`: coef = **0.09107** (SE=0.01199, t=7.594, p=3.105e-14)
  - `rt_academia_large`: coef = **0.28977** (SE=0.01402, t=20.674, p=5.892e-95)
  - `rt_industry_backed`: coef = **0.25295** (SE=0.01407, t=17.974, p=3.108e-72)

## 4. 论文层面多元回归 (控制 Year + Venue + Topic FE, HC3 稳健标准误)
- **Model 4A (`z_novelty` 决定因素, 2020–2026, R2=0.3636)**:
  - `rt_academia_medium`: coef = **-0.04597** (t=-3.554, p=3.793e-04)
  - `rt_academia_large`: coef = **-0.09612** (t=-7.087, p=1.369e-12)
  - `rt_industry_backed`: coef = **-0.16514** (t=-12.6, p=2.102e-36)
  - `has_funding`: coef = **-0.03851** (t=-3.986, p=6.731e-05)
  - `has_closed_api`: coef = **-0.05049** (t=-2.668, p=7.639e-03)
  - `has_open_llm`: coef = **-0.09054** (t=-5.146, p=2.661e-07)
  - `has_compute_heavy`: coef = **-0.20223** (t=-20.434, p=8.331e-93)
  - `has_prompt_eval`: coef = **-0.19065** (t=-19.846, p=1.203e-87)
- **Model 4C (`log1p(fwci)` 交互检验, 2020–2025, R2=0.1564)**:
  - `z_novelty`: coef = **-0.04972** (t=-4.647, p=3.367e-06)
  - `rt_academia_medium`: coef = **0.10983** (t=7.585, p=3.329e-14)
  - `rt_academia_large`: coef = **0.31081** (t=18.684, p=6.661e-78)
  - `rt_industry_backed`: coef = **0.19201** (t=12.908, p=4.076e-38)
  - `has_funding`: coef = **0.0205** (t=1.778, p=7.540e-02)
  - `has_closed_api`: coef = **0.25938** (t=8.821, p=1.139e-18)
  - `has_open_llm`: coef = **0.09436** (t=3.218, p=1.291e-03)
  - `has_compute_heavy`: coef = **0.03864** (t=3.211, p=1.322e-03)
  - `has_prompt_eval`: coef = **0.14338** (t=12.957, p=2.143e-38)
  - `z_nov_x_post2023`: coef = **0.0743** (t=6.413, p=1.427e-10)
  - `z_nov_x_acad_large`: coef = **-0.00674** (t=-0.448, p=6.541e-01)
  - `z_nov_x_industry`: coef = **-0.03961** (t=-2.968, p=2.997e-03)