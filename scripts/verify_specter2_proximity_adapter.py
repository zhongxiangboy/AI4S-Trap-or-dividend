from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
PHASE3_FEAT_CSV = BASE_DIR / "data" / "acl_top_phase3_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RESULTS_JSON_PATH = OUTPUT_DIR / "acl_phase5_proximity_adapter_results.json"
REPORT_MD_PATH = OUTPUT_DIR / "acl_phase5_robustness_report.md"

MODEL_NAME = "allenai/specter2_base"
ADAPTER_REPO = "allenai/specter2"
BATCH_SIZE = 32
MAX_LENGTH = 512


class PfeifferAdapterOutput(nn.Module):
    """Exact Pfeiffer output adapter matching adapter-transformers v3.1.0 allenai/specter2 [PRX]."""

    def __init__(self, orig_output: nn.Module, down_w: torch.Tensor, down_b: torch.Tensor, up_w: torch.Tensor, up_b: torch.Tensor) -> None:
        super().__init__()
        self.orig = orig_output
        self.down_w = nn.Parameter(down_w, requires_grad=False)
        self.down_b = nn.Parameter(down_b, requires_grad=False)
        self.up_w = nn.Parameter(up_w, requires_grad=False)
        self.up_b = nn.Parameter(up_b, requires_grad=False)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        h = self.orig.dense(hidden_states)
        h = self.orig.dropout(h)
        h = h + input_tensor
        h = h + F.linear(F.relu(F.linear(h, self.down_w, self.down_b)), self.up_w, self.up_b)
        return self.orig.LayerNorm(h)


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


def _rank_array(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SPECTER2 proximity adapter verification.")
    device = torch.device("cuda")
    print(f"[R7-PRX] Using GPU: {torch.cuda.get_device_name(0)}", flush=True)

    p3_map: dict[str, tuple[str, float]] = {}
    with open(PHASE3_FEAT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            nov = float(r["norm_novelty"]) if r["norm_novelty"] else float("nan")
            p3_map[r["id"]] = (r["resource_tier"], nov)

    ids, years_l, texts, r_tiers, base_novs = [], [], [], [], []
    with open(ENRICHED_CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("has_abstract") == "1":
                pid = r["id"]
                ids.append(pid)
                years_l.append(int(float(r["year"])))
                texts.append((r.get("title", ""), r.get("abstract", "")))
                rt, bn = p3_map.get(pid, ("unmatched_or_no_inst", float("nan")))
                r_tiers.append(rt)
                base_novs.append(bn)

    n_docs = len(ids)
    years = np.array(years_l, dtype=np.int32)
    r_tiers_arr = np.array(r_tiers)
    base_nov_arr = np.array(base_novs, dtype=np.float64)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    bin_path = hf_hub_download(ADAPTER_REPO, "pytorch_adapter.bin")
    sd = torch.load(bin_path, map_location="cpu")

    for i, layer in enumerate(model.encoder.layer):
        prefix = f"bert.encoder.layer.{i}.output.adapters.[PRX]."
        layer.output = PfeifferAdapterOutput(
            layer.output,
            sd[prefix + "adapter_down.0.weight"],
            sd[prefix + "adapter_down.0.bias"],
            sd[prefix + "adapter_up.weight"],
            sd[prefix + "adapter_up.bias"],
        )
    model = model.to(device)
    model.eval()

    sep = tokenizer.sep_token or "[SEP]"
    fmt_texts = [f"{t} {sep} {a}".strip() for t, a in texts]
    emb = np.empty((n_docs, int(model.config.hidden_size)), dtype=np.float32)

    t0 = time.time()
    n_batches = (n_docs + BATCH_SIZE - 1) // BATCH_SIZE
    with torch.no_grad():
        for b_idx in range(n_batches):
            s = b_idx * BATCH_SIZE
            e = min(s + BATCH_SIZE, n_docs)
            enc = tokenizer(fmt_texts[s:e], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.cuda.amp.autocast():
                out = model(**enc)
                vec = F.normalize(out.last_hidden_state[:, 0, :].float(), p=2, dim=-1)
            emb[s:e] = vec.cpu().numpy()
            if (b_idx + 1) % 250 == 0 or (b_idx + 1) == n_batches:
                print(f"[R7-PRX] Batch {b_idx + 1}/{n_batches} ({e:,}/{n_docs:,}) | {time.time() - t0:.1f}s", flush=True)

    emb_t = torch.from_numpy(emb).to(device)

    breadth = {}
    for y in range(2018, 2027):
        E_y = emb_t[years == y]
        N_y = len(E_y)
        s_vec = E_y.sum(dim=0)
        b_y = 1.0 - (float((s_vec @ s_vec).item()) - N_y) / (N_y * (N_y - 1))
        breadth[str(y)] = round(b_y, 5)

    norm_nov_prx = np.full(n_docs, np.nan, dtype=np.float64)
    rng = np.random.default_rng(42)
    for y in range(2018, 2027):
        idx_y = np.where(years == y)[0]
        idx_h = np.where((years == y - 2) | (years == y - 1))[0]
        E_y = emb_t[idx_y]
        acc = torch.zeros(len(idx_y), dtype=torch.float32, device=device)
        m_draw = min(1500, len(idx_h))
        for _ in range(20):
            E_h = emb_t[rng.choice(idx_h, size=m_draw, replace=False)]
            for s in range(0, len(idx_y), 512):
                e = min(s + 512, len(idx_y))
                top_k, _ = torch.topk(E_y[s:e] @ E_h.T, k=10, dim=1)
                acc[s:e] += 1.0 - top_k.mean(dim=1)
        norm_nov_prx[idx_y] = (acc / 20.0).cpu().numpy()

    valid = ~np.isnan(base_nov_arr) & ~np.isnan(norm_nov_prx)
    pearson_r = float(np.corrcoef(base_nov_arr[valid], norm_nov_prx[valid])[0, 1])
    spearman_r = float(np.corrcoef(_rank_array(base_nov_arr[valid]), _rank_array(norm_nov_prx[valid]))[0, 1])

    post_mask = (years >= 2024) & (years <= 2026) & (r_tiers_arr != "unmatched_or_no_inst")
    is_top5 = np.zeros(n_docs, dtype=np.int32)
    for y in (2024, 2025, 2026):
        ym = post_mask & (years == y)
        q95 = float(np.quantile(norm_nov_prx[ym], 0.95))
        is_top5[ym] = (norm_nov_prx[ym] >= q95).astype(np.int32)

    hit_rates = {
        rt: round(float(is_top5[post_mask & (r_tiers_arr == rt)].mean() * 100), 2)
        for rt in ("academia_small", "academia_medium", "academia_large", "industry_backed")
    }
    welch = welch_t_test(
        norm_nov_prx[post_mask & (r_tiers_arr == "academia_small")],
        norm_nov_prx[post_mask & (r_tiers_arr == "academia_large")],
    )

    res = {
        "n_encoded": int(n_docs),
        "exact_breadth_2018_2026": breadth,
        "corr_with_specter2_base_novelty": {"pearson_r": round(pearson_r, 5), "spearman_r": round(spearman_r, 5)},
        "top5_hit_rates_2024_2026_pct": hit_rates,
        "welch_small_vs_large_2024_2026": welch,
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    if REPORT_MD_PATH.exists():
        txt = REPORT_MD_PATH.read_text(encoding="utf-8")
        txt += (
            f"\n\n## R7. `SPECTER2` `proximity` Adapter (`allenai/specter2`) Comparison\n"
            f"- Breadth 2018 -> 2026: {breadth['2018']} -> {breadth['2026']}\n"
            f"- Correlation with `specter2_base` `norm_novelty`: Pearson r={res['corr_with_specter2_base_novelty']['pearson_r']}, Spearman r={res['corr_with_specter2_base_novelty']['spearman_r']}\n"
            f"- `2024–2026` Top-5% hit rates: {hit_rates}\n"
            f"- `2024–2026` Welch `academia_small` vs `academia_large`: t={welch['t_stat']}, p={welch['p_value']:.2e}, d={welch['cohens_d']}\n"
        )
        REPORT_MD_PATH.write_text(txt, encoding="utf-8")
    print(f"[R7-PRX] Done! Saved {RESULTS_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
