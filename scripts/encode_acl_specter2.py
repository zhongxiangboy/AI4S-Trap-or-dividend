from __future__ import annotations

import os
import time
from pathlib import Path


import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV_PATH = BASE_DIR / "data" / "acl_top_enriched_openalex.csv"
EMB_NPY_PATH = BASE_DIR / "data" / "acl_top_specter2_emb.npy"
INDEX_CSV_PATH = BASE_DIR / "data" / "acl_top_specter2_index.csv"

MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 32
MAX_LENGTH = 512


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in current environment; expected RTX 2060 GPU.")

    device = torch.device("cuda")
    print(f"[SPECTER2] Using GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"[SPECTER2] HF_HOME={os.environ.get('HF_HOME', 'default')}", flush=True)

    df = pd.read_csv(ENRICHED_CSV_PATH)
    sub = df[df["has_abstract"] == 1].copy().reset_index(drop=True)
    n_docs = len(sub)
    print(f"[SPECTER2] Loaded {n_docs:,} papers with abstracts.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    sep = tokenizer.sep_token or "[SEP]"
    titles = sub["title"].fillna("").astype(str).tolist()
    abstracts = sub["abstract"].fillna("").astype(str).tolist()
    texts = [f"{t} {sep} {a}".strip() for t, a in zip(titles, abstracts)]

    hidden_size = int(model.config.hidden_size)
    embeddings = np.empty((n_docs, hidden_size), dtype=np.float32)

    t0 = time.time()
    n_batches = (n_docs + BATCH_SIZE - 1) // BATCH_SIZE

    with torch.no_grad():
        for b_idx in range(n_batches):
            start = b_idx * BATCH_SIZE
            end = min(start + BATCH_SIZE, n_docs)
            batch_texts = texts[start:end]

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}

            with torch.cuda.amp.autocast():
                out = model(**enc)
                cls_vec = out.last_hidden_state[:, 0, :]
                cls_vec = F.normalize(cls_vec.float(), p=2, dim=-1)

            embeddings[start:end] = cls_vec.cpu().numpy()

            if (b_idx + 1) % 100 == 0 or (b_idx + 1) == n_batches:
                elapsed = time.time() - t0
                rate = end / max(elapsed, 1e-6)
                eta = (n_docs - end) / max(rate, 1e-6)
                print(
                    f"[SPECTER2] Batch {b_idx + 1}/{n_batches} ({end:,}/{n_docs:,}) | "
                    f"elapsed={elapsed:.1f}s | rate={rate:.1f} docs/s | ETA={eta:.1f}s",
                    flush=True,
                )

    EMB_NPY_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_NPY_PATH, embeddings)

    idx_df = pd.DataFrame(
        {
            "emb_idx": np.arange(n_docs, dtype=int),
            "id": sub["id"],
            "year": sub["year"],
            "venue_tier": sub["venue_tier"],
            "team_size": sub["team_size"],
            "team_tier": sub["team_tier"],
            "oa_matched": sub["oa_matched"],
            "has_company_inst": sub["has_company_inst"],
            "inst_types": sub["inst_types"].fillna(""),
        }
    )
    idx_df.to_csv(INDEX_CSV_PATH, index=False, encoding="utf-8-sig")
    print(
        f"[SPECTER2] Done! Saved {EMB_NPY_PATH} {embeddings.shape} and {INDEX_CSV_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
