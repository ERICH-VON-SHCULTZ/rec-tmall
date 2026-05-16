"""
Cross-modal similarity exploration: image vs text embeddings.

Randomly samples N item IDs that exist in BOTH the image and text embedding
index, loads their embeddings, and reports:
  1. Embedding space alignment  — diagonal (matched) vs off-diagonal cosine sims
  2. Retrieval accuracy          — image→text and text→image top-k recall
  3. Embedding statistics        — norms, mean, std, NaN/Inf counts

Usage:
  python explore_cross_modal.py                  # default 100,000 samples
  python explore_cross_modal.py --n 50000
  python explore_cross_modal.py --image-meta /path/to/image.json \
                                 --text-meta  /path/to/text.json
"""

import argparse
import json
import logging
import pickle
import random
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DEFAULT_IMAGE_META = (
    Path(__file__).parent.parent
    / "image_embedding"
    / "siglip2-so400m-patch14-384.json"
)
DEFAULT_TEXT_META = (
    Path(__file__).parent / "siglip2-so400m-patch14-384.json"
)
SAMPLE_N = 100_000


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_meta(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def load_ids(ids_file: str) -> list[str]:
    with open(ids_file, "rb") as f:
        return pickle.load(f)


def build_index(ids: list[str]) -> dict[str, int]:
    return {iid: i for i, iid in enumerate(ids)}


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix between rows of a and b (float64)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
    return a @ b.T   # (N, N)


def recall_at_k(sim: np.ndarray, ks=(1, 5, 10)) -> dict[int, float]:
    """
    Given an (N, N) similarity matrix where row i should match column i,
    return recall@k for each k.
    """
    N = sim.shape[0]
    # rank each row descending; find position of the diagonal element
    ranks = (sim > sim[np.arange(N), np.arange(N)][:, None]).sum(axis=1)  # 0-based rank
    result = {}
    for k in ks:
        result[k] = float((ranks < k).sum()) / N
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",          type=int,  default=SAMPLE_N, help="Number of shared IDs to sample")
    parser.add_argument("--image-meta", default=str(DEFAULT_IMAGE_META), help="Path to image embedding .json metadata")
    parser.add_argument("--text-meta",  default=str(DEFAULT_TEXT_META),  help="Path to text embedding .json metadata")
    parser.add_argument("--seed",       type=int,  default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ── Load metadata ──────────────────────────────────────────────────────────
    log.info("Loading metadata ...")
    img_meta  = load_meta(Path(args.image_meta))
    txt_meta  = load_meta(Path(args.text_meta))

    log.info(f"  Image embeddings : {img_meta['n_images']:,} items  dim={img_meta['embed_dim']}")
    log.info(f"  Text  embeddings : {txt_meta['n_items']:,}  items  dim={txt_meta['embed_dim']}")

    assert img_meta["embed_dim"] == txt_meta["embed_dim"], (
        f"Dimension mismatch: image={img_meta['embed_dim']} text={txt_meta['embed_dim']}"
    )
    embed_dim = img_meta["embed_dim"]

    # ── Load ID lists and find intersection ───────────────────────────────────
    log.info("Loading ID lists ...")
    img_ids = load_ids(img_meta["ids_file"])
    txt_ids = load_ids(txt_meta["ids_file"])

    img_idx = build_index(img_ids)
    txt_idx = build_index(txt_ids)

    shared_ids = list(set(img_idx.keys()) & set(txt_idx.keys()))
    log.info(f"  Shared IDs : {len(shared_ids):,}  "
             f"(img-only={len(img_ids)-len(shared_ids):,}  "
             f"txt-only={len(txt_ids)-len(shared_ids):,})")

    # ── Sample ────────────────────────────────────────────────────────────────
    n = min(args.n, len(shared_ids))
    sample_ids = random.sample(shared_ids, n)
    log.info(f"Sampling {n:,} shared IDs ...")

    img_rows = np.array([img_idx[iid] for iid in sample_ids])
    txt_rows = np.array([txt_idx[iid] for iid in sample_ids])

    # ── Load embeddings from memmaps ──────────────────────────────────────────
    log.info("Loading image embeddings from memmap ...")
    t0 = time.time()
    img_map = np.memmap(
        img_meta["npy_file"], dtype="float32", mode="r",
        shape=(img_meta["n_images"], embed_dim),
    )
    img_emb = img_map[img_rows].copy().astype(np.float32)
    log.info(f"  Loaded {img_emb.shape}  ({time.time()-t0:.1f}s)")

    log.info("Loading text embeddings from memmap ...")
    t0 = time.time()
    txt_map = np.memmap(
        txt_meta["npy_file"], dtype="float32", mode="r",
        shape=(txt_meta["n_items"], embed_dim),
    )
    txt_emb = txt_map[txt_rows].copy().astype(np.float32)
    log.info(f"  Loaded {txt_emb.shape}  ({time.time()-t0:.1f}s)")

    # ── Basic statistics ──────────────────────────────────────────────────────
    log.info("\n── Embedding statistics ──────────────────────────────────────")
    for name, emb in [("image", img_emb), ("text", txt_emb)]:
        nan_n  = int(np.isnan(emb).any(axis=1).sum())
        inf_n  = int(np.isinf(emb).any(axis=1).sum())
        zero_n = int((np.abs(emb).sum(axis=1) == 0).sum())
        norms  = np.linalg.norm(emb.astype(np.float64), axis=1)
        log.info(f"  [{name:5s}]  NaN={nan_n}  Inf={inf_n}  zero={zero_n}  "
                 f"norm mean={norms.mean():.4f}±{norms.std():.4f}  "
                 f"emb mean={emb.mean():.4f}  std={emb.std():.4f}")

    # ── Cross-modal cosine similarity on a small probe ────────────────────────
    # Full N×N is too large for 100k; use a probe of PROBE_N items
    PROBE_N = min(5_000, n)
    probe_idx = np.random.choice(n, PROBE_N, replace=False)
    img_probe = img_emb[probe_idx]
    txt_probe = txt_emb[probe_idx]

    log.info(f"\n── Cross-modal similarity (probe size={PROBE_N:,}) ─────────────")
    t0 = time.time()
    sim = cosine_sim_matrix(img_probe, txt_probe)
    log.info(f"  Similarity matrix computed ({time.time()-t0:.1f}s)")

    diag      = sim[np.arange(PROBE_N), np.arange(PROBE_N)]
    off_mask  = ~np.eye(PROBE_N, dtype=bool)
    off_diag  = sim[off_mask]

    log.info(f"  Diagonal   (matched pairs) : mean={diag.mean():.4f}  "
             f"std={diag.std():.4f}  min={diag.min():.4f}  max={diag.max():.4f}")
    log.info(f"  Off-diag   (random pairs)  : mean={off_diag.mean():.4f}  "
             f"std={off_diag.std():.4f}  min={off_diag.min():.4f}  max={off_diag.max():.4f}")
    log.info(f"  Alignment gap (diag-offdiag mean): {diag.mean()-off_diag.mean():.4f}")

    pct_pos = float((diag > 0).sum()) / PROBE_N * 100
    log.info(f"  Matched pairs with sim > 0 : {pct_pos:.1f}%")

    # sim percentiles for matched pairs
    pcts = np.percentile(diag, [10, 25, 50, 75, 90])
    log.info(f"  Diagonal percentiles [10,25,50,75,90]: "
             f"{pcts[0]:.4f}  {pcts[1]:.4f}  {pcts[2]:.4f}  {pcts[3]:.4f}  {pcts[4]:.4f}")

    # ── Retrieval accuracy ────────────────────────────────────────────────────
    log.info(f"\n── Retrieval accuracy (probe={PROBE_N:,}) ───────────────────────")

    # image → text: for each image, rank all texts and find its matched text
    img2txt_recall = recall_at_k(sim, ks=(1, 5, 10))
    log.info("  Image → Text retrieval:")
    for k, r in img2txt_recall.items():
        log.info(f"    Recall@{k:2d} = {r*100:.2f}%")

    # text → image: transpose sim matrix
    txt2img_recall = recall_at_k(sim.T, ks=(1, 5, 10))
    log.info("  Text → Image retrieval:")
    for k, r in txt2img_recall.items():
        log.info(f"    Recall@{k:2d} = {r*100:.2f}%")

    # ── Intra-modal cosine similarity (sanity: image vs image) ────────────────
    log.info(f"\n── Intra-modal similarity (sanity check, probe={PROBE_N:,}) ─────")
    for name, emb in [("image", img_probe), ("text", txt_probe)]:
        sim_intra = cosine_sim_matrix(emb.copy(), emb.copy())
        off = sim_intra[~np.eye(PROBE_N, dtype=bool)]
        log.info(f"  [{name:5s}] off-diag mean={off.mean():.4f}  std={off.std():.4f}  "
                 f"max={off.max():.4f}")

    # ── Nearest-neighbour examples ────────────────────────────────────────────
    log.info(f"\n── Nearest-neighbour examples (top-5 text matches for 5 random images) ─")
    example_idx = np.random.choice(PROBE_N, 5, replace=False)
    for ei in example_idx:
        item_id     = sample_ids[probe_idx[ei]]
        scores      = sim[ei]            # cosine sim of this image to all probe texts
        top5        = np.argsort(scores)[::-1][:5]
        top5_ids    = [sample_ids[probe_idx[j]] for j in top5]
        top5_scores = [scores[j] for j in top5]
        match_rank  = int((scores > scores[ei]).sum()) + 1  # 1-based rank of correct match
        log.info(f"  item {item_id}  (matched text rank={match_rank})")
        for rank, (tid, sc) in enumerate(zip(top5_ids, top5_scores), 1):
            marker = " ← correct" if tid == item_id else ""
            log.info(f"    {rank}. {tid}  sim={sc:.4f}{marker}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()