"""
Build product text embeddings using the text encoder of a HuggingFace
vision-language model (e.g. google/siglip2-so400m-patch14-384).

Input : valid_data/tianchi_2014001_rec_tmall_product.txt
        \x01-separated, field 0 = item_id, field 1 = product name (Chinese)
Output: <slug>.npy  +  <slug>_ids.pkl  +  <slug>.json
        Test mode: <slug>_test10k.npy  + ...

The embeddings live in the same vector space as the image embeddings from
build_embeddings.py, enabling cross-modal retrieval.

Usage:
  python build_text_embeddings.py               # full run
  python build_text_embeddings.py --test        # 10,000-item test
  python build_text_embeddings.py --model google/other-model
"""

import argparse
import json
import logging
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_MODEL = "google/siglip2-so400m-patch14-384"
PRODUCT_FILE  = "/scratch/yw8866/rec-tmall/valid_data/tianchi_2014001_rec_tmall_product.txt"
OUT_DIR       = Path(__file__).parent
SEP           = "\x01"
TEXT_FIELD    = 1      # product name/description (Chinese), 0-indexed
MAX_LENGTH    = 64     # SigLIP text encoder max tokens
BATCH_SIZE    = 512
TEST_N        = 10_000
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_items(path: str) -> list[tuple[str, str]]:
    """Return [(item_id, product_name), ...] from product file."""
    items = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split(SEP)
            if len(parts) <= TEXT_FIELD:
                continue
            item_id = parts[0].strip()
            text    = parts[TEXT_FIELD].strip()
            if item_id and text:
                items.append((item_id, text))
    return items


# ── Model-agnostic text encoder ───────────────────────────────────────────────

def _to_tensor(out) -> torch.Tensor:
    """Unwrap model output objects to a plain tensor."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    raise ValueError(f"Cannot extract embedding tensor from {type(out)}")


def make_text_encoder(model):
    """
    Return encode(inputs_dict) -> tensor for:
      - CLIP / SigLIP family : model.get_text_features
      - Models with text_model: model.text_model(...)
      - Fallback             : model(...).last_hidden_state CLS token
    Accepts the full processor output dict so the model receives exactly the
    keys it expects (some models omit attention_mask, others require it).
    """
    if hasattr(model, "get_text_features"):
        log.info("  Encoder strategy: get_text_features()")
        def encode(inputs):
            return _to_tensor(model.get_text_features(**inputs))

    elif hasattr(model, "text_model"):
        log.info("  Encoder strategy: text_model().pooler_output")
        def encode(inputs):
            return _to_tensor(model.text_model(**inputs))

    else:
        log.info("  Encoder strategy: model().last_hidden_state CLS token")
        def encode(inputs):
            return _to_tensor(model(**inputs))

    return encode


def probe_dim(encode_fn, processor, sample_text: str, device) -> int:
    inputs = processor(
        text=[sample_text], return_tensors="pt",
        padding="max_length", truncation=True, max_length=MAX_LENGTH,
    ).to(device)
    with torch.no_grad():
        emb = encode_fn(inputs)
    return emb.shape[-1]


# ── Embedding loop ────────────────────────────────────────────────────────────

def embed_all(
    items: list[tuple[str, str]],
    encode_fn,
    processor,
    device,
    out_npy: Path,
    out_ids: Path,
) -> tuple[int, int]:
    N         = len(items)
    embed_dim = probe_dim(encode_fn, processor, items[0][1], device)
    log.info(f"Embedding dim : {embed_dim}  |  Total items: {N:,}")

    log.info(f"Allocating memmap {out_npy.name}  ({N:,} × {embed_dim} float32) ...")
    emb_map = np.memmap(str(out_npy), dtype="float32", mode="w+", shape=(N, embed_dim))

    written  = 0
    t0       = time.time()
    ids_out: list[str] = []

    for start in range(0, N, BATCH_SIZE):
        batch       = items[start : start + BATCH_SIZE]
        batch_ids   = [iid  for iid, _    in batch]
        batch_texts = [text for _,   text in batch]

        inputs = processor(
            text=batch_texts, return_tensors="pt",
            padding="max_length", truncation=True, max_length=MAX_LENGTH,
        ).to(device)

        with torch.no_grad():
            emb = encode_fn(inputs)
        emb = emb.float().cpu().numpy()

        B = len(batch_ids)
        emb_map[written : written + B] = emb
        ids_out.extend(batch_ids)
        written += B

        if written % 50_000 == 0 or written == N:
            elapsed = time.time() - t0
            rate    = written / elapsed if elapsed else 0
            eta     = (N - written) / rate if rate else 0
            log.info(
                f"  {written:,}/{N:,}  rate={rate:.0f}/s  eta={eta/60:.1f}m"
            )

    emb_map.flush()

    log.info(f"Saving ID list ({len(ids_out):,}) → {out_ids.name}")
    with open(out_ids, "wb") as f:
        pickle.dump(ids_out, f, protocol=5)

    return written, embed_dim


# ── Test-mode verification ────────────────────────────────────────────────────

def verify(out_npy: Path, out_ids: Path, n: int, embed_dim: int) -> None:
    log.info("\n── Verification ──────────────────────────────────────────")
    with open(out_ids, "rb") as f:
        ids = pickle.load(f)
    emb = np.memmap(str(out_npy), dtype="float32", mode="r", shape=(n, embed_dim))

    assert len(ids) == n,               f"ID count {len(ids)} != {n}"
    assert emb.shape == (n, embed_dim), f"Shape {emb.shape} != ({n},{embed_dim})"

    nan_rows  = int(np.isnan(emb).any(axis=1).sum())
    inf_rows  = int(np.isinf(emb).any(axis=1).sum())
    zero_rows = int((np.abs(emb).sum(axis=1) == 0).sum())
    norms     = np.linalg.norm(emb.astype(np.float64), axis=1)

    log.info(f"  Shape          : {emb.shape}")
    log.info(f"  NaN rows       : {nan_rows}")
    log.info(f"  Inf rows       : {inf_rows}")
    log.info(f"  All-zero rows  : {zero_rows}")
    log.info(f"  Norm mean/std  : {norms.mean():.4f} / {norms.std():.6f}  "
             f"[min={norms.min():.4f}  max={norms.max():.4f}]")
    log.info(f"  Emb  mean/std  : {emb.mean():.4f} / {emb.std():.4f}")

    # pairwise cosine on a 1000-item sample
    k      = min(1000, n)
    idx    = random.sample(range(n), k)
    normed = emb[idx].astype(np.float64)
    normed /= np.linalg.norm(normed, axis=1, keepdims=True) + 1e-8
    sims   = normed @ normed.T
    np.fill_diagonal(sims, 0.0)
    log.info(f"  Cosine sim ({k} sample): mean={sims.mean():.4f}  max={sims.max():.4f}")

    assert nan_rows  == 0, "NaN values found in embeddings"
    assert inf_rows  == 0, "Inf values found in embeddings"
    assert zero_rows == 0, "All-zero rows found — encoding may have failed"
    log.info("  All checks passed ✓")
    log.info("──────────────────────────────────────────────────────────\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model ID")
    parser.add_argument("--test",  action="store_true",   help=f"Test mode: embed {TEST_N:,} items")
    args = parser.parse_args()

    model_slug = args.model.split("/")[-1]
    suffix     = f"_test{TEST_N // 1000}k" if args.test else ""
    out_npy    = OUT_DIR / f"{model_slug}{suffix}.npy"
    out_ids    = OUT_DIR / f"{model_slug}{suffix}_ids.pkl"
    out_meta   = OUT_DIR / f"{model_slug}{suffix}.json"

    log.info(f"Model      : {args.model}")
    log.info(f"Mode       : {'TEST (%d items)' % TEST_N if args.test else 'FULL'}")
    log.info(f"Output     : {out_npy}")

    # load product data
    log.info(f"Parsing product file ...")
    items = load_items(PRODUCT_FILE)
    log.info(f"  {len(items):,} items with text.")

    if args.test:
        items = random.sample(items, min(TEST_N, len(items)))
        log.info(f"  [TEST] Sampled {len(items):,} items.")

    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device     : {device}")
    log.info("Loading model and processor ...")
    processor  = AutoProcessor.from_pretrained(args.model)
    dtype      = torch.float16 if device.type == "cuda" else torch.float32
    model      = AutoModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    encode_fn  = make_text_encoder(model)

    # embed
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_written, embed_dim = embed_all(items, encode_fn, processor, device, out_npy, out_ids)

    # verify in test mode
    if args.test:
        verify(out_npy, out_ids, n_written, embed_dim)

    # metadata sidecar
    meta = {
        "model":      args.model,
        "test_mode":  args.test,
        "n_items":    n_written,
        "embed_dim":  embed_dim,
        "dtype":      "float32",
        "text_field": TEXT_FIELD,
        "max_length": MAX_LENGTH,
        "npy_file":   str(out_npy),
        "ids_file":   str(out_ids),
        "load_hint":  (
            f"import numpy as np, pickle\n"
            f"emb = np.memmap('{out_npy}', dtype='float32', mode='r', shape=({n_written}, {embed_dim}))\n"
            f"ids = pickle.load(open('{out_ids}', 'rb'))"
        ),
    }
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Metadata   : {out_meta}")


if __name__ == "__main__":
    main()