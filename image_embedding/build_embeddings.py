"""
Build image embeddings using any HuggingFace vision model.

Images are read from IMAGE_BASE_DIR (squashFS mounted via Singularity --overlay).
Embeddings are written incrementally via np.memmap — no RAM accumulation.

Output files (named after the model slug):
  Full run  : <slug>.npy  +  <slug>_ids.pkl  +  <slug>.json
  Test mode : <slug>_test10k.npy  +  ...

Usage:
  python build_embeddings.py                            # full run
  python build_embeddings.py --test                     # 10,000-image test
  python build_embeddings.py --model google/other-model
  python build_embeddings.py --image-dir /custom/path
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_MODEL  = "google/siglip2-so400m-patch14-384"
IMAGE_BASE_DIR = "/image_data"     # path inside Singularity after --overlay mounts
ALL_IDS_FILE   = "/scratch/yw8866/rec-tmall/image_sqf/all_ids.txt"
OUT_DIR        = Path(__file__).parent
PATH_CACHE     = OUT_DIR / "image_path_cache.pkl"   # rebuilt once, reused on restarts

BATCH_SIZE  = 256
NUM_WORKERS = 8
TEST_N      = 10_000
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Image path discovery ──────────────────────────────────────────────────────

def scan_image_dir(base: str) -> dict[str, Path]:
    """Walk base directory for *.jpg files; return {item_id: path}."""
    log.info(f"Scanning {base} for images (first run only) ...")
    mapping: dict[str, Path] = {}
    for subfolder in sorted(Path(base).iterdir()):
        if not subfolder.is_dir():
            continue
        for f in subfolder.iterdir():
            if f.suffix == ".jpg":
                mapping[f.stem] = f
    log.info(f"  Found {len(mapping):,} images.")
    return mapping


def load_path_mapping(base: str) -> dict[str, Path]:
    if PATH_CACHE.exists():
        log.info(f"Loading path cache from {PATH_CACHE} ...")
        with open(PATH_CACHE, "rb") as f:
            m = pickle.load(f)
        log.info(f"  {len(m):,} entries.")
        return m
    m = scan_image_dir(base)
    log.info(f"Caching path index to {PATH_CACHE} ...")
    with open(PATH_CACHE, "wb") as f:
        pickle.dump(m, f, protocol=5)
    return m


# ── Dataset ───────────────────────────────────────────────────────────────────

class ImageDataset(Dataset):
    def __init__(self, items: list[tuple[str, Path]], processor):
        self.items     = items
        self.processor = processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item_id, path = self.items[idx]
        try:
            img    = Image.open(path).convert("RGB")
            tensor = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
            return item_id, tensor, True
        except Exception:
            return item_id, torch.zeros(1), False


def collate_fn(batch):
    ok_ids   = [iid for iid, _, ok in batch if ok]
    tensors  = [t   for _,   t, ok in batch if ok]
    bad_ids  = [iid for iid, _, ok in batch if not ok]
    pixels   = torch.stack(tensors) if tensors else None
    return ok_ids, pixels, bad_ids


# ── Model-agnostic embedding ──────────────────────────────────────────────────

def make_encoder(model):
    """
    Return a function (pixel_values) -> embeddings that works for:
      - CLIP / SigLIP family  : model.get_image_features
      - ViT with pooler        : model.vision_model(...).pooler_output
      - Any transformer        : CLS token from last hidden state
    """
    def _to_tensor(out):
        """Unwrap model output objects to a plain tensor."""
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0]
        raise ValueError(f"Cannot extract embedding tensor from {type(out)}")

    if hasattr(model, "get_image_features"):
        log.info("  Encoder strategy: get_image_features()")
        def encode(pv):
            return _to_tensor(model.get_image_features(pixel_values=pv))

    elif hasattr(model, "vision_model"):
        log.info("  Encoder strategy: vision_model().pooler_output")
        def encode(pv):
            return _to_tensor(model.vision_model(pixel_values=pv))

    else:
        log.info("  Encoder strategy: last_hidden_state[:, 0] (CLS token)")
        def encode(pv):
            return _to_tensor(model(pixel_values=pv))

    return encode


def probe_dim(encode_fn, processor, sample_path: Path, device) -> int:
    img    = Image.open(sample_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = encode_fn(inputs["pixel_values"])
    return emb.shape[-1]


# ── Embedding loop ────────────────────────────────────────────────────────────

def embed_all(
    items: list[tuple[str, Path]],
    encode_fn,
    processor,
    device,
    out_npy: Path,
    out_ids: Path,
) -> tuple[int, int]:
    N         = len(items)
    embed_dim = probe_dim(encode_fn, processor, items[0][1], device)
    log.info(f"Embedding dim : {embed_dim}  |  Total images: {N:,}")

    log.info(f"Allocating memmap {out_npy.name}  ({N:,} × {embed_dim} float32) ...")
    emb_map = np.memmap(str(out_npy), dtype="float32", mode="w+", shape=(N, embed_dim))

    use_pin = device.type == "cuda"
    dataset = ImageDataset(items, processor)
    loader  = DataLoader(
        dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=use_pin,
    )

    written    = 0
    n_failed   = 0
    t0         = time.time()
    ordered_ids: list[str] = []

    for ok_ids, pixel_values, bad_ids in loader:
        n_failed += len(bad_ids)
        if pixel_values is None:
            continue

        pixel_values = pixel_values.to(device)
        with torch.no_grad():
            emb = encode_fn(pixel_values).float().cpu().numpy()

        B = len(ok_ids)
        emb_map[written : written + B] = emb
        ordered_ids.extend(ok_ids)
        written += B

        if written % 50_000 == 0 or written + n_failed == N:
            elapsed = time.time() - t0
            rate    = written / elapsed if elapsed else 0
            eta     = (N - written - n_failed) / rate if rate else 0
            log.info(
                f"  {written:,}/{N:,}  failed={n_failed}  "
                f"rate={rate:.0f}/s  eta={eta/60:.1f}m"
            )

    emb_map.flush()

    log.info(f"Saving ID list ({len(ordered_ids):,}) → {out_ids.name}")
    with open(out_ids, "wb") as f:
        pickle.dump(ordered_ids, f, protocol=5)

    if n_failed:
        log.warning(
            f"  {n_failed:,} images failed to load. "
            f"memmap has {N} rows but only first {written} are valid. "
            f"Use shape=({written}, {embed_dim}) when loading."
        )

    return written, embed_dim


# ── Test-mode verification ────────────────────────────────────────────────────

def verify(out_npy: Path, out_ids: Path, n: int, embed_dim: int) -> None:
    log.info("\n── Verification ──────────────────────────────────────────")
    with open(out_ids, "rb") as f:
        ids = pickle.load(f)
    emb = np.memmap(str(out_npy), dtype="float32", mode="r", shape=(n, embed_dim))

    assert len(ids) == n,               f"ID count {len(ids)} != {n}"
    assert emb.shape == (n, embed_dim), f"Shape {emb.shape} != ({n},{embed_dim})"

    nan_rows = int(np.isnan(emb).any(axis=1).sum())
    inf_rows = int(np.isinf(emb).any(axis=1).sum())
    norms    = np.linalg.norm(emb.astype(np.float64), axis=1)
    log.info(f"  Shape          : {emb.shape}")
    log.info(f"  NaN rows       : {nan_rows}")
    log.info(f"  Inf rows       : {inf_rows}")
    log.info(f"  Norm mean/std  : {norms.mean():.4f} / {norms.std():.6f}  "
             f"[min={norms.min():.4f}  max={norms.max():.4f}]")
    log.info(f"  Emb  mean/std  : {emb.mean():.4f} / {emb.std():.4f}")

    # pairwise cosine similarity on a random sample of 1000
    k      = min(1000, n)
    idx    = random.sample(range(n), k)
    normed = emb[idx].astype(np.float64)
    normed /= np.linalg.norm(normed, axis=1, keepdims=True) + 1e-8
    sims   = normed @ normed.T
    np.fill_diagonal(sims, 0.0)
    log.info(f"  Cosine sim ({k} sample): mean={sims.mean():.4f}  max={sims.max():.4f}")

    # unique-embedding check (all-zero rows → failed images sneaked through)
    zero_rows = int((np.abs(emb).sum(axis=1) == 0).sum())
    log.info(f"  All-zero rows  : {zero_rows}")

    assert nan_rows  == 0, "NaN values found in embeddings"
    assert inf_rows  == 0, "Inf values found in embeddings"
    assert zero_rows == 0, "All-zero embedding rows found (failed image loading?)"
    log.info("  All checks passed ✓")
    log.info("──────────────────────────────────────────────────────────\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",     default=DEFAULT_MODEL, help="HuggingFace model ID")
    parser.add_argument("--test",      action="store_true",   help=f"Embed {TEST_N:,} random images for testing")
    parser.add_argument("--image-dir", default=IMAGE_BASE_DIR, help="Base image directory")
    args = parser.parse_args()

    model_slug = args.model.split("/")[-1]
    suffix     = f"_test{TEST_N // 1000}k" if args.test else ""
    out_npy    = OUT_DIR / f"{model_slug}{suffix}.npy"
    out_ids    = OUT_DIR / f"{model_slug}{suffix}_ids.pkl"
    out_meta   = OUT_DIR / f"{model_slug}{suffix}.json"

    log.info(f"Model      : {args.model}")
    log.info(f"Mode       : {'TEST (%d images)' % TEST_N if args.test else 'FULL'}")
    log.info(f"Output     : {out_npy}")

    # valid IDs
    log.info(f"Loading valid IDs ...")
    with open(ALL_IDS_FILE) as f:
        valid_ids = {line.strip() for line in f if line.strip()}
    log.info(f"  {len(valid_ids):,} valid IDs.")

    # path mapping
    path_map = load_path_mapping(args.image_dir)
    items    = [(iid, path_map[iid]) for iid in valid_ids if iid in path_map]
    missing  = len(valid_ids) - len(items)
    if missing:
        log.warning(f"  {missing:,} IDs have no image on disk — skipped.")
    log.info(f"  {len(items):,} images to embed.")

    if args.test:
        items = random.sample(items, min(TEST_N, len(items)))
        log.info(f"  [TEST] Sampled {len(items):,} images.")

    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device     : {device}")
    log.info("Loading model and processor ...")
    processor = AutoProcessor.from_pretrained(args.model)
    dtype     = torch.float16 if device.type == "cuda" else torch.float32
    model     = AutoModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    encode_fn = make_encoder(model)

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
        "n_images":   n_written,
        "embed_dim":  embed_dim,
        "dtype":      "float32",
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