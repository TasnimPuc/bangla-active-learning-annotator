"""Sentence embeddings for the classifier (multilingual-e5: 'query: ' prefix, L2-normalised), cached in the bucket."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class Encoder:
    def __init__(self, model_id, batch=64, device=None):
        import torch
        from sentence_transformers import SentenceTransformer
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = SentenceTransformer(model_id, device=dev, model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else {})
        self.name, self.batch, self.e5 = model_id, batch, "e5" in model_id.lower()

    def __call__(self, texts):
        t = [("query: " + x) if self.e5 else x for x in texts]
        return np.asarray(self.m.encode(t, batch_size=self.batch, normalize_embeddings=True, show_progress_bar=False), np.float32)


class HashEncoder:
    """Offline stand-in for tests: hashed character 3-grams."""

    def __init__(self, dim=256):
        self.dim, self.name = dim, "hash-3gram"

    def __call__(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            t = f"  {t} "
            for j in range(len(t) - 2):
                out[i, int(hashlib.md5(t[j:j + 3].encode()).hexdigest(), 16) % self.dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def embed(enc, texts, out: Path, store=None, tag="x") -> np.ndarray:
    key = hashlib.sha1((enc.name + "\x00".join(texts)).encode()).hexdigest()[:12]
    f = Path(out) / "emb" / f"{tag}_{enc.name.replace('/', '_')}_{key}.npy"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and store is not None and store.get(f"emb/{f.name}", f):
        log.info("RESUME: %s embeddings from the bucket", tag)
    if f.exists():
        return np.load(f)
    E = enc(list(texts))
    np.save(f, E)
    if store is not None:
        store.put(f, f"emb/{f.name}")
    return E
