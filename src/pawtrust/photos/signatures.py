"""Two ways to recognise the same photo after it was altered.

1. Perceptual hash (pHash): a 64-bit signature that changes little when a photo
   is recompressed, resized or recoloured. Cheap enough to run in the browser.
   A mirrored copy is caught by also hashing the mirrored query.
2. Visual embedding (MobileNetV3-Small, pretrained on ImageNet): a vector that
   describes what the photo shows, so it also matches heavy crops. This is the
   machine-learning part. It needs torch and torchvision, which download the
   pretrained weights (about 10 MB) the first time.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------- perceptual hash
def phash64(img: Image.Image) -> np.uint64:
    import imagehash
    bits = imagehash.phash(img.convert("RGB")).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def phash_pair(img: Image.Image) -> tuple[np.uint64, np.uint64]:
    """Hash of the photo and of its mirror image."""
    return phash64(img), phash64(ImageOps.mirror(img))


def hamming_min(queries: np.ndarray, gallery: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For each query hash, the closest gallery hash: (distance in bits, gallery index).

    `queries` may be shape (n,) or (n, k) for k variants of each query (photo and
    mirror); the best variant counts.
    """
    q = queries.reshape(len(queries), -1).astype(np.uint64)
    g = gallery.astype(np.uint64)
    best_d = np.full(len(q), 65, dtype=np.int16)
    best_i = np.full(len(q), -1, dtype=np.int64)
    for s in range(0, len(q), chunk):
        part = q[s:s + chunk]                                    # (c, k)
        x = np.bitwise_xor(part[:, :, None], g[None, None, :])    # (c, k, G)
        d = _POPCOUNT[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1, dtype=np.int16)
        d = d.min(axis=1)                                         # best variant
        best_i[s:s + chunk] = d.argmin(axis=1)
        best_d[s:s + chunk] = d.min(axis=1)
    return best_d, best_i


# ---------------------------------------------------------------- visual embedding
class Embedder:
    """MobileNetV3-Small without its classification layer: 576 numbers per photo."""

    def __init__(self) -> None:
        import torch
        from torchvision import models
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        net = models.mobilenet_v3_small(weights=weights)
        net.classifier = torch.nn.Identity()
        self.net = net.eval()
        self.prep = weights.transforms()
        self.torch = torch
        torch.set_num_threads(max(1, torch.get_num_threads()))

    def __call__(self, images: list[Image.Image], batch: int = 64) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(images), batch):
                x = self.torch.stack([self.prep(im.convert("RGB")) for im in images[s:s + batch]])
                v = self.net(x).numpy()
                out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.vstack(out).astype(np.float32)


def cosine_max(queries: np.ndarray, gallery: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For each query vector (or (n, k, dim) variants), the most similar gallery vector."""
    q = queries if queries.ndim == 3 else queries[:, None, :]
    best_s = np.empty(len(q), dtype=np.float32)
    best_i = np.empty(len(q), dtype=np.int64)
    for s in range(0, len(q), chunk):
        sim = np.einsum("nkd,gd->nkg", q[s:s + chunk], gallery).max(axis=1)
        best_i[s:s + chunk] = sim.argmax(axis=1)
        best_s[s:s + chunk] = sim.max(axis=1)
    return best_s, best_i
