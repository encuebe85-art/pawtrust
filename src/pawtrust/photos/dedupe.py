"""Find photos that are repeated inside the real PetFinder.my data.

No simulation: every photo is hashed (pHash, 64 bits) and pairs that differ by
at most `--max-bits` bits are reported. Pairs are found with four 16-bit bands:
two hashes within 3 bits always share at least one band exactly, so only those
candidates are compared (no 58,000 x 58,000 comparison).

For Adoption photos (named <PetID>-<n>.jpg) each pair is classed with train.csv:
  - same_profile: two photos of the same listing (normal: burst shots, re-uploads)
  - same_rescuer: one rescuer reusing a photo across two listings
  - different_rescuers: the same photo in listings of two different rescuers,
    the pattern of a recycled-photo scam

Counts and a few examples go to results/photos/duplicates_es.md. The full list
of pairs and a preview sheet go to reports/, which is not published (rule B.4).

Usage:
    python -m pawtrust.photos.dedupe --source both
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from pawtrust.photos.signatures import phash64

SOURCES = {
    "pawpularity": "data/raw/petfinder-pawpularity-score/train",
    "adoption": "data/raw/petfinder-adoption-prediction/train_images",
}
ADOPTION_CSV = "data/raw/petfinder-adoption-prediction/train/train.csv"
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hash_file(path: str) -> tuple[str, int]:
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((256, 256))
        return path, int(phash64(img))
    except Exception:
        return path, -1


def hash_folder(folder: Path, workers: int) -> pd.DataFrame:
    files = sorted(str(p) for p in folder.glob("*.jpg"))
    if not files:
        raise SystemExit(f"No .jpg photos in {folder}. Run scripts/download_data.sh first.")
    with Pool(workers) as pool:
        rows = pool.map(_hash_file, files, chunksize=64)
    df = pd.DataFrame(rows, columns=["path", "phash"])
    bad = int((df["phash"] < 0).sum())
    if bad:
        print(f"  {bad} unreadable files skipped")
    df = df[df["phash"] >= 0].reset_index(drop=True)
    df["file"] = df["path"].map(lambda p: Path(p).name)
    return df


def near_pairs(hashes: np.ndarray, max_bits: int) -> list[tuple[int, int, int]]:
    """Index pairs (i, j, distance) with Hamming distance <= max_bits (max_bits <= 3 is exact)."""
    h = hashes.astype(np.uint64)
    cand: set[tuple[int, int]] = set()
    for b in range(4):
        band = ((h >> np.uint64(16 * b)) & np.uint64(0xFFFF)).astype(np.int64)
        groups = defaultdict(list)
        for idx, key in enumerate(band):
            groups[key].append(idx)
        for members in groups.values():
            if 1 < len(members) <= 200:       # very common bands are flat images: skip
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        cand.add((members[x], members[y]))
    out = []
    for i, j in cand:
        d = int(_POP[np.frombuffer(np.uint64(h[i] ^ h[j]).tobytes(), dtype=np.uint8)].sum())
        if d <= max_bits:
            out.append((i, j, d))
    return sorted(out, key=lambda t: (t[2], t[0]))


def classify_adoption(pairs: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    pets = pd.read_csv(csv_path, usecols=["PetID", "RescuerID"]).set_index("PetID")["RescuerID"]
    for side in ("a", "b"):
        pairs[f"pet_{side}"] = pairs[f"file_{side}"].str.rsplit("-", n=1).str[0]
        pairs[f"rescuer_{side}"] = pairs[f"pet_{side}"].map(pets)
    pairs["kind"] = np.where(pairs["pet_a"] == pairs["pet_b"], "same_profile",
                    np.where(pairs["rescuer_a"] == pairs["rescuer_b"], "same_rescuer", "different_rescuers"))
    return pairs


def preview(pairs: pd.DataFrame, out: Path, n: int = 24) -> None:
    """Side-by-side thumbnails of the first n pairs, to check them by eye."""
    rows = pairs.head(n)
    if rows.empty:
        return
    t = 180
    sheet = Image.new("RGB", (2 * t + 30, len(rows) * (t + 10)), "white")
    for k, (_, r) in enumerate(rows.iterrows()):
        for c, p in enumerate((r["path_a"], r["path_b"])):
            im = Image.open(p).convert("RGB")
            im.thumbnail((t, t))
            sheet.paste(im, (c * (t + 30), k * (t + 10)))
    sheet.save(out, quality=85)


KIND_ES = {"same_profile": "Mismo perfil (dos fotos del mismo anuncio)",
           "same_rescuer": "Mismo rescatista, anuncios distintos",
           "different_rescuers": "Rescatistas distintos"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["pawpularity", "adoption", "both"], default="both")
    ap.add_argument("--max-bits", type=int, default=3, help="0 = identical; up to 3 found exactly")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results/photos")
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args()
    max_bits = min(args.max_bits, 3)

    t0 = time.time()
    out, rep = Path(args.out), Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    lines = ["# PawTrust - fotos repetidas en los datos reales de PetFinder.my", "",
             f"Huella perceptual de cada foto; se reportan pares con {max_bits} bits de diferencia o menos "
             "(0 = identicas). Sin simulacion.", ""]
    sources = ["pawpularity", "adoption"] if args.source == "both" else [args.source]
    for src in sources:
        print(f"Hashing {src} photos with {args.workers} workers...")
        df = hash_folder(Path(SOURCES[src]), args.workers)
        found = near_pairs(df["phash"].to_numpy(), max_bits)
        pairs = pd.DataFrame([{"file_a": df.at[i, "file"], "file_b": df.at[j, "file"],
                               "path_a": df.at[i, "path"], "path_b": df.at[j, "path"], "bits": d}
                              for i, j, d in found],
                             columns=["file_a", "file_b", "path_a", "path_b", "bits"])
        in_pairs = len(set(pairs["file_a"]) | set(pairs["file_b"])) if len(pairs) else 0
        lines += [f"## {src.capitalize()}", "",
                  f"Fotos revisadas: {len(df):,}. Pares repetidos: {len(pairs):,}. "
                  f"Fotos que aparecen en algun par: {in_pairs:,} ({in_pairs / len(df):.2%}).", ""]
        if src == "adoption" and len(pairs):
            pairs = classify_adoption(pairs, Path(ADOPTION_CSV))
            counts = pairs["kind"].value_counts()
            lines += ["| Tipo de par | Pares | Identicas (0 bits) |", "|---|---|---|"]
            for k in ("same_profile", "same_rescuer", "different_rescuers"):
                n = int(counts.get(k, 0))
                z = int(((pairs["kind"] == k) & (pairs["bits"] == 0)).sum())
                lines.append(f"| {KIND_ES[k]} | {n:,} | {z:,} |")
            cross = pairs[pairs["kind"] == "different_rescuers"]
            lines += ["", f"Rescatistas involucrados en pares entre rescatistas distintos: "
                          f"{len(set(cross['rescuer_a']) | set(cross['rescuer_b'])):,}.", ""]
            preview(cross, rep / "duplicates_adoption_cross_rescuers.jpg")
        elif len(pairs):
            preview(pairs, rep / f"duplicates_{src}.jpg")
        pairs.drop(columns=["path_a", "path_b"]).to_csv(rep / f"duplicates_{src}.csv", index=False)
    lines += [f"Tiempo total: {time.time() - t0:.0f} s.",
              "La lista completa de pares y una hoja de vista previa estan en reports/ (no se publican).", ""]
    text = "\n".join(lines)
    (out / "duplicates_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
