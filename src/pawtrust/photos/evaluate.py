"""Measure the recycled-photo detector on real Pawpularity photos.

Setup, as an auditor would test a duplicate-invoice control:
  - Gallery: photos already used in earlier campaigns (default 3,000).
  - Positives: altered copies of gallery photos (default 1,000 sources x 9
    alterations). Each should match its own source.
  - Negatives: photos that were never used (default 1,000), as they are and
    altered. They should match nothing. Half of them set the threshold so that
    at most 1% of new photos are flagged; the other half measure that rate
    honestly.

Also reports near-identical pairs that already exist inside the gallery: real
duplicates in Pawpularity, found with no simulation at all.

Usage:
    python -m pawtrust.photos.evaluate --method phash
    python -m pawtrust.photos.evaluate --method both        # needs torch + torchvision
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pawtrust.photos.alter import ALTERATIONS
from pawtrust.photos.signatures import cosine_max, hamming_min, phash_pair

MAX_SIDE = 512          # photos are shrunk on load: same signatures, far faster
TARGET_FALSE_ALARMS = 0.01


def load(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def build_sets(files: list[Path], n_gallery: int, n_sources: int, n_outside: int, rng: np.random.Generator) -> dict:
    files = [files[i] for i in rng.permutation(len(files))]
    if len(files) < n_gallery + n_outside:
        raise SystemExit(f"Only {len(files)} photos; lower --n-gallery or --n-outside")
    gallery = [load(p) for p in files[:n_gallery]]
    outside = [load(p) for p in files[n_gallery:n_gallery + n_outside]]
    src_idx = rng.choice(n_gallery, size=min(n_sources, n_gallery), replace=False)
    positives, pos_src, pos_kind = [], [], []
    for name, fn in ALTERATIONS.items():
        for i in src_idx:
            positives.append(fn(gallery[i], rng))
            pos_src.append(int(i))
            pos_kind.append(name)
    out_altered = [ALTERATIONS["combo"](im, rng) for im in outside]
    half = n_outside // 2
    return {
        "gallery_files": [p.name for p in files[:n_gallery]],
        "gallery": gallery, "positives": positives, "pos_src": np.array(pos_src), "pos_kind": np.array(pos_kind),
        "neg_calib": outside[:half] + out_altered[:half],
        "neg_test": outside[half:] + out_altered[half:],
    }


def evaluate_scores(pos_score, pos_best, pos_src, pos_kind, neg_calib, neg_test, higher_is_match: bool) -> dict:
    """Pick the threshold on the calibration negatives, then measure."""
    sign = 1 if higher_is_match else -1
    calib = sign * np.asarray(neg_calib, dtype=float)
    thr = np.quantile(calib, 1 - TARGET_FALSE_ALARMS)     # flagged = sign*score > thr
    flagged_pos = (sign * np.asarray(pos_score, dtype=float) > thr) & (pos_best == pos_src)
    flagged_neg = sign * np.asarray(neg_test, dtype=float) > thr
    by_kind = {k: round(float(flagged_pos[pos_kind == k].mean()), 3) for k in dict.fromkeys(pos_kind)}
    return {
        "threshold": round(float(sign * thr), 4),
        "recall_all": round(float(flagged_pos.mean()), 3),
        "recall_by_alteration": by_kind,
        "false_alarm_rate_test": round(float(flagged_neg.mean()), 4),
        "flagged": flagged_pos, "flagged_neg": flagged_neg,
    }


def run_phash(sets: dict) -> dict:
    g = np.array([phash_pair(im)[0] for im in sets["gallery"]], dtype=np.uint64)
    q = np.array([phash_pair(im) for im in sets["positives"]], dtype=np.uint64)
    nc = np.array([phash_pair(im) for im in sets["neg_calib"]], dtype=np.uint64)
    nt = np.array([phash_pair(im) for im in sets["neg_test"]], dtype=np.uint64)
    pd_, pi = hamming_min(q, g)
    cd, _ = hamming_min(nc, g)
    td, _ = hamming_min(nt, g)
    res = evaluate_scores(pd_, pi, sets["pos_src"], sets["pos_kind"], cd, td, higher_is_match=False)
    # Near-identical pairs already inside the gallery (distance <= 4 bits)
    d_self = []
    for i in range(len(g)):
        if i + 1 < len(g):
            d, j = hamming_min(g[i:i + 1], g[i + 1:])
            if d[0] <= 4:
                d_self.append((sets["gallery_files"][i], sets["gallery_files"][i + 1 + int(j[0])], int(d[0])))
    res["duplicates_in_gallery"] = d_self
    return res


def run_embed(sets: dict) -> dict:
    from pawtrust.photos.signatures import Embedder
    emb = Embedder()
    g = emb(sets["gallery"])
    q = emb(sets["positives"])
    nc = emb(sets["neg_calib"])
    nt = emb(sets["neg_test"])
    ps, pi = cosine_max(q, g)
    cs, _ = cosine_max(nc, g)
    ts, _ = cosine_max(nt, g)
    return evaluate_scores(ps, pi, sets["pos_src"], sets["pos_kind"], cs, ts, higher_is_match=True)


def report_es(res: dict, meta: dict) -> str:
    names = {"crop_80": "Recorte al 80%", "crop_60": "Recorte al 60%", "mirror": "Espejo",
             "color_filter": "Filtro de color", "jpeg_low": "Compresion JPEG fuerte", "downscale": "Reduccion a un tercio",
             "text_overlay": "Texto encima", "rotate_small": "Rotacion leve", "combo": "Combinacion (recorte, espejo, color, texto y compresion)"}
    methods = [m for m in ("phash", "embed", "either") if m in res]
    label = {"phash": "Huella perceptual (pHash)", "embed": "Comparacion visual (MobileNet)", "either": "Cualquiera de los dos"}
    lines = [
        "# PawTrust - detector de fotos recicladas", "",
        f"Fotos de {meta['source']}. Galeria de {meta['n_gallery']:,} fotos ya usadas; {meta['n_sources']:,} de ellas "
        f"alteradas de {len(names)} formas ({meta['n_positives']:,} copias); {meta['n_outside']:,} fotos nuevas como control.",
        f"Umbral fijado para marcar como maximo {TARGET_FALSE_ALARMS:.0%} de las fotos nuevas, y medido en una mitad aparte.", "",
        "| Alteracion | " + " | ".join(label[m] for m in methods) + " |",
        "|---|" + "---|" * len(methods),
    ]
    for k in names:
        lines.append(f"| {names[k]} | " + " | ".join(f"{res[m]['recall_by_alteration'][k]:.0%}" for m in methods) + " |")
    lines.append("| **Todas las alteraciones** | " + " | ".join(f"**{res[m]['recall_all']:.0%}**" for m in methods) + " |")
    lines.append("| Fotos nuevas marcadas por error | " + " | ".join(f"{res[m]['false_alarm_rate_test']:.1%}" for m in methods) + " |")
    dups = res["phash"]["duplicates_in_gallery"] if "phash" in res else []
    lines += ["", f"Pares casi identicos encontrados dentro de la galeria (fotos reales repetidas en Pawpularity): {len(dups)}."]
    for a, b, d in dups[:10]:
        lines.append(f"- {a} y {b} (diferencia de {d} bits)")
    lines += ["", f"Tiempo total: {meta['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="data/raw/petfinder-pawpularity-score/train")
    ap.add_argument("--method", choices=["phash", "embed", "both"], default="phash")
    ap.add_argument("--n-gallery", type=int, default=3000)
    ap.add_argument("--n-sources", type=int, default=1000)
    ap.add_argument("--n-outside", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out", default="results/photos")
    args = ap.parse_args()

    t0 = time.time()
    files = sorted(Path(args.photos).glob("*.jpg"))
    if not files:
        raise SystemExit(f"No .jpg photos in {args.photos}. Run scripts/download_data.sh first.")
    rng = np.random.default_rng(args.seed)
    print(f"Loading and altering photos from {len(files):,} files...")
    sets = build_sets(files, args.n_gallery, args.n_sources, args.n_outside, rng)
    res = {}
    if args.method in ("phash", "both"):
        print("Perceptual hash...")
        res["phash"] = run_phash(sets)
    if args.method in ("embed", "both"):
        print("Visual embedding (MobileNetV3-Small)...")
        res["embed"] = run_embed(sets)
    if args.method == "both":
        flag = res["phash"]["flagged"] | res["embed"]["flagged"]
        neg = res["phash"]["flagged_neg"] | res["embed"]["flagged_neg"]
        kinds = sets["pos_kind"]
        res["either"] = {"recall_all": round(float(flag.mean()), 3),
                         "recall_by_alteration": {k: round(float(flag[kinds == k].mean()), 3) for k in ALTERATIONS},
                         "false_alarm_rate_test": round(float(neg.mean()), 4)}
    meta = {"n_gallery": len(sets["gallery"]), "n_sources": args.n_sources, "n_positives": len(sets["positives"]),
            "n_outside": args.n_outside, "seed": args.seed, "source": args.photos, "seconds": time.time() - t0}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean = {m: {k: v for k, v in r.items() if k not in ("flagged", "flagged_neg")} for m, r in res.items()}
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "results": clean}, indent=2))
    text = report_es(res, meta)
    (out / "report_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
