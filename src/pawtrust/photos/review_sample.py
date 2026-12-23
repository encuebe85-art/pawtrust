"""Draw a random audit sample of repeated photos for review by hand.

Takes the pairs between different rescuers that corroboration left unexplained
(and, by default, every contradictory one), draws a random sample with a fixed
seed, and writes:
  - reports/review_sample.jpg: each pair side by side, large, with its number
    and the facts of the two listings under it
  - reports/review_sample.csv: the same facts, one row per pair, to paste into
    the review sheet

Usage:
    python -m pawtrust.photos.review_sample --n 25
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from pawtrust.photos.dedupe import SOURCES
from pawtrust.sim.simulate import STATE_NAMES

SEX = {1: "M", 2: "F", 3: "mixto"}
SPECIES = {1: "perro", 2: "gato"}


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def describe(r: pd.Series, side: str) -> str:
    name = r[f"Name_{side}"] if isinstance(r[f"Name_{side}"], str) else "(sin nombre)"
    return (f"{name} | {SPECIES.get(r[f'Type_{side}'], '?')} {SEX.get(r[f'Gender_{side}'], '?')} "
            f"{int(r[f'Age_{side}'])} m | x{int(r[f'Quantity_{side}'])} | "
            f"{STATE_NAMES.get(int(r[f'State_{side}']), r[f'State_{side}'])} | resc. {str(r[f'rescuer_{side}'])[:6]}")


def sheet(sample: pd.DataFrame, img_dir: Path, out: Path, t: int = 340) -> None:
    font, big = _font(15), _font(20)
    row_h = t + 70
    canvas = Image.new("RGB", (2 * t + 40, len(sample) * row_h + 20), "white")
    d = ImageDraw.Draw(canvas)
    for k, (_, r) in enumerate(sample.iterrows()):
        y = 10 + k * row_h
        for c, side in enumerate(("a", "b")):
            im = Image.open(img_dir / r[f"file_{side}"]).convert("RGB")
            im.thumbnail((t, t))
            x = 10 + c * (t + 20)
            canvas.paste(im, (x, y + 28))
            d.text((x, y + 32 + t), describe(r, side), fill=(30, 30, 30), font=font)
        d.text((10, y), f"Par {r['review_id']}  ({r['group']}, {int(r['bits'])} bits)", fill=(15, 118, 110), font=big)
    canvas.save(out, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="reports/corroboration_pairs.csv")
    ap.add_argument("--n", type=int, default=25, help="random pairs from the unexplained group")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args()
    c = pd.read_csv(args.pairs)
    cross = c[c["kind"] == "different_rescuers"]
    contra = cross[cross["group"] == "contradictory"]
    unexp = cross[cross["group"] == "unexplained"]
    sample = pd.concat([contra, unexp.sample(min(args.n, len(unexp)), random_state=args.seed)]).reset_index(drop=True)
    sample.insert(0, "review_id", range(1, len(sample) + 1))
    rep = Path(args.reports)
    sheet(sample, Path(SOURCES["adoption"]), rep / "review_sample.jpg")
    cols = ["review_id", "group", "bits", "file_a", "file_b"] + \
           [f"{c}_{s}" for s in ("a", "b") for c in ("Name", "Type", "Gender", "Age", "Quantity", "State")] + \
           ["rescuer_a", "rescuer_b", "same_state", "desc_similarity"]
    out = sample[cols].copy()
    for s in ("a", "b"):
        out[f"State_{s}"] = out[f"State_{s}"].map(lambda v: STATE_NAMES.get(int(v), v))
        out[f"Type_{s}"] = out[f"Type_{s}"].map(SPECIES)
        out[f"Gender_{s}"] = out[f"Gender_{s}"].map(SEX)
        out[f"rescuer_{s}"] = out[f"rescuer_{s}"].astype(str).str[:6]
    out.to_csv(rep / "review_sample.csv", index=False)
    print(f"{len(contra)} contradictory + {len(sample) - len(contra)} random unexplained pairs "
          f"(seed {args.seed}) -> {rep / 'review_sample.jpg'} and {rep / 'review_sample.csv'}")
    print(out[["review_id", "group", "Name_a", "Name_b", "State_a", "State_b", "Gender_a", "Gender_b"]].to_string(index=False))


if __name__ == "__main__":
    main()
