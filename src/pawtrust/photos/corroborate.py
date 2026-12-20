"""Corroborate repeated photos against the listings they appear in.

A repeated photo is an alert, not a finding. As an auditor would, each pair
from dedupe.py is checked against the two Adoption listings:

  - contradictory: the same photo describes two animals that cannot be the same
    one (different species, or different sex when each listing is one animal).
    The strongest signal: a photo reused for another animal.
  - likely_cross_posting: no contradiction, and the listings share the pet's
    name or most of their description. Probably the same animal posted twice.
  - unexplained: no contradiction and nothing that ties the two listings.
    These go to a moderator.

Reads reports/duplicates_adoption.csv (from dedupe.py) and the Adoption train.csv.
Counts go to results/photos/corroboration_es.md; the pair-level detail and
preview sheets stay in reports/ (not published, rule B.4).

Usage:
    python -m pawtrust.photos.corroborate
"""
from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from pawtrust.photos.dedupe import ADOPTION_CSV, SOURCES, preview

GROUPS = ["contradictory", "unexplained", "likely_cross_posting"]
GROUP_ES = {"contradictory": "Contradictorios: la foto describe a otro animal",
            "unexplained": "Sin explicar: nada liga los dos anuncios",
            "likely_cross_posting": "Probable publicacion cruzada del mismo animal"}
KINDS = {"different_rescuers": "Rescatistas distintos", "same_rescuer": "Mismo rescatista, anuncios distintos"}
NO_NAME = {"", "no name", "noname", "no name yet", "unknown", "none", "nil", "-"}


def _clean_name(x) -> str:
    s = re.sub(r"[^a-z0-9 ]", "", str(x).lower()).strip() if isinstance(x, str) else ""
    return "" if s in NO_NAME else s


def _desc_sim(a, b) -> float:
    a = a if isinstance(a, str) else ""
    b = b if isinstance(b, str) else ""
    if len(a) < 20 or len(b) < 20:
        return 0.0
    return SequenceMatcher(None, a.lower()[:600], b.lower()[:600]).ratio()


def corroborate(pairs: pd.DataFrame, pets: pd.DataFrame) -> pd.DataFrame:
    p = pets.set_index("PetID")
    out = pairs.copy()
    for side in ("a", "b"):
        for col in ["Name", "Type", "Age", "Gender", "State", "Quantity", "Description"]:
            out[f"{col}_{side}"] = out[f"pet_{side}"].map(p[col])
    out["same_name"] = [bool(x) and x == y for x, y in
                        zip(out["Name_a"].map(_clean_name), out["Name_b"].map(_clean_name))]
    out["desc_similarity"] = [round(_desc_sim(x, y), 2) for x, y in zip(out["Description_a"], out["Description_b"])]
    out["same_state"] = out["State_a"] == out["State_b"]
    out["same_species"] = out["Type_a"] == out["Type_b"]
    single = (out["Quantity_a"] == 1) & (out["Quantity_b"] == 1)
    sex_known = out["Gender_a"].isin([1, 2]) & out["Gender_b"].isin([1, 2])
    out["sex_conflict"] = single & sex_known & (out["Gender_a"] != out["Gender_b"])
    out["contradiction"] = ~out["same_species"] | out["sex_conflict"]
    tie = out["same_name"] | (out["desc_similarity"] >= 0.5)
    out["group"] = np.where(out["contradiction"], "contradictory",
                   np.where(tie, "likely_cross_posting", "unexplained"))
    return out


def report_es(c: pd.DataFrame) -> str:
    lines = ["# PawTrust - corroboracion de las fotos repetidas", "",
             "Cada par de fotos repetidas se cruza con los dos anuncios en que aparece (Adoption, datos reales). "
             "Contradictorio: distinta especie, o distinto sexo cuando cada anuncio es un solo animal. "
             "Publicacion cruzada: mismo nombre o descripcion parecida en al menos 50%.", ""]
    for kind, label in KINDS.items():
        sub = c[c["kind"] == kind]
        if sub.empty:
            continue
        lines += [f"## {label} ({len(sub):,} pares)", "", "| Grupo | Pares | % |", "|---|---|---|"]
        for g in GROUPS:
            n = int((sub["group"] == g).sum())
            lines.append(f"| {GROUP_ES[g]} | {n:,} | {n / len(sub):.0%} |")
        lines += ["", "Detalle de las senales:", "",
                  f"- Mismo nombre del animal: {int(sub['same_name'].sum()):,}",
                  f"- Descripcion parecida (>= 50%): {int((sub['desc_similarity'] >= 0.5).sum()):,}",
                  f"- Mismo estado de Malasia: {int(sub['same_state'].sum()):,}",
                  f"- Distinta especie: {int((~sub['same_species']).sum()):,}",
                  f"- Distinto sexo (anuncios de un solo animal): {int(sub['sex_conflict'].sum()):,}", ""]
    lines += ["El detalle por par y las hojas de vista previa estan en reports/ (no se publican).", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="reports/duplicates_adoption.csv")
    ap.add_argument("--out", default="results/photos")
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args()
    pairs_path = Path(args.pairs)
    if not pairs_path.exists():
        raise SystemExit("Run first: python -m pawtrust.photos.dedupe --source adoption")
    pairs = pd.read_csv(pairs_path)
    pairs = pairs[pairs["kind"].isin(KINDS)].reset_index(drop=True)
    pets = pd.read_csv(ADOPTION_CSV, usecols=["PetID", "Name", "Type", "Age", "Gender", "State", "Quantity", "Description"])
    c = corroborate(pairs, pets)
    rep = Path(args.reports)
    rep.mkdir(parents=True, exist_ok=True)
    c.drop(columns=["Description_a", "Description_b"]).to_csv(rep / "corroboration_pairs.csv", index=False)
    img_dir = Path(SOURCES["adoption"])
    c["path_a"] = c["file_a"].map(lambda f: str(img_dir / f))
    c["path_b"] = c["file_b"].map(lambda f: str(img_dir / f))
    for g in ("contradictory", "unexplained"):
        preview(c[(c["group"] == g) & (c["kind"] == "different_rescuers")], rep / f"corroboration_{g}.jpg")
    text = report_es(c)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "corroboration_es.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
