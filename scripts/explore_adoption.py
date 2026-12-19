"""PawTrust - Semana 1: exploracion de PetFinder.my Adoption Prediction."""
from pathlib import Path
import pandas as pd

DATA = Path("data/raw/adoption")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)
TYPE = {1: "Perro", 2: "Gato"}
HEALTH = {0: "No especificado", 1: "Sano", 2: "Lesion menor", 3: "Lesion grave"}
lines = []

def out(text=""):
    print(text)
    lines.append(str(text))

def section(title):
    out(); out("=" * 70); out(title); out("=" * 70)

train = pd.read_csv(DATA / "train" / "train.csv")
states = pd.read_csv(DATA / "state_labels.csv")
state_name = dict(zip(states["StateID"], states["StateName"]))

section("1. Tamano del conjunto")
out(f"Perfiles: {len(train):,}")
out(train["Type"].map(TYPE).value_counts().to_string())

section("2. Estado de salud (candidatos a caso medico)")
out(train["Health"].map(HEALTH).value_counts().to_string())
injured = train[train["Health"].isin([2, 3])]
out(f"\nCon lesion: {len(injured):,} ({len(injured) / len(train):.1%})")
out(injured["Type"].map(TYPE).value_counts().to_string())

section("3. Rescatistas (base de historiales reales)")
per = train.groupby("RescuerID").size()
out(f"Rescatistas distintos: {per.size:,}")
out(per.describe(percentiles=[0.5, 0.75, 0.9, 0.99]).round(1).to_string())
out(f"\nCon un solo perfil: {(per == 1).sum():,} ({(per == 1).mean():.1%})")
top10 = per.sort_values(ascending=False).head(10)
out(f"Top 10 rescatistas: {top10.sum():,} perfiles ({top10.sum() / len(train):.1%})")
out(f"Rescatistas con algun animal lesionado: {injured['RescuerID'].nunique():,}")

section("4. Descripciones repetidas (relatos copiados)")
desc = train["Description"].dropna().str.strip()
desc = desc[desc.str.len() >= 30]
dup = desc.duplicated(keep=False)
out(f"Descripciones de 30+ caracteres: {len(desc):,}")
out(f"Que aparecen mas de una vez: {dup.sum():,} ({dup.mean():.1%})")
wt = train.loc[desc.index, ["RescuerID"]].assign(Description=desc)
rpt = wt.groupby("Description")["RescuerID"].nunique()
cross = rpt[rpt > 1]
out(f"Textos identicos usados por mas de un rescatista: {len(cross):,}")
for text, n in cross.sort_values(ascending=False).head(5).items():
    out(f"  [{n}] {text[:80]}...")

section("5. Estados de Malasia")
out(train["State"].map(state_name).value_counts().to_string())

section("6. Cuota (RM) y fotos")
out(train["Fee"].describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())
out(f"Cuota cero: {(train['Fee'] == 0).mean():.1%}")
out(train["PhotoAmt"].describe(percentiles=[0.5, 0.9]).round(1).to_string())
out(f"Sin foto: {(train['PhotoAmt'] == 0).sum():,}")

(REPORTS / "eda_semana1.txt").write_text("\n".join(lines), encoding="utf-8")
out(); out("Reporte guardado en reports/eda_semana1.txt")
