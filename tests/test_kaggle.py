"""The notebook finds the competition data wherever Kaggle mounts it, and the notebook file is up to date."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

from pawtrust.kaggle import find_inputs, write_config

ROOT = Path(__file__).resolve().parent.parent


def test_find_inputs_and_config(tmp_path):
    adopt = tmp_path / "some-mount" / "petfinder-adoption-prediction" / "train"
    adopt.mkdir(parents=True)
    (adopt / "train.csv").write_text("Type,Name,Age,RescuerID,PetID\n")
    paw = tmp_path / "petfinder-pawpularity-score"
    (paw / "train").mkdir(parents=True)
    (paw / "train.csv").write_text("Id,Subject Focus,Pawpularity\n")
    (paw / "train" / "a.jpg").write_bytes(b"x")
    found = find_inputs(tmp_path)
    assert found["adoption_csv"] == adopt / "train.csv"
    assert found["pawpularity_photos"] == paw / "train"
    cfg = yaml.safe_load(write_config(ROOT / "config" / "config.yaml", found["adoption_csv"], tmp_path / "k.yaml").read_text())
    assert cfg["paths"]["adoption_csv"] == str((adopt / "train.csv").resolve())


def test_notebook_is_built_from_the_script(tmp_path):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebook.py"), "--out", str(out)], check=True)
    assert json.loads(out.read_text()) == json.loads((ROOT / "notebooks" / "pawtrust_kaggle.ipynb").read_text())
