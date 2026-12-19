#!/usr/bin/env bash
# Downloads the two Kaggle datasets PawTrust uses. Needs a Kaggle API token in
# ~/.kaggle/access_token (or KAGGLE_API_TOKEN), or a legacy ~/.kaggle/kaggle.json,
# and the competition rules accepted on kaggle.com for each competition.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
kaggle competitions download -c petfinder-adoption-prediction -p data/raw
unzip -oq data/raw/petfinder-adoption-prediction.zip -d data/raw/petfinder-adoption-prediction
kaggle competitions download -c petfinder-pawpularity-score -p data/raw
unzip -oq data/raw/petfinder-pawpularity-score.zip -d data/raw/petfinder-pawpularity-score
echo "OK: data/raw ready"
