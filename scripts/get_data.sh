#!/usr/bin/env bash
# Fetch the evaluation set and the corpus. Neither is redistributed in this
# repository: FLORES-200 comes from its official release, Kencorpus from the
# authors' Hugging Face dataset under CC-BY-4.0.
set -euo pipefail
mkdir -p data
cd data

if [ ! -d flores200_dataset ]; then
  curl -sSL -o flores200.tar.gz https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
  tar xzf flores200.tar.gz
  rm flores200.tar.gz
fi

mkdir -p kencorpus
if [ ! -f kencorpus/train.parquet ]; then
  curl -sSL -o kencorpus/train.parquet \
    "https://huggingface.co/datasets/Kencorpus/KenCorpus_text/resolve/main/data/train-00000-of-00001.parquet"
fi
echo "data ready"
